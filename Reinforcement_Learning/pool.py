"""Cross-section scoring and DFQ's incremental, training-only factor pool."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .grammar import Node
from factor_common.metrics import MIN_CROSS_SECTION

#: Scale of an added member under ``construction="anchor_zero"``, as a fraction of
#: the mean absolute weight of the frozen initial pool. Fixed by
#: ``audits/oos_diagnosis_2026-12-08/scripts/weight_schemes.py:48`` (the ``As`` scheme).
ANCHOR_SCALE = 0.10

#: ``refit``      whole weight vector re-solved by Adam on every acceptance (historical).
#: ``anchor_zero`` initial pool pinned at its step-0 weights; every added member gets
#:                ``ANCHOR_SCALE * mean(|anchor weights|)`` with the sign of its own
#:                fitted weight. Zero free parameters after the initial pool is built.
CONSTRUCTIONS = ("refit", "anchor_zero")


def _center(values, mask):
    count = mask.sum(axis=-1, keepdims=True)
    means = np.where(mask, values, 0.0).sum(axis=-1, keepdims=True) / np.maximum(count, 1)
    centered = np.where(mask, values - means, 0.0)
    spread = np.max(np.where(mask, values, -np.inf), axis=-1, keepdims=True) > np.min(
        np.where(mask, values, np.inf), axis=-1, keepdims=True)
    return centered, count, spread


def normalize(values, eligible, *, fill):
    """Population z-score, with factor-only zero fill confined to the input mask."""
    good = np.isfinite(values) & eligible
    centered, count, spread = _center(values, good)
    std = np.sqrt((centered**2).sum(axis=-1, keepdims=True) / np.maximum(count, 1))
    z = np.divide(centered, std, out=np.full_like(centered, np.nan), where=spread & (std > 0))
    if fill:
        return np.where(eligible, np.where(np.isfinite(z), z, 0.0), np.nan)
    return np.where(good, np.where(spread, z, 0.0), np.nan)


def daily_ic(values, labels, *, rank=False):
    pair = np.isfinite(values) & np.isfinite(labels)
    if rank:
        values = rankdata(np.where(pair, values, np.nan), axis=-1, method="average", nan_policy="omit")
        labels = rankdata(np.where(pair, labels, np.nan), axis=-1, method="average", nan_policy="omit")
    x, count, xvar = _center(values, pair)
    y, _, yvar = _center(labels, pair)
    denom = np.sqrt((x**2).sum(axis=-1) * (y**2).sum(axis=-1))
    valid = (count[..., 0] >= 3) & xvar[..., 0] & yvar[..., 0] & (denom > 0)
    corr = np.divide((x * y).sum(axis=-1), denom, out=np.full_like(denom, np.nan), where=valid)
    return np.clip(corr, -1.0, 1.0), count[..., 0]


def finite_mean(values):
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else None


def correlation_vectors(values, eligible):
    centered, count, spread = _center(values, eligible)
    l2 = np.sqrt((centered**2).sum(axis=-1, keepdims=True))
    active = (count >= 3) & spread & (l2 > 0)
    unit = np.divide(centered, l2, out=np.zeros_like(centered), where=active)
    return unit.ravel(), active.ravel()


def loss_terms(w, ic, corr, n, l1_scaled):
    absolute = np.abs(w)
    return {
        "constant": 1.0 / n,
        "linear_ic": float(-2 * w.dot(ic) / n),
        "absolute_correlation": float(absolute.dot(np.abs(corr) @ absolute) / n),
        "signed_quadratic": float(0.5 * w.dot(corr @ w) / n),
        "l1": float(l1_scaled * absolute.sum() / n),
    }


def adam_weights(initial, ic, corr, n, *, steps, learning_rate, l1_scaled):
    """Adam with exact derivatives of the printed objective (zero subgradient at 0)."""
    weights = np.array(initial, dtype=np.float64, copy=True)
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    absolute_corr = np.abs(corr)
    for step in range(1, steps + 1):
        sign = np.sign(weights)
        grad = (-2 * ic + 2 * sign * (absolute_corr @ np.abs(weights))
                + corr @ weights + l1_scaled * sign) / n
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        weights -= learning_rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    if not np.isfinite(weights).all():
        raise FloatingPointError("pool Adam returned non-finite weights")
    return weights


@dataclass(frozen=True)
class Member:
    node: Node
    name: str
    ic: float
    values: np.ndarray
    vector: np.ndarray
    active: np.ndarray


def combined(panels, weights, eligible):
    values = np.zeros(eligible.shape)
    for panel, weight in zip(panels, weights, strict=True):
        values += weight * np.where(eligible, panel, 0.0)
    return normalize(values, eligible, fill=True)


class Pool:
    def __init__(self, evaluator, eligible, labels, sample, config, min_raw_ic_days):
        self.evaluator = evaluator
        self.eligible = eligible.to_numpy()[sample]
        self.labels = labels.to_numpy()[sample]
        self.sample = sample
        self.config = config
        self.min_raw_ic_days = min_raw_ic_days
        self.construction = config.get("construction", "anchor_zero")
        if self.construction not in CONSTRUCTIONS:
            raise ValueError(f"unknown pool construction {self.construction!r}; expected one of {CONSTRUCTIONS}")
        self.anchor_base: np.ndarray | None = None
        self.anchor_weights: dict[Node, float] = {}
        self.protect_initial = config.get("protect_initial", False)
        if not isinstance(self.protect_initial, bool):
            raise ValueError("protect_initial must be boolean")
        anchor_coefficient = config.get("anchor_scale", ANCHOR_SCALE)
        if isinstance(anchor_coefficient, bool) or not isinstance(anchor_coefficient, (int, float)):
            raise ValueError("anchor_scale must be a finite number")
        anchor_coefficient = float(anchor_coefficient)
        if not np.isfinite(anchor_coefficient) or not 0.0 < anchor_coefficient <= 1.0:
            raise ValueError("anchor_scale must be finite and within (0, 1]")
        self.anchor_coefficient = anchor_coefficient
        self.protected_nodes: set[Node] = set()
        self.anchor_scale = 0.0
        self.anchor_size = 0
        self.members: list[Member] = []
        self.weights = np.empty(0)
        self.corr = np.empty((0, 0))
        self.combination_pearson_ic = None
        self.optimizations = 0
        self.single_ic_cache: dict[Node, tuple] = {}
        # Frames are only needed by the optional admission gate; keep the axes so
        # gate statistics can be expressed as daily series without re-indexing.
        self.dates = eligible.index[sample]
        self.columns = eligible.columns
        self.gate_config = dict(config.get("gate") or {})

    def _gate_series(self, values):
        return pd.Series(np.asarray(values, dtype=float), index=self.dates)

    def gate_statistics(self, norm, sign, pair_corr):
        """Marginal/residual CI, redundancy and coverage for one proposal.

        Only arrays the pool already holds are used; nothing reads labels outside
        the matured training sample, and the verdict never sees validation data.
        """
        base = combined((m.values for m in self.members), self.weights, self.eligible)
        directed = sign * norm
        mix = 0.10
        blended = normalize(base + mix * directed, self.eligible, fill=True)
        mixed_ic, _ = daily_ic(blended, self.labels)
        control_ic, _ = daily_ic(base, self.labels)
        paired = np.where(np.isfinite(mixed_ic) & np.isfinite(control_ic), mixed_ic - control_ic, np.nan)
        marginal = self._gate_series(paired)
        from .mining.inference import interval
        lower, upper = interval(marginal.dropna(), block=int(self.gate_config.get("block", 10)),
                                draws=int(self.gate_config.get("draws", 2000)))
        marginal_ok = bool(np.isfinite(lower) and np.isfinite(upper) and (lower > 0 or upper < 0))

        anchors = self.gate_signals()
        residual_ok, residual = (True, float("nan"))
        if anchors:
            design = np.stack([normalize(a, self.eligible, fill=False) for a in anchors], axis=-1)
            y = normalize(directed, self.eligible, fill=False)
            finite = np.isfinite(y) & np.isfinite(design).all(axis=-1) & (self.eligible)
            finite &= (finite.sum(axis=1, keepdims=True) > len(anchors) + MIN_CROSS_SECTION - 1)
            residual_panel = np.full(y.shape, np.nan)
            for day in np.flatnonzero(finite.any(axis=1)):
                rows = np.flatnonzero(finite[day])
                matrix = np.column_stack([np.ones(len(rows)), design[day][rows]])
                beta, *_ = np.linalg.lstsq(matrix, y[day][rows], rcond=None)
                residual_panel[day, rows] = y[day][rows] - matrix @ beta
            residual_series, _ = daily_ic(residual_panel, self.labels)
            residual = float(np.nanmean(residual_series)) if np.isfinite(residual_series).any() else float("nan")
            low_r, high_r = interval(self._gate_series(residual_series).dropna(),
                                     block=int(self.gate_config.get("block", 10)),
                                     draws=int(self.gate_config.get("draws", 2000)))
            residual_ok = bool(np.isfinite(low_r) and np.isfinite(high_r) and (low_r > 0 or high_r < 0))
        else:
            low_r = high_r = float("nan")

        redundancy = float(np.max(np.abs(pair_corr))) if len(pair_corr) else 0.0
        covered = self.gate_coverage(directed)
        checks = {
            "marginal_ci": marginal_ok,
            "residual_ci": residual_ok,
            "redundancy": bool(redundancy < float(self.gate_config.get("redundancy_max", 0.70))),
            "coverage": bool(np.isfinite(covered) and covered >= float(self.gate_config.get("coverage_min", 0.95))),
        }
        result = {"marginal": float(np.nanmean(paired)) if np.isfinite(paired).any() else None,
                  "marginal_low": float(lower), "marginal_high": float(upper),
                  "residual": residual, "residual_low": float(low_r), "residual_high": float(high_r),
                  "redundancy": redundancy, "coverage": covered,
                  "checks": checks, "anchors": len(anchors)}
        return _json_safe(result)

    def gate_coverage(self, norm):
        finite = np.isfinite(norm) & self.eligible
        eligible_days = self.eligible.sum(axis=1) >= MIN_CROSS_SECTION
        if not eligible_days.any():
            return float("nan")
        return float((finite.sum(axis=1) >= MIN_CROSS_SECTION)[eligible_days].mean())

    def gate_signals(self):
        """Anchor panels for the residual test; subclasses may supply raw anchors."""
        return []

    def gate_admits(self, event, norm, sign, pair_corr):
        """Gate hook. Disabled by default so historical runs replay bit-for-bit.

        Anchor installation (``seed_name`` present) is never gated: the gate judges
        *search* proposals against the frozen initial pool, not the anchors that
        define the pool itself.
        """
        if not self.gate_config.get("enabled", False) or getattr(self, "initializing", False):
            return True
        if event.get("seed_name") is not None:
            return True
        if not self.members or sign == 0:
            return True
        stats = self.gate_statistics(norm, int(sign), pair_corr)
        failed = [name for name, passed in stats["checks"].items() if not passed]
        event["gate"] = stats
        if failed:
            event.update(reason="gate:" + ",".join(failed), reward=0.0)
            return False
        return True

    def _capture_anchor(self):
        """Pin initial members and, when requested, their capacity protection."""
        if self.protect_initial and not self.protected_nodes and len(self.members):
            self.protected_nodes = {member.node for member in self.members}
        if self.anchor_base is None and len(self.weights) and self.construction == "anchor_zero":
            self.anchor_base = self.weights.copy()
            self.anchor_weights = {m.node: float(weight)
                                   for m, weight in zip(self.members, self.anchor_base)}
            self.anchor_scale = float(self.anchor_coefficient * np.abs(self.anchor_base).mean())
            self.anchor_size = len(self.anchor_base)

    def _eviction_index(self, members, weights) -> int:
        """Choose the smallest non-protected absolute weight."""
        eligible = [index for index, member in enumerate(members)
                    if member.node not in self.protected_nodes]
        if not eligible:
            raise RuntimeError("capacity eviction would require removing a protected initial member")
        return min(eligible, key=lambda index: (abs(weights[index]), index))

    def _apply_anchor_weights(self, members, fitted):
        """Keep step-zero weights by identity, including after a capacity eviction."""
        return np.array([self.anchor_weights.get(
            member.node, self.anchor_scale if weight >= 0 else -self.anchor_scale)
            for member, weight in zip(members, fitted, strict=True)])

    def freeze(self):
        return [{"name": m.name, "formula": m.node.formula(), "ast": m.node.record(),
                 "rpn": m.node.rpn(), "single_train_pearson_ic": m.ic, "weight": float(w)}
                for m, w in zip(self.members, self.weights)]

    def propose(self, node: Node, *, seed_name=None):
        # ``init_pool`` seeds the five initial formulas with ``seed_name``; every later
        # call comes from ``FormulaEnv.step`` without it. That is the boundary the
        # anchor is pinned on.
        if seed_name is None:
            self._capture_anchor()
        event = {"formula": node.formula(), "seed_name": seed_name, "reward": 0.0,
                 "single_train_pearson_ic": None,
                 "previous_combination_train_pearson_ic": self.combination_pearson_ic,
                 "combination_train_pearson_ic": self.combination_pearson_ic,
                 "delta_combination_train_pearson_ic": None}
        if not node.args or node.repeats_unary():
            event["reason"] = "single_feature" if not node.args else "repeated_unary_cross_section"
            return event
        if any(m.node == node for m in self.members):
            event["reason"] = "correlation_rejection"
            event["max_abs_pair_pearson"] = 1.0
            return event

        raw = self.evaluator(node).to_numpy(dtype=float)[self.sample]
        if node not in self.single_ic_cache:
            raw_ic, _ = daily_ic(raw, self.labels)
            valid_days = int(np.isfinite(raw_ic).sum())
            norm = normalize(raw, self.eligible, fill=True)
            single_ic = finite_mean(daily_ic(norm, self.labels)[0])
            self.single_ic_cache[node] = (valid_days, single_ic)
        else:
            valid_days, single_ic = self.single_ic_cache[node]
            norm = normalize(raw, self.eligible, fill=True)
        event.update(raw_ic_valid_days=valid_days, single_train_pearson_ic=single_ic)
        if valid_days < self.min_raw_ic_days or single_ic is None:
            event["reason"] = "ic_unavailable"
            return event

        vector, active = correlation_vectors(norm, self.eligible)
        if self.members:
            joint_days = np.stack([m.active for m in self.members]) @ active.astype(np.int32)
            dots = np.stack([m.vector for m in self.members]) @ vector
            pair_corr = np.divide(dots, joint_days, out=np.zeros_like(dots), where=joint_days > 0)
            if not np.all(joint_days):
                event["reason"] = "pair_correlation_unavailable"
                return event
            pair_corr = np.clip(pair_corr, -1, 1)
            event["max_abs_pair_pearson"] = float(np.max(np.abs(pair_corr)))
            # The five declared initial anchors are fixed by contract; the
            # redundancy limit filters search proposals, not the anchors.
            if seed_name is None and event["max_abs_pair_pearson"] > self.config["correlation_limit"]:
                event["reason"] = "correlation_rejection"
                return event
        else:
            pair_corr = np.empty(0)

        candidate = Member(node, seed_name or node.formula(), single_ic, norm, vector, active)
        members = [*self.members, candidate]
        corr = np.ones((len(members), len(members)))
        corr[:-1, :-1] = self.corr
        corr[-1, :-1] = corr[:-1, -1] = pair_corr
        ic = np.array([m.ic for m in members])
        initial = np.append(self.weights, single_ic)
        n = len(self.labels)
        steps = self.config["adam_steps"]
        rate = self.config["learning_rate"]
        l1_scaled = self.config["l1_scaled"]
        weights = adam_weights(initial, ic, corr, n, steps=steps, learning_rate=rate, l1_scaled=l1_scaled)
        self.optimizations += 1
        event.update(adam_steps=steps, initial_candidate_weight=single_ic,
                     construction=self.construction)
        if self.construction == "anchor_zero" and self.anchor_base is not None:
            # Only the sign of the fitted weight survives; no magnitude is free.
            weights = self._apply_anchor_weights(members, weights)
            event.update(anchor_scale=self.anchor_scale, anchor_size=self.anchor_size,
                         free_parameters=0)
        event.update(
                     loss_before=loss_terms(initial, ic, corr, n, l1_scaled),
                     loss_after=loss_terms(weights, ic, corr, n, l1_scaled),
                     optimized_weights_before_eviction=[float(w) for w in weights])

        if len(members) > self.config["capacity"]:
            evicted = self._eviction_index(members, weights)
            event.update(evicted_formula=members[evicted].node.formula(),
                         evicted_weight=float(weights[evicted]),
                         reason="candidate_evicted" if evicted == len(members) - 1 else "accepted_with_eviction")
            members.pop(evicted)
            weights = np.delete(weights, evicted)
            corr = np.delete(np.delete(corr, evicted, axis=0), evicted, axis=1)
        else:
            event["reason"] = "accepted"

        values = combined((m.values for m in members), weights, self.eligible)
        score = finite_mean(daily_ic(values, self.labels)[0])
        if score is None:
            event["reason"] = "combination_ic_unavailable"
            return event
        previous = self.combination_pearson_ic
        position = next((index for index, member in enumerate(members) if member.node == node), None)
        if position is not None and not self.gate_admits(
                event, norm, int(np.sign(weights[position])), pair_corr):
            return event
        self.members, self.weights, self.corr = members, weights, corr
        self.combination_pearson_ic = score
        event.update(reward=score, combination_train_pearson_ic=score,
                     delta_combination_train_pearson_ic=None if previous is None else score - previous,
                     pool_size=len(self.members))
        return event


def _json_safe(value):
    """Recursively replace non-finite floats with ``None`` so gate stats always
    serialize (``runner.dump`` uses ``allow_nan=False``)."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
