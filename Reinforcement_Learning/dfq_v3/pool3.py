"""The residual-reward pool: v1 admission rules, v3 reward.

Everything that decides *whether* a candidate may enter — single-formula IC days,
the correlation limit against the current pool, capacity and eviction — is
byte-for-byte the ``IncrementalPool`` behaviour, evaluated on the raw normalised
panel **before** any residualisation. Only the scalar returned to PPO changes.
"""
from __future__ import annotations

import numpy as np

from ..pool import Member, combined, correlation_vectors, daily_ic, finite_mean, loss_terms
from . import reward as R
from ..dfq_v2.pool2 import IncrementalPool
from ..dfq_v4 import rewardx


class ResidualPool(IncrementalPool):
    """``IncrementalPool`` whose reward is the residual t-statistic.

    ``reward_mode='residual'`` preserves the archived filled-panel estimator and
    level fallback. ``reward_mode='residual_fixed'`` uses raw jointly-valid masks,
    UTC calendar blocks and raw anchors; unavailable search rewards reject the
    proposal instead of falling back to the pool IC level.
    """

    def __init__(self, evaluator, eligible, labels, sample, config, min_raw_ic_days):
        config = {"construction": "refit", **config}
        if config["construction"] == "anchor_zero" and config.get("weight_mode", "refit_all") != "refit_all":
            raise ValueError("anchor_zero requires the unconstrained Adam fit to determine signs")
        super().__init__(evaluator, eligible, labels, sample, config, min_raw_ic_days)
        self.anchor_panels: list[np.ndarray] = []
        self.anchor_panels_raw: list[np.ndarray] = []
        self.residual_config = dict(config.get("residual") or {})
        self.residual_dates = eligible.index[sample]
        self.fixed_residual = config.get("reward_mode") == "residual_fixed"
        self.residual_fallback_level = config.get("residual_fallback_level", True)
        self.residual_positive_admission = config.get("residual_positive_admission", False)

    def capture_anchors(self) -> list[str]:
        """Freeze both the historical filled panels and their raw counterparts."""
        self.anchor_panels = [np.array(m.values, dtype=float, copy=True) for m in self.members]
        self.anchor_panels_raw = [
            np.array(self.evaluator(m.node).to_numpy(dtype=float)[self.sample], copy=True)
            for m in self.members
        ]
        self._capture_anchor()
        return [m.name for m in self.members]

    def gate_signals(self):
        """Raw anchor panels so the residual CI test projects out what the pool
        already captures, before judging the candidate's marginal contribution."""
        return list(self.anchor_panels_raw)

    def _residual(self, norm: np.ndarray, raw: np.ndarray | None = None) -> dict:
        if not self.anchor_panels:
            return {"basis": "residual_no_anchor", "reward": None, "components": {}}
        if self.fixed_residual:
            if raw is None:
                raise ValueError("fixed residual reward requires the raw candidate panel")
            return rewardx.residual_reward_fixed(
                raw, self.anchor_panels_raw, self.labels, self.eligible, self.residual_dates,
                config=self.residual_config)
        return R.residual_reward(norm, self.anchor_panels, self.labels, self.eligible,
                                 config=self.residual_config)

    def propose(self, node, *, seed_name=None):
        event = {"formula": node.formula(), "seed_name": seed_name, "reward": 0.0,
                 "single_train_pearson_ic": None,
                 "previous_combination_train_pearson_ic": self.combination_pearson_ic,
                 "combination_train_pearson_ic": self.combination_pearson_ic,
                 "delta_combination_train_pearson_ic": None}
        self.proposals += 1
        if not node.args or node.repeats_unary():
            event["reason"] = "single_feature" if not node.args else "repeated_unary_cross_section"
            return event
        if not self.initializing:
            max_candidate_tokens = self.config.get("max_candidate_tokens")
            if max_candidate_tokens is not None and len(node.rpn()) > max_candidate_tokens:
                event.update(reason="complexity_tokens", rpn_tokens=len(node.rpn()),
                             max_candidate_tokens=max_candidate_tokens)
                return event
            max_depth = self.config.get("max_operator_depth")
            if max_depth is not None and node.operator_depth() > max_depth:
                event.update(reason="complexity_depth", operator_depth=node.operator_depth(),
                             max_operator_depth=max_depth)
                return event
            if not self.config.get("allow_repeated_windows", True) and node.repeats_window():
                event.update(reason="complexity_repeated_window", window_counts=node.window_counts())
                return event
        if any(m.node == node for m in self.members):
            event["reason"] = "correlation_rejection"
            event["max_abs_pair_pearson"] = 1.0
            return event

        raw = self.evaluator(node).to_numpy(dtype=float)[self.sample]
        if node not in self.single_ic_cache:
            raw_ic, _ = daily_ic(raw, self.labels)
            valid_days = int(np.isfinite(raw_ic).sum())
            norm = self._normalize(raw)
            single_ic = finite_mean(daily_ic(norm, self.labels)[0])
            self.single_ic_cache[node] = (valid_days, single_ic)
        else:
            valid_days, single_ic = self.single_ic_cache[node]
            norm = self._normalize(raw)
        event.update(raw_ic_valid_days=valid_days, single_train_pearson_ic=single_ic)
        if valid_days < self.min_raw_ic_days or single_ic is None:
            event["reason"] = "ic_unavailable"
            return event

        # Redundancy is judged on the raw panel, before any projection.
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

        residual = self._residual(norm, raw=raw)
        if (residual["reward"] is None and not self.initializing
                and (self.fixed_residual or not self.residual_fallback_level)):
            event.update(reason="residual_unavailable", reward=0.0,
                         reward_basis=residual["basis"], residual=residual["components"])
            return event
        if (self.fixed_residual and self.residual_positive_admission and not self.initializing
                and residual["reward"] is not None and residual["reward"] <= 0):
            # Admission-only ablation: PPO receives the unchanged residual reward,
            # but a non-positive candidate cannot mutate the pool or trigger Adam.
            event.update(reason="residual_nonpositive", reward=float(residual["reward"]),
                         reward_basis=residual["basis"], residual=residual["components"])
            return event

        candidate = Member(node, seed_name or node.formula(), single_ic, norm, vector, active)
        members = [*self.members, candidate]
        corr = np.ones((len(members), len(members)))
        corr[:-1, :-1] = self.corr
        corr[-1, :-1] = corr[:-1, -1] = pair_corr
        ic = np.array([m.ic for m in members])
        initial = np.append(self.weights, single_ic)
        anchored = len(self.members) if self.weight_mode != "refit_all" else 0
        n = len(self.labels)
        steps = self.config["adam_steps"]
        l1_scaled = self.config["l1_scaled"]
        weights = self._weights_for(initial, ic, corr, n, single_ic)
        if self.construction == "anchor_zero" and not self.initializing:
            self._capture_anchor()
            weights = self._apply_anchor_weights(members, weights)
            anchored = sum(member.node in self.anchor_weights for member in self.members)
            event.update(construction=self.construction, anchor_scale=self.anchor_scale,
                         anchor_size=self.anchor_size, free_parameters=0)
        self.optimizations += 1
        event.update(adam_steps=steps, initial_candidate_weight=single_ic,
                     loss_before=loss_terms(initial, ic, corr, n, l1_scaled),
                     loss_after=loss_terms(weights, ic, corr, n, l1_scaled),
                     optimized_weights_before_eviction=[float(w) for w in weights])

        if len(members) > self.config["capacity"]:
            evicted = self._eviction_index(members, weights)
            event.update(evicted_formula=members[evicted].node.formula(),
                         evicted_weight=float(weights[evicted]),
                         reason="candidate_evicted" if evicted == len(members) - 1
                         else "accepted_with_eviction")
            members.pop(evicted)
            weights = np.delete(weights, evicted)
            corr = np.delete(np.delete(corr, evicted, axis=0), evicted, axis=1)
        else:
            event["reason"] = "accepted"

        values = combined((m.values for m in members), weights, self.eligible)
        after_daily, _ = daily_ic(values, self.labels)
        score = finite_mean(after_daily)
        if score is None:
            event["reason"] = "combination_ic_unavailable"
            return event

        if residual["reward"] is None:
            # Only anchor installation or the explicitly legacy mode may use level.
            if not self.initializing and (self.fixed_residual or not self.residual_fallback_level):
                raise AssertionError("unavailable residual must be rejected before pool mutation")
            reward = score
            prefix = "initial_level" if self.initializing else "fallback_level"
            basis = f"{prefix}:{residual['basis']}"
        else:
            reward = float(residual["reward"])
            basis = residual["basis"]
        previous = self.combination_pearson_ic
        before_daily = self.combination_daily_ic
        paired_delta = None
        if before_daily is not None:
            both = np.isfinite(after_daily) & np.isfinite(before_daily)
            paired_delta = float(np.mean(after_daily[both] - before_daily[both])) if both.any() else None
        if anchored and self.construction != "anchor_zero":
            assert np.array_equal(weights[:anchored], self.weights[:anchored]), "anchored weights changed"
        position = next((index for index, member in enumerate(members) if member.node == node), None)
        if position is not None and not self.gate_admits(
                event, norm, int(np.sign(weights[position])), pair_corr):
            return event
        self.members, self.weights, self.corr = members, weights, corr
        self.combination_pearson_ic = score
        self.combination_daily_ic = after_daily
        event.update(reward=reward, reward_basis=basis,
                     residual=residual["components"],
                     paired_delta_train_pearson_ic=paired_delta,
                     combination_train_pearson_ic=score,
                     delta_combination_train_pearson_ic=(
                         None if previous is None else score - previous),
                     pool_size=len(self.members), anchored_members=anchored)
        return event
