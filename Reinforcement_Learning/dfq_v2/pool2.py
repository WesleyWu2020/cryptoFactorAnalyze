"""Registers A and B: anchored weights and incremental reward.

``IncrementalPool`` is a drop-in ``Pool`` whose admission rules, eviction rule,
capacity, correlation limit, single-formula IC gate and rejection rewards are
byte-for-byte the v1 ones. Two registered knobs are added:

``weight_mode``
    ``refit_all``   v1: Adam re-fits the whole weight vector on every accept.
    ``anchor_fit``  existing weights are frozen exactly; only the incoming
                    member's weight is optimised (Adam with the leading
                    gradient components zeroed, which leaves their running
                    moments at zero, so they cannot move).
    ``anchor_scale`` existing weights are frozen and the incoming member is
                    given ``anchor_scale * mean(|existing weight|)`` with the
                    sign of its own single-formula IC. Zero free parameters.

``reward_mode``
    ``level``       v1: reward is the whole-pool IC after the accept.
    ``delta``       reward is the *paired* change ``IC_after - IC_before`` on
                    days where both are defined, negatives kept.
    ``delta_relu``  ``max(delta, 0)``.

The pool IC level is always recorded, whichever reward is scored, so the
attribution never depends on the reward choice.
"""
from __future__ import annotations

import numpy as np

from ..pool import (Member, Pool, adam_weights, combined, correlation_vectors, daily_ic, finite_mean,
                    loss_terms, normalize)


def adam_weights_frozen(initial, ic, corr, n, *, steps, learning_rate, l1_scaled, frozen):
    """Adam on the printed objective with the first ``frozen`` components fixed.

    Zeroing the gradient for those components keeps their first and second
    moments at exactly zero, so the update is exactly zero and their weights
    stay bit-identical to ``initial``.
    """
    weights = np.array(initial, dtype=np.float64, copy=True)
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    absolute_corr = np.abs(corr)
    for step in range(1, steps + 1):
        sign = np.sign(weights)
        grad = (-2 * ic + 2 * sign * (absolute_corr @ np.abs(weights))
                + corr @ weights + l1_scaled * sign) / n
        grad[:frozen] = 0.0
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        weights -= learning_rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    if not np.isfinite(weights).all():
        raise FloatingPointError("pool Adam returned non-finite weights")
    if not np.array_equal(weights[:frozen], np.asarray(initial, dtype=np.float64)[:frozen]):
        raise AssertionError("anchored weights moved")
    return weights


class IncrementalPool(Pool):
    def __init__(self, evaluator, eligible, labels, sample, config, min_raw_ic_days):
        super().__init__(evaluator, eligible, labels, sample, config, min_raw_ic_days)
        self.combination_daily_ic: np.ndarray | None = None
        self.proposals = 0
        # While the five declared formulas are installed the pool always uses
        # the v1 refit, so every arm and every variant starts from a bit-identical
        # step 0. The anchored rule only governs search-time accepts.
        self.initializing = False

    @property
    def weight_mode(self) -> str:
        mode = self.config.get("weight_mode", "refit_all")
        return "refit_all" if self.initializing else mode

    @property
    def reward_mode(self) -> str:
        return self.config.get("reward_mode", "level")

    def _weights_for(self, initial, ic, corr, n, single_ic):
        mode = self.weight_mode
        steps = self.config["adam_steps"]
        rate = self.config["learning_rate"]
        l1_scaled = self.config["l1_scaled"]
        if mode == "refit_all":
            return adam_weights(initial, ic, corr, n, steps=steps, learning_rate=rate, l1_scaled=l1_scaled)
        if mode == "anchor_fit":
            return adam_weights_frozen(initial, ic, corr, n, steps=steps, learning_rate=rate,
                                       l1_scaled=l1_scaled, frozen=len(self.members))
        if mode == "anchor_scale":
            scale = float(self.config["anchor_scale"])
            magnitude = float(np.abs(self.weights).mean()) * scale if len(self.weights) else abs(single_ic)
            signed = magnitude if single_ic >= 0 else -magnitude
            return np.append(self.weights, signed)
        raise ValueError(f"unknown weight_mode {mode!r}")

    def _reward(self, after_daily, score):
        if self.reward_mode == "level" or self.combination_daily_ic is None:
            return score, "level", None
        before = self.combination_daily_ic
        paired = np.isfinite(after_daily) & np.isfinite(before)
        if not paired.any():
            return score, "level_no_paired_support", None
        delta = float(np.mean(after_daily[paired] - before[paired]))
        reward = delta if self.reward_mode == "delta" else max(delta, 0.0)
        return reward, self.reward_mode, delta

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
            if event["max_abs_pair_pearson"] > self.config["correlation_limit"]:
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
        l1_scaled = self.config["l1_scaled"]
        anchored = len(self.members) if self.weight_mode != "refit_all" else 0
        weights = self._weights_for(initial, ic, corr, n, single_ic)
        self.optimizations += 1
        event.update(adam_steps=steps, initial_candidate_weight=single_ic,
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
        after_daily, _ = daily_ic(values, self.labels)
        score = finite_mean(after_daily)
        if score is None:
            event["reason"] = "combination_ic_unavailable"
            return event
        reward, basis, paired_delta = self._reward(after_daily, score)
        previous = self.combination_pearson_ic
        if anchored:
            assert np.array_equal(weights[:anchored], self.weights[:anchored]), "anchored weights changed"
        self.members, self.weights, self.corr = members, weights, corr
        self.combination_pearson_ic = score
        self.combination_daily_ic = after_daily
        event.update(reward=reward, reward_basis=basis,
                     paired_delta_train_pearson_ic=paired_delta,
                     combination_train_pearson_ic=score,
                     delta_combination_train_pearson_ic=None if previous is None else score - previous,
                     pool_size=len(self.members),
                     anchored_members=anchored)
        return event

    def _normalize(self, raw):
        return normalize(raw, self.eligible, fill=True)
