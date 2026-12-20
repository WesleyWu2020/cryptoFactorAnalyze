"""Purged, synchronous DFQ reward with an isolated, fixed-anchor fit per fold."""
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd

from factor_common.labels import make_labels
from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements.syntax import canonical
from Reinforcement_Learning.pool import daily_ic, normalize

from .alpha import signed_overlap
from .common import Account, label_days, prefix


@dataclass(frozen=True)
class Fold:
    name: str
    fit_end: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp


def fold_plan(start, end):
    """At most the last three complete reward quarters, after one fit quarter."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    quarters = pd.period_range(start, end, freq="Q")
    quarters = [q for q in quarters if q.start_time >= start and q.end_time.normalize() <= end]
    return tuple(Fold(f"T{i}", q.start_time - pd.Timedelta(days=1),
                      q.start_time, q.end_time.normalize())
                 for i, q in enumerate(quarters[1:][-3:], 1))


def reward_score(r, h, n, s, v, tokens, token_limit, turnover, coverage):
    """The frozen Full formula, or its normalized Fast subset when n is None."""
    def z(value, scale):
        return float(np.clip(value / scale, -3, 3))

    penalty = .05 * tokens / token_limit + .10 * min(1, max(0, .85 - coverage) / .15)
    shared = .25 * z(r, .005) + .25 * z(h, 10) + .15 * z(s, 1) + .15 * (2 * v - 1)
    if n is None:
        return float(np.clip(shared / .80 - penalty, -3, 3))
    penalty += .10 * min(2, max(0, turnover) / .01)
    return float(np.clip(shared + .20 * z(n, 2) - penalty, -3, 3))


def paired_rank(candidate, base, labels, usable, minimum=8, *, rank=True):
    joint_labels = np.where(usable & np.isfinite(base) & np.isfinite(candidate), labels, np.nan)
    new, count = daily_ic(candidate, joint_labels, rank=rank)
    old, _ = daily_ic(base, joint_labels, rank=rank)
    return np.where(count >= minimum, new - old, np.nan)


def _tail(weights, returns):
    positive = np.maximum(weights, 0)
    negative = np.maximum(-weights, 0)
    valid = ((positive.sum(axis=1) > 0) & (negative.sum(axis=1) > 0)
             & ~((weights != 0) & ~np.isfinite(returns)).any(axis=1))
    observed = np.where(np.isfinite(returns), returns, 0.0)
    result = np.full(len(weights), np.nan)
    result[valid] = ((positive[valid] * observed[valid]).sum(axis=1) / positive[valid].sum(axis=1)
                     - (negative[valid] * observed[valid]).sum(axis=1) / negative[valid].sum(axis=1))
    return result


def paired_tail(candidate, base, returns):
    return 1e4 * (_tail(candidate, returns) - _tail(base, returns))


def _base_score(market, pool):
    eligible = market.eligible.to_numpy()
    signal = np.zeros(eligible.shape)
    for member, weight in zip(pool.members, pool.weights, strict=True):
        signal += weight * np.nan_to_num(normalize(market.evaluator(member.node).to_numpy(),
                                                   eligible, fill=True), nan=0.0)
    return pd.DataFrame(np.where(eligible, signal, np.nan),
                        index=market.eligible.index, columns=market.eligible.columns)


def isolated_direction(pool, node):
    """Use the existing A2 optimizer on a disposable copy of the five anchors."""
    working = copy(pool)
    working.single_ic_cache = {}
    event = working.propose(node)
    weight = next((float(w) for member, w in zip(working.members, working.weights, strict=True)
                   if member.node == node and all(m.node != node for m in pool.members)), None)
    return {"direction": int(np.sign(weight)) if weight else None, "weight": weight,
            "fit_status": event["reason"], "fit_reward": event.get("reward"),
            "fit_residual": event.get("residual")}


def _fit_pool(market, config, grammar):
    pool = runner.make_pool(market, {**config, "reward_mode": "residual_fixed"})
    runner.init_pool(pool, grammar)
    return pool


class _Quarter:
    def __init__(self, market, fit_market, fold, config, grammar):
        self.fold = fold
        self.pool = _fit_pool(fit_market, config, grammar)
        self.days = label_days(market, fold.start, fold.end)
        self.account = Account(market, fold.start, fold.end)
        self.base = _base_score(market, self.pool).loc[self.days]
        self.base_targets = self.account.targets(self.base)
        self.eligible = market.eligible.loc[self.days].to_numpy()
        self.labels = market.labels.loc[self.days].to_numpy()
        opens = self.account.opens
        self.returns = make_labels(opens.where(np.isfinite(opens) & (opens > 0)), 5).loc[self.account.days]
        self.base_book = None
        self.deltas = OrderedDict()

    def ledger_delta(self, targets):
        if targets.equals(self.base_targets):
            return 0., 0.
        if self.base_book is None:
            self.base_book = self.account.run(self.base_targets)
        key = hashlib.sha256(targets.to_numpy(copy=True).tobytes()).digest()
        if key not in self.deltas:
            ledger = self.account.run(targets)
            self.deltas[key] = (float((ledger.net_bp - self.base_book.net_bp).mean()),
                                float((ledger.turnover - self.base_book.turnover).mean()))
            if len(self.deltas) > 2048:
                self.deltas.popitem(last=False)
        self.deltas.move_to_end(key)
        return self.deltas[key]

    def measure(self, node, raw, full):
        fit = isolated_direction(self.pool, node)
        data = {"name": self.fold.name, "fit_end": self.fold.fit_end.date().isoformat(),
                "start": self.fold.start.date().isoformat(), "end": self.fold.end.date().isoformat(),
                "last_eval_signal": self.days[-1].date().isoformat(),
                "last_fit_signal": self.pool.residual_dates[-1].date().isoformat(), **fit}
        if not fit["direction"]:
            return {**data, "status": "fit_unavailable"}, None
        raw = raw.loc[self.days].to_numpy()
        keep = np.isfinite(raw) & self.eligible
        coverage = float(keep.sum() / max(self.eligible.sum(), 1))
        data["coverage"] = coverage
        if coverage < .70:
            return {**data, "status": "coverage"}, None
        z = normalize(raw, self.eligible, fill=True)
        new = self.base + fit["weight"] * z
        ranks = paired_rank(new.to_numpy(), self.base.to_numpy(), self.labels, keep)
        data["rank_days"] = int(np.isfinite(ranks).sum())
        if data["rank_days"] < 40:
            return {**data, "status": "rank_days"}, None
        targets = self.account.targets(new)
        tails = paired_tail(targets.to_numpy(), self.base_targets.to_numpy(), self.returns.to_numpy())
        data["tail_days"] = int(np.isfinite(tails).sum())
        if data["tail_days"] < 8:
            return {**data, "status": "tail_days"}, None
        signal = pd.DataFrame(fit["direction"] * normalize(raw, self.eligible, fill=False),
                              index=self.base.index, columns=self.base.columns)
        standalone = self.account.targets(signal)
        overlap = signed_overlap(standalone, self.base_targets)
        if overlap is None:
            return {**data, "status": "overlap_unavailable"}, None
        active = standalone.abs().sum(axis=1).gt(0) & self.base_targets.abs().sum(axis=1).gt(0)
        turnover = float(standalone.diff().loc[active & active.shift(fill_value=False)].abs().sum(axis=1).mean() / 2)
        data.update(status="ok", rank_ic=float(np.nanmean(ranks)), tail_bp=float(np.nanmean(tails)),
                    novelty=1 - overlap, target_turnover=turnover if np.isfinite(turnover) else None,
                    no_target_change=targets.equals(self.base_targets))
        if full:
            data["net_bp"], data["turnover"] = self.ledger_delta(targets)
        return data, standalone


class TemporalReward:
    def __init__(self, market, config, grammar, *, fast=False, minimum_folds=None):
        self.market = market
        self.grammar = grammar
        self.fast = fast
        self.plan = fold_plan(market.start, market.maturity)
        self.quarters = tuple(_Quarter(market, self._fit_prefix(fold.fit_end), fold, config, grammar)
                              for fold in self.plan) if len(self.plan) >= 2 else ()
        self.annual_pool = _fit_pool(market, config, grammar)
        self.minimum_folds = len(self.quarters) if minimum_folds is None else int(minimum_folds)
        self._directions = {}
        self._last_behavior = (None, None)

    def _fit_prefix(self, cutoff):
        market = prefix(self.market, cutoff)
        market.sample = np.flatnonzero(market.score_dates)[::market.config["train_stride"]]
        return market

    def final_direction(self, node):
        if node not in self._directions:
            self._directions[node] = isolated_direction(self.annual_pool, node)
        return self._directions[node].copy()

    def evaluate(self, node, *, full=None, ablations=False):
        full = not self.fast if full is None else full
        base = {"reward": -1.0, "status": "cold_start", "folds": []}
        self._last_behavior = (node, None)
        if not self.quarters:
            return base
        raw = self.market.evaluator(node)
        results = [quarter.measure(node, raw, full) for quarter in self.quarters]
        records = [entry for entry, _ in results]
        usable = [entry for entry, _ in results if entry["status"] == "ok"]
        cold = [entry["name"] for entry in records if entry["status"] != "ok"]
        if len(usable) < self.minimum_folds:
            return {**base, "status": "unavailable", "folds": records, "cold_start_folds": cold}
        r = [entry["rank_ic"] for entry in usable]

        def avg(metric):
            return float(np.mean([entry[metric] for entry in usable]))

        args = dict(r=float(np.mean(r)), h=avg("tail_bp"), n=avg("net_bp") if full else None,
                    s=2 * float(np.mean(np.array(r) > 0)) - 1 - min(1, float(np.std(r, ddof=1)) / .01)
                    if len(r) > 1 else 0.,
                    v=avg("novelty"), tokens=len(node.rpn()), token_limit=self.grammar.max_tokens,
                    turnover=avg("turnover") if full else None,
                    coverage=min(entry["coverage"] for entry in usable))
        changes = sum(a["direction"] != b["direction"] for a, b in zip(usable, usable[1:]))
        result = {"reward": reward_score(**args), "status": "ok", "folds": records,
                  "components": args, "direction_changes": changes,
                  "available_folds": len(usable), "cold_start_folds": cold}
        if ablations and full:
            result["ablations"] = {metric: reward_score(**{**args, metric: value})
                                   for metric, value in (("h", 0.), ("n", 0.), ("s", 0.),
                                                         ("v", .5), ("turnover", 0.))}
        turnover = [entry["target_turnover"] for entry in usable if entry["target_turnover"] is not None]
        self._last_behavior = (node, {"overlap": 1 - args["v"],
                                      "turnover": float(np.mean(turnover)) if turnover else None,
                                      "targets": pd.concat([target for entry, target in results
                                                            if entry["status"] == "ok"])})
        return result

    def behavior(self, node):
        if self._last_behavior[0] != node:
            self.evaluate(node, full=False)
        return self._last_behavior[1]


class RewardAdapter:
    """Change the PPO feedback independently of the existing pool admission."""
    def __init__(self, pool, evaluator):
        self.pool = pool
        self.evaluator = evaluator
        self.seen = set()

    def propose(self, node):
        key = canonical(node)
        if key in self.seen:
            temporal = {"reward": -.25, "status": "duplicate", "folds": []}
        else:
            temporal = self.evaluator.evaluate(node)
            self.seen.add(key)
        event = self.pool.propose(node)
        return {**event, "original_reward": event["reward"], "original_reward_basis": event.get("reward_basis"),
                "reward": temporal["reward"], "reward_basis": "temporal_fast" if self.evaluator.fast else "temporal_full",
                "temporal": temporal}
