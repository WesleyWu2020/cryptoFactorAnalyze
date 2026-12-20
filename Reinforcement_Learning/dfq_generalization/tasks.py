"""Random causal time tasks for PPO; no outer-period task can be registered."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_robustness.common import label_days


@dataclass(frozen=True)
class TimeTask:
    name: str
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    eval_start: pd.Timestamp
    eval_end: pd.Timestamp
    phase: int = 0
    cost_scale: float = 1.0
    asset_group: str = "all"

    def __post_init__(self):
        if not self.fit_start <= self.fit_end < self.eval_start <= self.eval_end:
            raise ValueError(f"invalid causal task boundaries: {self}")
        if self.phase not in (-1, 0, 1) or self.cost_scale <= 0:
            raise ValueError("invalid task perturbation")

    @property
    def last_fit_signal(self):
        return self.fit_end - pd.Timedelta(days=6)

    @property
    def last_eval_signal(self):
        return self.eval_end - pd.Timedelta(days=6)


def registered_quarters(start, end, *, outer_start=None):
    """All complete historical quarters after at least one fitting quarter."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    quarters = [q for q in pd.period_range(start, end, freq="Q")
                if q.start_time >= start and q.end_time.normalize() <= end]
    result = []
    for index, quarter in enumerate(quarters[1:], 1):
        if outer_start is not None and quarter.start_time >= pd.Timestamp(outer_start):
            continue
        result.append(TimeTask(f"T{index}", start, quarter.start_time - pd.Timedelta(days=1),
                               quarter.start_time, quarter.end_time.normalize()))
    return tuple(result)


def assert_label_maturity(market, task):
    """Both fitting and evaluation signals must have exited inside their stage."""
    fit = label_days(market, task.fit_start, task.fit_end)
    evaluation = label_days(market, task.eval_start, task.eval_end)
    if not len(fit) or fit[-1] != task.last_fit_signal:
        raise RuntimeError(f"unmatured fit labels for {task.name}")
    if not len(evaluation) or evaluation[-1] != task.last_eval_signal:
        raise RuntimeError(f"unmatured evaluation labels for {task.name}")
    return True


def causal_states(open_, quote_volume=None):
    """Regime tags at t use returns/volume strictly through t-1."""
    close = open_.where(np.isfinite(open_) & (open_ > 0))
    market_return = close.pct_change().median(axis=1)
    trend = market_return.rolling(20, min_periods=20).mean().shift(1)
    volatility = market_return.rolling(20, min_periods=20).std().shift(1)
    vol_reference = volatility.expanding(min_periods=20).median().shift(1)
    state = pd.DataFrame(index=open_.index)
    state["trend"] = np.select([trend > .002, trend < -.002], ["up", "down"], default="flat")
    state.loc[trend.isna(), "trend"] = "unknown"
    state["volatility"] = np.where(volatility > vol_reference, "high", "low")
    state.loc[(volatility - vol_reference).abs() <= 1e-12, "volatility"] = "normal"
    state.loc[volatility.isna() | vol_reference.isna(), "volatility"] = "unknown"
    if quote_volume is not None:
        liquidity = quote_volume.median(axis=1).rolling(20, min_periods=20).median().shift(1)
        reference = liquidity.expanding(min_periods=20).median().shift(1)
        state["liquidity"] = np.where(liquidity < reference, "low", "high")
        state.loc[liquidity.isna() | reference.isna(), "liquidity"] = "unknown"
    return state


def perturb(task, *, phase=0, cost_scale=1., asset_group="all"):
    """Explicit task variation; evaluators must consume every metadata field."""
    suffix = f"_p{phase}_c{cost_scale:g}_{asset_group}"
    return replace(task, name=task.name + suffix, phase=phase, cost_scale=cost_scale,
                   asset_group=asset_group)


class TaskSampler:
    def __init__(self, tasks, *, seed, batch_size):
        self.tasks = tuple(tasks)
        if not self.tasks or not 0 < batch_size <= len(self.tasks):
            raise ValueError("batch_size must be between one and registered task count")
        self.seed, self.batch_size = int(seed), int(batch_size)
        self.batch = 0

    def draw(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.batch]))
        ids = rng.choice(len(self.tasks), size=self.batch_size, replace=False)
        self.batch += 1
        return tuple(self.tasks[int(index)] for index in ids)


class CrossTimeReward:
    """Synchronous PPO scorer over one frozen batch of registered time tasks."""

    def __init__(self, evaluators, sampler, *, fast=False):
        self.evaluators = evaluators
        self.sampler = sampler
        self.fast = bool(fast)
        self.current = None
        self._last = (None, None)
        self.begin_batch()

    def begin_batch(self):
        self.current = self.sampler.draw()
        return self.current

    def evaluate(self, node, *, full=None, ablations=False):
        full = not self.fast if full is None else full
        records = []
        for task in self.current:
            result = self.evaluators[task.name].evaluate(node, full=full)
            records.append({"task": task.name, "phase": task.phase, "cost_scale": task.cost_scale,
                            "asset_group": task.asset_group, "result": result})
        if any(item["result"]["status"] != "ok" for item in records):
            return {"reward": -1., "status": "task_unavailable", "tasks": records,
                    "folds": []}
        rewards = np.array([item["result"]["reward"] for item in records], dtype=float)
        location = float(np.median(rewards))
        reward = float(np.clip(location - .25 * np.median(np.abs(rewards - location)), -3, 3))
        result = {"reward": reward, "status": "ok", "tasks": records,
                  "folds": [fold for item in records for fold in item["result"].get("folds", [])],
                  "components": {"task_median": location,
                                 "task_mad": float(np.median(np.abs(rewards - location))),
                                 "task_count": len(rewards)}}
        behaviors = [self.evaluators[item["task"]].behavior(node) for item in records]
        targets = [entry["targets"] for entry in behaviors if entry and entry.get("targets") is not None]
        overlap = [entry["overlap"] for entry in behaviors if entry and entry.get("overlap") is not None]
        turnover = [entry["turnover"] for entry in behaviors
                    if entry and entry.get("turnover") is not None]
        behavior = {"overlap": float(np.mean(overlap)) if overlap else None,
                    "turnover": float(np.mean(turnover)) if turnover else None,
                    "targets": pd.concat(targets) if targets else None}
        self._last = (node, behavior)
        return result

    def behavior(self, node):
        if self._last[0] != node:
            self.evaluate(node, full=False)
        return self._last[1]

    def final_direction(self, node):
        directions = [self.evaluators[task.name].final_direction(node).get("direction")
                      for task in self.current]
        return {"direction": directions[0] if directions and len(set(directions)) == 1 else None,
                "task_directions": directions}
