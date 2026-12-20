from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_generalization.tasks import (
    CrossTimeReward, TaskSampler, assert_label_maturity, causal_states, perturb, registered_quarters,
)


def test_quarter_tasks_are_causal_mature_and_exclude_outer_period():
    tasks = registered_quarters("2024-01-01", "2025-12-31", outer_start="2025-01-01")
    assert [task.name for task in tasks] == ["T1", "T2", "T3"]
    market = SimpleNamespace(open=pd.DataFrame(index=pd.date_range("2024-01-01", "2024-12-31")))
    for task in tasks:
        assert assert_label_maturity(market, task)
        assert task.last_fit_signal < task.eval_start
        assert task.last_eval_signal == task.eval_end - pd.Timedelta(days=6)
    varied = perturb(tasks[0], phase=1, cost_scale=1.25, asset_group="liquid")
    assert varied.phase == 1 and varied.cost_scale == 1.25


def test_causal_regime_does_not_change_when_future_is_modified():
    dates = pd.date_range("2024-01-01", periods=100)
    columns = list("abcdefgh")
    values = pd.DataFrame(100 * np.exp(np.linspace(0, .1, 800)).reshape(100, 8),
                          index=dates, columns=columns)
    volume = pd.DataFrame(np.arange(800).reshape(100, 8) + 100, index=dates, columns=columns)
    full = causal_states(values, volume)
    short = causal_states(values.loc[:dates[69]], volume.loc[:dates[69]])
    pd.testing.assert_frame_equal(full.loc[:dates[69]], short)


class Evaluator:
    def __init__(self, reward):
        self.reward = reward

    def evaluate(self, node, *, full=False):
        return {"reward": self.reward, "status": "ok", "folds": [{"net_bp": self.reward}]}

    def behavior(self, node):
        return {"overlap": .5, "turnover": .1, "targets": pd.DataFrame([[.5, -.5]])}

    def final_direction(self, node):
        return {"direction": 1}


def test_cross_time_reward_samples_batch_and_penalizes_task_dispersion():
    tasks = registered_quarters("2024-01-01", "2024-12-31")
    sampler = TaskSampler(tasks, seed=41, batch_size=2)
    evaluators = {"T1": Evaluator(1.), "T2": Evaluator(1.), "T3": Evaluator(-1.)}
    scorer = CrossTimeReward(evaluators, sampler)
    first = scorer.evaluate("formula")
    assert first["status"] == "ok" and first["components"]["task_count"] == 2
    first_batch = [task.name for task in scorer.current]
    second_batch = [task.name for task in scorer.begin_batch()]
    replay = TaskSampler(tasks, seed=41, batch_size=2)
    assert [task.name for task in replay.draw()] == first_batch
    assert [task.name for task in replay.draw()] == second_batch
    assert scorer.final_direction("formula")["direction"] == 1


def test_any_unavailable_task_abstains_instead_of_cherry_picking():
    tasks = registered_quarters("2024-01-01", "2024-06-30")
    class Unavailable(Evaluator):
        def evaluate(self, node, *, full=False):
            return {"reward": -1., "status": "cold_start", "folds": []}
    scorer = CrossTimeReward({"T1": Unavailable(1)}, TaskSampler(tasks, seed=1, batch_size=1))
    assert scorer.evaluate("x")["status"] == "task_unavailable"
