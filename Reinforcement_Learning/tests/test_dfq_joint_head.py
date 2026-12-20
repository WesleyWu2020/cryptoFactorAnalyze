import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements import joint_head


def test_block_stats_shapes_and_intervals():
    rng = np.random.default_rng(3)
    series = pd.Series(rng.normal(0.5, 1.0, 120), index=pd.date_range("2025-01-01", periods=120, freq="D"))
    stats = joint_head.block_stats(series, block=10, draws=500, seed=1)
    assert stats["days"] == 120
    assert abs(stats["mean"] - series.mean()) < 1e-12
    assert stats["low90"] <= stats["mean"] <= stats["high90"]
    assert stats["se"] > 0 and stats["t"] is not None
    constant = pd.Series(0.25, index=series.index)
    flat = joint_head.block_stats(constant, block=10, draws=200, seed=1)
    assert flat["mean"] == 0.25 and flat["se"] == 0 and flat["t"] is None
    short = joint_head.block_stats(pd.Series([1.0, 2.0]), block=5, draws=100)
    assert short["days"] == 2 and short["t"] is None


def test_series_stats_monthly_and_quarterly_accounting():
    index = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    values = np.full(len(index), 1.0)
    values[index.month == 2] = -0.5
    diff = pd.Series(values, index=index)
    stats, monthly, quarterly = joint_head._series_stats(diff, "2025-01-01", "2025-12-31")
    assert stats["days"] == len(index)
    assert stats["months"] == 12 and stats["quarters"] == 4
    assert stats["positive_months"] == 11
    assert stats["positive_quarters"] == 4  # one soft month leaves every quarter mean positive
    assert monthly.loc[pd.Period("2025-02", freq="M")] == -0.5
    assert stats["mean_bp"] == values.mean()


def test_build_banks_orders_members_and_signs():
    accepted = [
        {"arm": "joint_ppo", "key": "a", "formula": "F(a)", "ast": {"n": "a"}, "rpn": ["a"],
         "weight": 0.0, "single_train_pearson_ic": 0.1, "full_reward": 0.2, "robust_reward": 0.1,
         "rank_in_arm": 2, "direction": -1},
        {"arm": "joint_ppo", "key": "b", "formula": "F(b)", "ast": {"n": "b"}, "rpn": ["b"],
         "weight": 0.0, "single_train_pearson_ic": -0.2, "full_reward": 0.5, "robust_reward": 0.4,
         "rank_in_arm": 1, "direction": 1},
        {"arm": "joint_random", "key": "c", "formula": "F(c)", "ast": {"n": "c"}, "rpn": ["c"],
         "weight": 0.0, "single_train_pearson_ic": 0.0, "full_reward": 0.1, "robust_reward": 0.05,
         "rank_in_arm": 1, "direction": -1},
    ]
    banks = joint_head.build_banks({"accepted": accepted})
    assert [bank["arm"] for bank in banks] == ["joint_ppo", "joint_random"]
    ppo = banks[0]
    assert ppo["seed"] == 0 and [member["key"] for member in ppo["members"]] == ["b", "a"]
    assert [member["weight"] for member in ppo["members"]] == [0.1, -0.1]
    assert ppo["members"][0]["rank_in_arm"] == 1
    assert len(banks[1]["members"]) == 1
