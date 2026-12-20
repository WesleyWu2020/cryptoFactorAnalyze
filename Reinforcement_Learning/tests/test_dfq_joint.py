"""Pure-helper tests for the joint 2024/2025 DFQ experiment."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import joint


def test_spearman_handles_small_and_tied_samples():
    assert joint._spearman([1, 2], [1, 2])["rho"] is None
    assert joint._spearman([1, 1, 1, 1], [1, 2, 3, 4])["rho"] is None
    result = joint._spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
    assert result["rho"] == pytest.approx(1.0) and result["n"] == 5
    assert joint._spearman([1, 2, None, 4], [1, 2, 3, 4])["n"] == 3


def test_plain_converts_numpy_and_timestamps():
    payload = {"a": np.int64(2), "b": np.float32(1.5), "c": [np.bool_(True)],
               "d": pd.Timestamp("2025-01-01"), "e": np.array([1, 2])}
    plain = joint._plain(payload)
    assert plain == {"a": 2, "b": 1.5, "c": [True], "d": "2025-01-01", "e": [1, 2]}


def test_forward_shortlist_prefers_ok_full_reward_within_arm():
    items = [
        {"arm": "joint_ppo", "key": "a", "rpn": [1, 2], "direction": 1, "full_status": "ok", "full_reward": .2},
        {"arm": "joint_ppo", "key": "b", "rpn": [1, 2], "direction": 1, "full_status": "ok", "full_reward": .9},
        {"arm": "joint_ppo", "key": "c", "rpn": [1, 2], "direction": 1, "full_status": "unavailable",
         "full_reward": .95},
        {"arm": "joint_random", "key": "d", "rpn": [1, 2], "direction": -1, "full_status": "ok",
         "full_reward": .5},
    ]
    chosen = joint.forward_shortlist(items, per_arm=1)
    assert [item["key"] for item in chosen] == ["b", "d"]


def test_build_banks_keeps_per_arm_membership_and_direction():
    items = [
        {"arm": "joint_ppo", "key": "k1", "formula": "Rank(close)", "ast": ["Rank", ["close"]],
         "rpn": ["close", "Rank"], "direction": -1, "train_ic_signed": -.02, "full_reward": .1},
        {"arm": "joint_random", "key": "k1", "formula": "Rank(close)", "ast": ["Rank", ["close"]],
         "rpn": ["close", "Rank"], "direction": 1, "train_ic_signed": .03, "full_reward": .2},
    ]
    banks = joint.build_banks(items)
    assert [bank["arm"] for bank in banks] == ["joint_ppo", "joint_random"]
    assert [member["weight"] for member in banks[0]["members"]] == [-.1]
    assert [member["weight"] for member in banks[1]["members"]] == [.1]
    assert banks[0]["members"][0]["single_train_pearson_ic"] == -.02
    assert len(banks[0]["members"]) == 1 and len(banks[1]["members"]) == 1
