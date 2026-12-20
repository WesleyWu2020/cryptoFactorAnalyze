import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_generalization.consensus import (
    behavior_clusters, consensus, discovery_rate, negative_control_blocks,
)


def targets(value):
    dates = pd.date_range("2024-01-01", periods=60)
    return pd.DataFrame(np.tile([value, -value, 0, 0], (60, 1)),
                        index=dates, columns=list("abcd"))


def test_seed_repetition_cannot_pass_without_three_generalization_axes():
    record = {"seed": [1, 2, 3], "time": [1, 2], "parameter": [1, 2], "asset": [1, 2]}
    assert consensus(record)["pass"]
    seed_only = {"seed": [1, 2, 3], "time": [], "parameter": [1, 2], "asset": [1, 2]}
    result = consensus(seed_only)
    assert not result["pass"] and result["seed"]["role"] == "diagnostic_only"


def test_behavior_clusters_remove_equivalent_positions_not_just_formula_duplicates():
    returns = {"a": pd.Series(np.sin(np.arange(60) / 5)),
               "b": pd.Series(np.sin(np.arange(60) / 5)),
               "c": pd.Series(np.cos(np.arange(60) / 7))}
    clusters, diagnostics = behavior_clusters({"a": targets(.5), "b": targets(.5), "c": -targets(.5)},
                                              returns, min_days=40)
    assert clusters == [["a", "b"], ["c"]]
    assert diagnostics[0]["duplicate"]
    assert discovery_rate(len(clusters), 100)["per_10000"] == 200


def test_negative_control_preserves_cross_sections_and_changes_time_mapping():
    dates = pd.date_range("2024-01-01", periods=40)
    labels = pd.DataFrame(np.arange(80).reshape(40, 2), index=dates, columns=["a", "b"])
    moved = negative_control_blocks(labels, block=20, shift_blocks=1)
    assert moved.shape == labels.shape
    assert moved.iloc[0].equals(labels.iloc[20])
    assert sorted(map(tuple, moved.to_numpy())) == sorted(map(tuple, labels.to_numpy()))
    labels.iloc[-3:, :] = np.nan
    moved = negative_control_blocks(labels, block=20, shift_blocks=1)
    assert not (moved.notna() & labels.isna()).any(axis=None)
    assert moved.iloc[-3:].isna().all(axis=None)
    with pytest.raises(ValueError):
        negative_control_blocks(labels, block=20, shift_blocks=2)
