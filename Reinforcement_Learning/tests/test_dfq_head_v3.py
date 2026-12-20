"""Unit tests for the DFQ v3 diagnostics and validation helpers."""
import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements import ceiling, diagnostics, head_v3, net_eval


def test_magnitude_new_is_gross_share():
    base = [{"weight": 0.01}, {"weight": -0.02}, {"weight": 0.03}]
    stats = net_eval.magnitude_stats(base)
    assert stats["old"] == 0.1 * (0.01 + 0.02 + 0.03) / 3
    assert stats["new"] == 0.1 * (0.01 + 0.02 + 0.03)
    assert abs(stats["new"] / stats["old"] - 3.0) < 1e-12


def test_net_max_t_identifies_strong_series():
    index = pd.date_range("2025-01-01", periods=120, freq="D")
    rng = np.random.default_rng(7)
    series = {
        "strong": pd.Series(3.0 + rng.normal(0, 0.5, len(index)), index=index),
        "weak": pd.Series(0.0 + rng.normal(0, 0.5, len(index)), index=index),
        "negative": pd.Series(-3.0 + rng.normal(0, 0.5, len(index)), index=index),
    }
    gate = head_v3.max_test_net(series, draws=800, block=5)
    assert gate["family"] == 3 and gate["cutoff"] is not None
    assert gate["rows"]["strong"]["max_t_pass"] is True
    assert gate["rows"]["weak"]["max_t_pass"] is False
    assert gate["rows"]["negative"]["max_t_pass"] is False
    assert gate["rows"]["strong"]["mde_bp"] is not None
    assert gate["rows"]["strong"]["power_2bp"] >= gate["rows"]["weak"]["power_2bp"]


def test_net_max_t_empty_and_mde():
    gate = head_v3.max_test_net({}, draws=100)
    assert gate["family"] == 0 and gate["cutoff"] is None
    # Normal-quantile helper is symmetric around 0.5.
    assert abs(head_v3._normal_cdf(0.0) - 0.5) < 1e-12
    assert abs(head_v3._normal_cdf(1.959963984540054) - 0.975) < 1e-6
    assert head_v3.MDE_Z > 2.8


def test_subset_and_difference_permutation():
    values = pd.Series({"a": 5.0, "b": 4.0, "c": 0.0, "d": 0.0, "e": -1.0, "f": -2.0})
    result = diagnostics._subset_test(values, ["a", "b"], 2, draws=300, seed=1)
    assert result["observed_mean"] == 4.5
    assert result["p_value"] < 0.15
    diff = diagnostics._difference_test(values, ["a", "b"], ["e", "f"], draws=300, seed=2)
    assert diff["observed_diff"] == 6.0
    assert diff["p_one_sided"] < 0.05


def test_cross_rank_and_label_rank():
    values = np.array([[1.0, 2.0, 3.0], [0.5, 2.0, 4.0], [3.0, 3.0, 3.0]])
    eligible = np.ones_like(values, dtype=bool)
    ranked = ceiling._cross_rank(values, eligible)
    assert ranked.shape == values.shape
    assert ranked[0, 0] < ranked[0, 1] < ranked[0, 2]
    assert np.allclose(ranked[0], [-2 / 3, 0.0, 2 / 3])
    assert np.allclose(ranked[1], [-2 / 3, 0.0, 2 / 3])
    assert np.allclose(ranked[2], 0.0)
    labels = np.array([[1.0, 2.0, 3.0], [np.nan, 2.0, 4.0]])
    out = ceiling._label_rank(labels, np.ones_like(labels, dtype=bool))
    assert np.isnan(out[1, 0]) and np.isfinite(out[0]).all()
    assert out[0].min() == -2 / 3


def test_records_frame_flattens_modes():
    records = {"k": {"key": "k", "arm": "joint_ppo", "formula": "F", "status": "ok",
                     "standalone": {"net_bp": 1.5, "turnover": 0.2},
                     "overlay_new": {"mean_bp": 0.3, "net_bp": 0.3},
                     "smooth_10": {"mean_bp": 0.4}}}
    frame = net_eval.records_frame(records)
    assert frame.loc[0, "standalone_net_bp"] == 1.5
    assert frame.loc[0, "overlay_new_mean_bp"] == 0.3
    assert frame.loc[0, "smooth_10_mean_bp"] == 0.4
