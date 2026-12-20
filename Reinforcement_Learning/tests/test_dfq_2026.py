"""Unit tests for the four-stage paired inference helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_2026 import stats


def test_newey_west_matches_sample_formula_at_zero_lag():
    rng = np.random.default_rng(7)
    values = rng.normal(0.0, 0.01, 500)
    expected = values.std(ddof=0) / np.sqrt(values.size)
    assert stats.newey_west_se(values, lag=0) == pytest.approx(expected, rel=1e-12)


def test_newey_west_widens_with_positive_autocorrelation():
    rng = np.random.default_rng(11)
    noise = rng.normal(0.0, 1.0, 4000)
    series = np.zeros_like(noise)
    for i in range(1, len(noise)):
        series[i] = 0.8 * series[i - 1] + noise[i]
    assert stats.newey_west_se(series, lag=3) > 1.5 * stats.newey_west_se(series, lag=0)


def test_block_bootstrap_is_deterministic_and_centered():
    values = np.linspace(-0.02, 0.03, 200)
    first = stats.block_means(values, 5, 2000, 20261201)
    second = stats.block_means(values, 5, 2000, 20261201)
    np.testing.assert_array_equal(first, second)
    assert abs(first.mean() - values.mean()) < 0.003


def test_paired_difference_recovers_constant_shift():
    index = pd.date_range("2026-01-01", periods=60, freq="D")
    left = pd.Series(0.002, index=index)
    right = pd.Series(0.001, index=index)
    result = stats.paired_difference(left, right, label="synthetic", draws=500)
    assert result["days"] == 60
    assert result["mean_bp_per_day"] == pytest.approx(10.0)
    assert result["cumulative_return_gap_pp"] > 0
    assert result["hac_95_ci_bp"][0] == pytest.approx(result["hac_95_ci_bp"][1])


def test_paired_difference_requires_identical_dates():
    left = pd.Series([0.1, 0.2], index=pd.date_range("2026-01-01", periods=2))
    right = pd.Series([0.1, 0.2], index=pd.date_range("2026-01-02", periods=2))
    with pytest.raises(ValueError):
        stats.paired_difference(left, right, label="mismatch", draws=10)
