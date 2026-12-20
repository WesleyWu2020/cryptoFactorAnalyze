"""Small contract tests for the user-specified VolumeCoeffVar formula."""

from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.loader import load_factor
from factor_common.validation import scan_future_leaks


FACTOR = Path(__file__).resolve().parents[2] / "factor_analyse/factor_mining/VolumeCoeffVar.py"


def test_volume_coeff_var_matches_formula_and_prefers_stable_volume():
    spec = load_factor(FACTOR)
    dates = pd.date_range("2024-01-01", periods=25, freq="D")
    stable = np.full(25, 10.0)
    bursty = np.array([10.0, 20.0] * 12 + [10.0])
    volume = pd.DataFrame({"stable": stable, "bursty": bursty}, index=dates)

    out = spec.calc_factor({"volume": volume})
    expected = volume.rolling(20, min_periods=20).std(ddof=1) / volume.rolling(20, min_periods=20).mean()
    pd.testing.assert_frame_equal(out, expected)
    assert out.iloc[19]["stable"] < out.iloc[19]["bursty"]
    assert spec.setting["factor_direction"] == -1
    assert scan_future_leaks([FACTOR]) == []


def test_volume_coeff_var_requires_full_observed_window_and_has_no_lookahead():
    spec = load_factor(FACTOR)
    dates = pd.date_range("2024-01-01", periods=25, freq="D")
    volume = pd.DataFrame({"coin": np.arange(1.0, 26.0)}, index=dates)
    full = spec.calc_factor({"volume": volume})
    cutoff = spec.calc_factor({"volume": volume.loc[: dates[21]]})
    pd.testing.assert_frame_equal(full.loc[: dates[21]], cutoff)

    volume.loc[dates[10], "coin"] = 0.0
    with_gap = spec.calc_factor({"volume": volume})
    assert with_gap.loc[dates[19] : dates[25 - 1], "coin"].isna().all()
