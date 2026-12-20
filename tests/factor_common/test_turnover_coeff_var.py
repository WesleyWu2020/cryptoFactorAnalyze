"""Exact turnover CV formula and external market-cap input contract."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_common.data_provider import DataProvider
from factor_common.loader import load_factor
from factor_common.validation import scan_future_leaks


FACTOR = Path(__file__).resolve().parents[2] / "factor_analyse/factor_mining/TurnoverCoeffVar.py"


def test_turnover_coeff_var_uses_quote_volume_over_daily_cap():
    spec = load_factor(FACTOR)
    dates = pd.date_range("2024-01-01", periods=25, freq="D")
    cap = pd.DataFrame({"stable": np.arange(1.0, 26.0) * 1e6,
                        "bursty": np.arange(1.0, 26.0) * 1e6}, index=dates)
    ratios = pd.DataFrame({"stable": np.full(25, 0.1),
                           "bursty": np.array([0.1, 0.2] * 12 + [0.1])}, index=dates)
    amount = cap * ratios
    out = spec.calc_factor({"quote_volume": amount, "market_cap_usd": cap})
    expected = ratios.rolling(20, min_periods=20).std(ddof=1) / ratios.rolling(20, min_periods=20).mean()
    pd.testing.assert_frame_equal(out, expected, atol=1e-14)
    cutoff = dates[21]
    truncated = spec.calc_factor({
        "quote_volume": amount.loc[:cutoff],
        "market_cap_usd": cap.loc[:cutoff],
    })
    pd.testing.assert_frame_equal(out.loc[:cutoff], truncated)
    assert out.iloc[19]["stable"] < out.iloc[19]["bursty"]
    assert spec.setting["factor_direction"] == -1
    assert scan_future_leaks([FACTOR]) == []


def test_market_cap_provider_requires_real_observations_and_no_fill(h5_fixture):
    source = Path(h5_fixture).parent / "market_cap_usd_daily.csv"
    source.write_text(
        "date,instrument,market_cap_usd\n"
        "2024-01-03,AUSDT,1000000\n"
        "2024-01-05,AUSDT,1200000\n",
        encoding="utf-8",
    )
    dp = DataProvider(h5_fixture)
    assert "market_cap_usd" in dp.list_datas()
    cap = dp.get_single_data("market_cap_usd", start="2024-01-03", end="2024-01-05")
    assert cap.loc["2024-01-03", "AUSDT"] == 1e6
    assert np.isnan(cap.loc["2024-01-04", "AUSDT"])
    capped = DataProvider(h5_fixture, as_of="2024-01-04")
    assert capped.get_single_data("market_cap_usd", start="2024-01-03", end="2024-01-05").index.max() == pd.Timestamp("2024-01-04")


def test_market_cap_provider_rejects_missing_file_and_duplicate_rows(h5_fixture):
    dp = DataProvider(h5_fixture)
    with pytest.raises(FileNotFoundError, match="market_cap_usd requires"):
        dp.get_single_data("market_cap_usd", start="2024-01-03", end="2024-01-03")
    source = Path(h5_fixture).parent / "market_cap_usd_daily.csv"
    source.write_text(
        "date,instrument,market_cap_usd\n"
        "2024-01-03,AUSDT,1000000\n"
        "2024-01-03,AUSDT,1200000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate date/instrument"):
        dp.get_single_data("market_cap_usd", start="2024-01-03", end="2024-01-03")
