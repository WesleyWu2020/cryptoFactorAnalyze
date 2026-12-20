"""Unit tests for the post-hoc gbdt_static review helpers."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import ml_rolling_static_review as review
from Reinforcement_Learning.grammar import FEATURE_SETS


def test_feature_groups_partition_ext_v2():
    groups = review.FEATURE_GROUPS
    assert len(groups["core14"]) == 14
    assert len(groups["intraday9"]) == 9
    assert len(groups["new8"]) == 8
    combined = groups["core14"] + groups["intraday9"] + groups["new8"]
    assert combined == list(FEATURE_SETS["ext_v2"])
    assert len(combined) == 31


def test_half_life_from_ratio_interpolates_crossing():
    horizons = tuple(range(1, 11))
    ratios = [1.0, 0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.1, 0.05, 0.0]
    value, note = review._half_life_from_ratio(horizons, ratios)
    # ratios[3]=0.7 at h=4 and ratios[4]=0.4 at h=5 -> 4 + (0.7-0.5)/(0.7-0.4) = 4.6667
    assert value == pytest.approx(4 + 0.2 / 0.3)
    assert "h=4~5" in note
    value, note = review._half_life_from_ratio(horizons, [1.0] * 10)
    assert value is None and "保留" in note
    value, note = review._half_life_from_ratio(horizons, [np.nan] * 10)
    assert value is None


def test_half_life_vs_peak_and_no_decay():
    horizons = tuple(range(1, 11))
    means = [0.05, 0.08, 0.12, 0.10, 0.08, 0.05, 0.04, 0.03, 0.02, 0.02]
    peak_h, peak_ic, half, note = review._half_life_vs_peak(horizons, means)
    assert peak_h == 3 and peak_ic == pytest.approx(0.12)
    # half of peak = 0.06: between h=5 (0.08) and h=6 (0.05)
    expected = 5 + (0.08 - 0.06) / (0.08 - 0.05)
    assert half == pytest.approx(expected)
    peak_h, peak_ic, half, note = review._half_life_vs_peak(horizons, list(np.linspace(0.05, 0.25, 10)))
    assert peak_h == 10 and half is None and "未回落" in note


def test_acf_half_life_short_and_smooth():
    rng = np.random.default_rng(5)
    # AR(1) with phi=0.7 -> theoretical half-life ~ log(0.5)/log(0.7) ~ 1.94
    phi = 0.7
    values = [rng.normal()]
    for _ in range(4000):
        values.append(phi * values[-1] + rng.normal(scale=0.3))
    series = pd.Series(values, index=pd.date_range("2025-01-01", periods=len(values), freq="D"))
    acf1, half, note = review._acf_half_life(series)
    assert acf1 == pytest.approx(series.autocorr(lag=1), abs=1e-9)
    assert 1.2 < half < 3.0
    alternating = pd.Series(np.tile([1.0, -1.0], 100),
                            index=pd.date_range("2025-01-01", periods=200, freq="D"))
    acf1, half, note = review._acf_half_life(alternating)
    assert acf1 < 0.5 and half == 1.0 and "≤1" in note


def test_nav_drawdown_and_compare():
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    series = pd.Series([0.0, 100.0, -100.0], index=dates)
    nav = review._nav_from_bp(series)
    assert nav.iloc[0] == 1.0
    assert nav.iloc[1] == pytest.approx(1.0)
    assert nav.iloc[2] == pytest.approx(1.01)
    assert nav.iloc[-1] == pytest.approx(1.01 * (1 - 0.01))
    dd = review._drawdown(nav)
    assert dd.min() == pytest.approx((1.01 * 0.99) / (1.01) - 1)
    check = review._cmp_series("equal", series, series)
    assert check["pass"] and check["max_abs_diff"] == 0.0
    with pytest.raises(AssertionError):
        review._cmp_series("different", series, series + 1e-4)
    missing = series.copy()
    missing.iloc[1] = np.nan
    with pytest.raises(AssertionError):
        review._cmp_series("mask", series, missing)


def test_monthly_rows_compound_and_split():
    dates = pd.to_datetime(["2025-01-30", "2025-01-31", "2025-02-01"])
    frame = pd.DataFrame({
        "date": dates,
        "net": [10.0, -20.0, 30.0],
        "price": [12.0, -18.0, 32.0],
        "funding": [-0.5, -0.5, -0.5],
        "fee": [1.0, 1.0, 1.0],
        "slip": [0.5, 0.5, 0.5],
        "turnover": [0.2, 0.1, 0.3],
    })
    ic = pd.Series([0.1, 0.2, -0.1], index=dates)
    rows = review._monthly_rows(frame, ic, "2025", "test", "model")
    assert [row["month"] for row in rows] == ["2025-01", "2025-02"]
    jan = rows[0]
    assert jan["days"] == 2
    assert jan["net_bp_day"] == pytest.approx(-5.0)
    assert jan["price_bp_day"] == pytest.approx(-3.0)
    assert jan["net_return_pct"] == pytest.approx(((1 + 10 / 1e4) * (1 - 20 / 1e4) - 1) * 100)
    assert jan["rank_ic"] == pytest.approx(0.15)
    assert rows[1]["net_bp_day"] == pytest.approx(30.0)


def test_summary_row_identity_and_overlay_diff():
    dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
    net = np.array([10.0, 0.0, -5.0])
    frame = pd.DataFrame({
        "date": dates, "net": net, "price": net + 1.0, "funding": np.zeros(3),
        "fee": np.full(3, 0.5), "slip": np.full(3, 0.5), "turnover": np.full(3, 0.1),
    })
    ic = pd.Series([0.1, np.nan, 0.3], index=dates)
    diff = pd.Series([1.0, 2.0, 3.0], index=dates)
    row = review._summary_row(frame, "2025", "full", "overlay_x", ic, diff)
    assert row["days"] == 3
    assert row["mean_net_bp"] == pytest.approx(np.mean(net))
    assert row["mean_cost_bp"] == pytest.approx(1.0)
    assert row["mean_rank_ic"] == pytest.approx(0.2)
    assert row["mean_diff_vs_base_bp"] == pytest.approx(2.0)
    assert row["total_return_pct"] == pytest.approx((np.prod(1 + net / 1e4) - 1) * 100)
