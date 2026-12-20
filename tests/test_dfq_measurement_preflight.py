"""Label-free checks for the proposed DFQ measurement design."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import preflight_dfq_measurement as preflight
from factor_common.backtest import run_target_backtest
from factor_common.profiles import resolve_profile


def _inputs(days=6):
    dates = pd.date_range("2025-05-01", periods=days, freq="D", name="date")
    symbols = pd.Index([f"C{i:02d}" for i in range(50)])
    base = pd.DataFrame(np.tile(np.arange(50, dtype=float), (days, 1)),
                        index=dates, columns=symbols)
    masks = pd.DataFrame(True, index=dates, columns=symbols)
    return base, masks


def test_common_support_uses_pit_denominator_and_same_keys():
    base, pit = _inputs()
    candidate = base.copy()
    quality, risk = pit.astype("boolean"), pit.copy()
    pit.iloc[0, 0] = False
    quality.iloc[0, 1] = pd.NA
    base.iloc[0, 2] = np.nan
    candidate.iloc[0, 3] = np.inf
    risk.iloc[0, 4] = False
    candidate.iloc[1, :10] = np.nan
    candidate.iloc[2, :11] = np.nan
    candidate.iloc[3, :] = 3.0
    pit.iloc[4, 9:] = False

    result = preflight.common_scores(base, candidate[candidate.columns[::-1]], pit, quality, risk)
    assert result["support"].iloc[0].sum() == 45
    assert result["days"]["pit"].tolist() == [49, 50, 50, 50, 9, 50]
    assert result["days"]["pass"].tolist() == [True, True, False, False, False, True]
    assert [result["excluded"][key].iloc[0].sum() for key in preflight.EXCLUSION_KEYS] == [1]*5
    for scores in result["scores"].values():
        assert scores.notna().equals(result["support"])
    first = result["scores"]["base"].iloc[0].dropna()
    assert first.mean() == pytest.approx(0)
    assert first.std(ddof=0) == pytest.approx(1)
    assert result["targets"]["base"].iloc[0, :5].eq(0).all()
    with pytest.raises(ValueError, match="duplicate"):
        preflight.common_scores(pd.concat([base, base.iloc[:1]]), candidate, pit, quality, risk)


def test_risk_history_excludes_signal_day_future_and_preserves_gap():
    base, _ = _inputs()
    day = base.index[0]
    dates = pd.date_range(day - pd.Timedelta(days=63), periods=68)
    rng = np.random.default_rng(7)
    history = pd.DataFrame(rng.normal(size=(len(dates), 3)), index=dates, columns=list("ABC"))
    short = history.loc[:day - pd.Timedelta(days=1)]
    cov = preflight.risk_covariance(history, day, list("ABC"))
    sample = short.iloc[-60:].cov().to_numpy()
    np.testing.assert_array_equal(cov, .5 * sample + .5 * np.diag(np.diag(sample)))
    history.loc[day:] = 1e10
    np.testing.assert_array_equal(preflight.risk_covariance(history, day, list("ABC")), cov)
    assert preflight.risk_covariance(history.drop(day - pd.Timedelta(days=3)), day, list("ABC")) is None


@pytest.mark.parametrize(("overlay", "expected"), [
    ([.8, .8, 1., 1.2, 0.], True),
    ([1., 1., 1., 1., 0., 0.], False),
    ([.2] * 6, False),
    ([0.] * 6, False),
    ([1., 1., 1., 1., np.nan], False),
])
def test_risk_gate_checks_rms_share_zero_and_missing(overlay, expected):
    table = pd.DataFrame({"replacement": 1.0, "overlay": overlay})
    assert preflight.risk_gate(table)["passed"] is expected


def test_target_risk_can_pass_or_fail_with_same_signal_scale():
    base, mask = _inputs()
    alternative = base.copy()
    for index in (9, 39):
        base.iloc[:, index:index+2] = [index + .49, index + .51]
        alternative.iloc[:, index:index+2] = [index + .95, index + .05]
    dates = pd.date_range(base.index[0] - pd.Timedelta(days=60), periods=66)
    risk_history = pd.DataFrame(np.random.default_rng(93).normal(0, .02, (66, 50)),
                                index=dates, columns=base.columns)
    aligned = preflight.common_scores(base, alternative, mask, mask, mask)
    aligned_risk = preflight.active_risk(aligned, risk_history)
    assert aligned_risk["replacement"].gt(0).all()
    assert preflight.risk_gate(aligned_risk)["passed"]
    misaligned = preflight.common_scores(base, -base, mask, mask, mask)
    misaligned_risk = preflight.active_risk(misaligned, risk_history)
    assert misaligned_risk["overlay"].eq(0).all()
    assert not preflight.risk_gate(misaligned_risk)["passed"]


def test_zero_weight_preserves_costs_and_positions_in_memory():
    base, pit = _inputs(days=10)
    candidate = -base
    candidate.iloc[:, 2] = np.nan
    common = preflight.common_scores(base, candidate, pit, pit, pit)
    scores = common["scores"]
    target = common["targets"]
    pd.testing.assert_frame_equal(scores["base"], scores["zero"], check_exact=True)
    pd.testing.assert_frame_equal(target["base"], target["zero"], check_exact=True)
    profile = resolve_profile("perp_1d", {**preflight.EXECUTION, "anchor_date": "2025-05-02"})
    opens = pd.DataFrame(100 + np.arange(base.size).reshape(base.shape) * .03,
                         index=base.index, columns=base.columns)
    quality = pd.DataFrame(
        {"has_complete_kline": True, "has_placeholder_kline": False,
         "funding_coverage_status": "complete"},
        index=pd.MultiIndex.from_product([base.index, base.columns], names=["date", "instrument"]),
    )
    events = pd.DataFrame({"funding_time": pd.to_datetime(["2025-05-03T08:00Z"]),
                           "instrument": ["C49"], "funding_rate": [.005], "mark_price": [102.]})
    # The target-level API uses an explicit zero target to settle the final holding period.
    for key in ("base", "zero"):
        target[key].loc[base.index[-4]] = 0.0
    accounts = {key: run_target_backtest(
        target[key], opens, events, quality, profile,
        signal_start=base.index[0], signal_end=base.index[-5],
        scenario_names=("all_costs",),
    )["scenarios"]["all_costs"] for key in ("base", "zero")}
    for account in accounts.values():
        assert account["status"] == "complete", account["diagnostics"]["halt_reason"]
        assert account["diagnostics"]["liquidation_reached"]
        assert account["positions"].iloc[-1].eq(0).all()
    for field in ("ledger", "positions", "orders", "funding", "funding_coverage", "valuation_prices"):
        pd.testing.assert_frame_equal(accounts["base"][field], accounts["zero"][field], check_exact=True)
    for field in ("fee", "slippage", "funding_cashflow"):
        assert accounts["base"]["ledger"][field].abs().sum() > 0


def test_missing_candidate_date_is_explicit_and_utc_keys_align():
    base, mask = _inputs()
    shifted = base.tz_localize("UTC").tz_convert("Asia/Shanghai")
    result = preflight.common_scores(base, shifted.iloc[1:], mask, mask, mask)
    assert result["days"]["common"].tolist() == [0, 50, 50, 50, 50, 50]
    assert result["days"]["pass"].tolist() == [False, True, True, True, True, True]
    assert result["excluded"]["candidate_nonfinite"].iloc[0].sum() == 50
    assert result["scores"]["zero"].iloc[0].isna().all()
