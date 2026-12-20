"""Evaluation device tests. All forward inputs in unit tests are synthetic."""
import json

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import eval_audit as audit
from Reinforcement_Learning.dfq_v6_diagnose import rank_ic


def test_holdings_reproduce_account_price_pnl():
    dates = pd.date_range("2025-03-01", periods=4)
    positions = pd.DataFrame({"X": [2., 2., 0., 0.], "Y": [-1., -1., 0., 0.]}, index=dates)
    marks = pd.DataFrame({"X": [10., 12., 13., 13.], "Y": [20., 18., 20., 20.]}, index=dates)
    equity = pd.Series([1., 7., 7., 7.], index=dates)
    got = audit.holdings_contribution(positions, marks, equity).sum(axis=1)
    np.testing.assert_allclose(got, [0., 6., 0., 0.], atol=1e-10, rtol=0)


def test_gross_series_must_match_all_archived_dates():
    point = pd.Series([.001, -.002], index=pd.date_range("2025-01-01", periods=2))
    assert audit.reconcile_daily_gross(point, point + 1e-12) <= 1e-10
    with pytest.raises(ValueError, match="gross"):
        audit.reconcile_daily_gross(point, point + .001)
    with pytest.raises(ValueError, match="dates"):
        audit.reconcile_daily_gross(point, point.iloc[:-1])


def test_forward_entry_exit_gaps_and_global_cap():
    days = pd.date_range("2025-12-22", periods=10)
    opens = pd.DataFrame({"X": np.arange(1., 11.), "Y": np.arange(11., 21.)}, index=days)
    opens.loc[days[2], "Y"] = np.nan
    values = audit.forward_returns(opens, days[[0, 1, 2, 6]], 2)
    assert values.loc[days[0], "X"] == 4 / 2 - 1
    assert values.loc[days[:2], "Y"].isna().all()
    assert values.loc[days[2], "Y"] == 16 / 14 - 1
    with pytest.raises(ValueError, match="maturity"):
        audit.forward_returns(opens, days[[-3]], 2)
    with pytest.raises(ValueError, match="maturity"):
        audit.forward_returns(opens, days[[-3]], 2, maturity="2026-01-01")


def test_downstream_mutation_does_not_enter_history():
    days = pd.date_range("2025-12-20", periods=15)
    prices = pd.DataFrame(np.random.default_rng(17).uniform(1, 10, (15, 20)), index=days)
    cutoff = pd.Timestamp("2025-12-31")
    for hold in (1, 2, 3, 5):
        signals = days[days + pd.Timedelta(days=hold + 1) <= cutoff]
        before = audit.forward_returns(prices.loc[:cutoff], signals, hold)
        extra = prices.copy()
        extra.loc[extra.index > cutoff] *= 100
        pd.testing.assert_frame_equal(before, audit.forward_returns(extra, signals, hold))


@pytest.mark.parametrize("rho", [0., .01, .03, .05, .08])
def test_implant_achieves_close_to_target(rho):
    rng = np.random.default_rng(2)
    returns = pd.DataFrame(rng.normal(size=(600, 100)))
    eligible = returns.notna()
    sample = audit.implant(returns, eligible, rho, run=3)
    pd.testing.assert_frame_equal(sample, audit.implant(returns, eligible, rho, run=3))
    assert not sample.equals(audit.implant(returns, eligible, rho, run=4))
    assert abs(rank_ic(sample, returns).mean() - rho) < .01


def test_calibration_monotone_and_inverse():
    rows = [
        {"achieved_ic": .01, "net_bp_per_day": 1., "ci90": [-2, 5]},
        {"achieved_ic": .05, "net_bp_per_day": 3., "ci90": [-1, 7]},
    ]
    assert audit.monotonicity(rows)["passed"]
    rows[1]["net_bp_per_day"] = .5
    result = audit.monotonicity(rows)
    assert not result["passed"] and result["reversals"][0]["intervals_overlap"]


def test_null_binomial_uncertainty_and_hard_stop():
    rng = np.random.default_rng(90)
    null_lowers = rng.normal(size=20) - 1.6448536269
    result = audit.null_calibration(null_lowers)
    assert result["ci90"][0] <= .05 <= result["ci90"][1]
    assert not result["hard_stop"]
    assert audit.null_calibration([1] * 10 + [-1] * 10)["hard_stop"]


def test_registration_requires_availability_for_every_rule():
    spec = {"rules": {key: {"input_available": True, "basis": "example", "rule": "example"}
                      for key in audit.RULE_NAMES}}
    audit.check_registration(spec)
    spec["rules"]["C3"].pop("input_available")
    with pytest.raises(ValueError, match="input_available"):
        audit.check_registration(spec)


def test_cannot_write_ledger_or_make_candidate_decision(tmp_path, monkeypatch):
    out = tmp_path / "audits" / "new"
    out.mkdir(parents=True)
    monkeypatch.setattr(audit, "OUTPUT", out)
    for name in ("../../runs/improve2/ledger/ledger.json", "../other/audit.json"):
        with pytest.raises(ValueError):
            audit.write_json(name, {})
    for key in ("advanced", "verdict_kind"):
        with pytest.raises(ValueError):
            audit.write_json("variance.json", {"nested": [{key: True}]})
    audit.write_json("variance.json", {"sample": True})
    assert json.loads((out / "variance.json").read_text()) == {"sample": True}


def test_saved_panel_reproduces_frozen_candidate_when_available():
    if not (audit.OUTPUT / "panel.parquet").is_file():
        pytest.skip("one-shot research panel is not distributed with the unit tests")
    panel = audit.load_panel()
    name = audit.flow.CANDIDATE
    result = audit.reconcile(panel, audit.account(panel, panel.scores[name]))
    assert result["gross"]["booking_days"] == 706
    assert result["all_costs"]["max_abs_return_diff"] <= 1e-10
    assert result["all_costs"]["max_abs_net_diff"] <= 1e-10


def test_synthetic_account_preserves_frozen_support_when_outcome_is_missing():
    rng = np.random.default_rng(82)
    returns = pd.DataFrame(rng.normal(size=(10, 20)))
    supported = returns.notna()
    supported.iloc[1, 2] = False
    returns.iloc[1, 3] = np.nan
    draw = audit.implant(returns, supported, .05, run=8)
    pd.testing.assert_frame_equal(draw.notna(), supported)
    assert pd.isna(returns.iloc[1, 3])
    assert np.isfinite(draw.iloc[1, 3])
