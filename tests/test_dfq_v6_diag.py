"""Unit checks for the zero-query, development-only DFQ v6 diagnostics."""
import json

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import dfq_v6_diagnose as diag


def test_account_cash_reconciles_to_net():
    ledger = pd.DataFrame({
        "equity": [1.05, 1.02], "return": [.05, 1.02 / 1.05 - 1],
        "price_pnl": [.06, -.02], "fee": [.004, .003],
        "slippage": [.008, .006], "funding_cashflow": [.002, -.001],
        "trade_notional": [8., 6.],
    })
    result = diag.account_components(ledger)
    np.testing.assert_allclose(result.gross + result.cost_signed, result.net, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.cost_signed, result.funding - result.fee - result.slippage)


def test_calendar_declines_gaps_and_immature_signals():
    days = pd.date_range("2025-01-01", periods=9)
    prices = pd.DataFrame({"x": np.arange(10., 19.)}, index=days).drop(days[2])
    values = diag.forward_open(prices, days[[0, 1, 3, 4, 5]], 2, days[-1])
    assert values.loc[days[[0, 1]], "x"].isna().all()
    assert values.loc[days[3], "x"] == pytest.approx(16 / 14 - 1)
    assert values.last_valid_index() == days[-1] - pd.Timedelta(days=3)
    with pytest.raises(ValueError, match="maturity"):
        diag.forward_open(prices, days[[6]], 2, days[-1])


def test_label_and_ic_cutoff_invariance():
    dates = pd.date_range("2025-12-20", periods=12)
    rng = np.random.default_rng(32)
    prices = pd.DataFrame(rng.uniform(1, 5, (12, 15)), index=dates)
    score = pd.DataFrame(rng.normal(size=prices.shape), index=dates)
    cutoff = dates[-3]
    signals = dates[:-5]
    before = diag.forward_open(prices.loc[:cutoff], signals, 2, cutoff)
    prices.loc[dates[-2]:] *= 100
    after = diag.forward_open(prices, signals, 2, cutoff)
    pd.testing.assert_series_equal(diag.rank_ic(score.loc[signals], before),
                                   diag.rank_ic(score.loc[signals], after))


def test_rank_ols_is_orthogonal_in_rank_space():
    rng = np.random.default_rng(621)
    day = pd.DataFrame(rng.normal(size=(9, 50)))
    candidate = day * .8 + rng.normal(size=day.shape)
    residual, fraction = diag.orthogonalize(candidate, day)
    assert residual.corrwith(day.rank(axis=1), axis=1).abs().max() < 1e-10
    assert fraction.between(0, 1).all()


def test_shuffle_preserves_exact_distribution_and_missing_mask():
    dates = pd.date_range("2025-01-05", periods=2)
    base = pd.DataFrame(np.tile(np.r_[np.arange(16.), np.nan], (2, 1)), index=dates)
    draw = diag.shuffle_scores(base)
    pd.testing.assert_frame_equal(draw, diag.shuffle_scores(base))
    pd.testing.assert_frame_equal(draw, diag.shuffle_scores(base[base.columns[::-1]])[base.columns])
    np.testing.assert_equal(np.sort(draw, axis=1), np.sort(base, axis=1))
    assert draw.isna().equals(base.isna())
    assert not draw.iloc[0].equals(draw.iloc[1])
    assert not draw.equals(diag.shuffle_scores(base, seed=13))


def test_writer_cannot_reach_ledger_or_emit_decision_fields(tmp_path, monkeypatch):
    output = tmp_path / "diagnostic"
    output.mkdir()
    monkeypatch.setattr(diag, "OUTPUT", output)
    for destination in ("../improve2/ledger/ledger.json", "../improve3/replay.json",
                        "registration.json"):
        with pytest.raises(ValueError):
            diag.write_result(destination, {"scope": diag.SCOPE})
    for field in ("advanced", "verdict_kind"):
        with pytest.raises(ValueError):
            diag.write_result("breadth.json", {"nested": [{field: True}]})
    other = tmp_path / "improve2"
    other.mkdir()
    (output / "breadth.json").symlink_to(other / "ledger.json")
    with pytest.raises(ValueError):
        diag.write_result("breadth.json", {"scope": diag.SCOPE})
    (output / "breadth.json").unlink()
    diag.write_result("breadth.json", {"scope": diag.SCOPE})
    assert json.loads((output / "breadth.json").read_text()) == {"scope": diag.SCOPE}
    assert not list(other.iterdir())


def test_effective_observations_are_reported_on_ar1():
    rng = np.random.default_rng(202)
    shocks = rng.normal(size=3000)
    for i in range(1, len(shocks)):
        shocks[i] += .6 * shocks[i - 1]
    days = pd.date_range("2015-01-01", periods=len(shocks))
    stats = diag.dependence(pd.Series(shocks, days), 3)
    assert stats["valid_days_over_h"] == 1000
    assert 500 < stats["autocorrelation_effective_n"] < 1500
    assert 0 < stats["acf"]["3"] < stats["acf"]["2"] < stats["acf"]["1"] < 1


def test_cutoff_support_allows_only_inactive_late_columns():
    dates = pd.date_range("2025-06-01", periods=3)
    full = pd.DataFrame({"old": [True, True, False], "later": [False, False, True]}, index=dates)
    cut = full.loc[dates[:2], ["old"]]
    assert diag.support_disagreement(full, cut, cut.index) == 0
    full.loc[dates[1], "later"] = True
    assert diag.support_disagreement(full, cut, cut.index) == 1


def test_resampling_keeps_registered_seams_and_does_not_drop_empty_segments():
    dates = pd.date_range("2025-01-01", periods=20)
    values = pd.Series(np.arange(20.), index=dates)
    spec = {"inference": {"segments": [("2025-01-01", "2025-01-08"),
                                      ("2025-01-13", "2025-01-20")],
                          "block_days": 5, "draws": 250, "seed": 20261210,
                          "alpha_per_tail": .05}}
    plan = diag.Resampling(values.to_frame("arm"), spec)
    stats = plan.summary(values)
    assert stats["valid_days"] == 20
    assert stats["fold_coverage_days"] == 16
    assert stats["draws_used"] == 250
    assert stats["ci90"][0] < stats["fold_coverage_mean"] < stats["ci90"][1]
    assert plan.summary(values.loc[:"2025-01-11"])["ci90"] == [None, None]
