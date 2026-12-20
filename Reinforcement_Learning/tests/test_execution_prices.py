"""Regression tests for price handling in the shared engine and DFQ reports."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_common.backtest import run_backtest
from factor_common.grouping import target_weights
from factor_common.manager import FactorManager
from factor_common.profiles import resolve_profile
from Reinforcement_Learning.dfq_2026.stats import compare_accounts
from Reinforcement_Learning.execution_report import write_execution_report
from Reinforcement_Learning.market import evaluate_benchmark, evaluate_stage, target_account


@pytest.fixture
def market():
    days = pd.date_range("2025-01-01", periods=5, name="date")
    coins = list("ABCDE")
    signal = pd.DataFrame(np.nan, index=days, columns=coins)
    signal.iloc[0] = np.arange(5)
    opens = pd.DataFrame(100.0 + np.arange(25).reshape(5, 5), index=days, columns=coins)
    quality = pd.DataFrame(
        {"has_complete_kline": True, "has_placeholder_kline": False, "funding_coverage_status": "complete"},
        index=pd.MultiIndex.from_product([days, coins], names=["date", "instrument"]),
    )
    events = pd.DataFrame({"funding_time": [pd.Timestamp("2025-01-03 08:00", tz="UTC")],
                           "instrument": ["A"], "funding_rate": [0.002], "mark_price": [110.]})
    profile = resolve_profile("perp_1d", {"rebalance_days": 3, "n_groups": 5, "anchor_date": "2025-01-02"})
    return days, signal, opens, quality, events, profile


def run(market, *, strict=True, target=False):
    days, signal, opens, quality, events, profile = market
    options = {"signal_start": days[0], "signal_end": days[0], "strict_execution_prices": strict}
    if target:
        weights = target_weights(signal, profile)["long_short"]
        book = target_account(weights, opens, events, quality, profile, **options)
    else:
        book = run_backtest(signal, opens, events, quality, profile, **options)
    return book["scenarios"]["all_costs"]


def mark_placeholder(market, index, instrument):
    days, _, _, quality, _, _ = market
    quality.loc[(days[index], instrument), ["has_complete_kline", "has_placeholder_kline"]] = [False, True]


@pytest.mark.parametrize("target", [False, True])
def test_observed_open_preserves_signals_targets_orders_funding_and_returns(market, target):
    _, scores, opens, _, _, profile = market
    old_scores, old_opens = scores.copy(), opens.copy()
    original_targets = target_weights(scores, profile)["long_short"]
    old = run(market, target=target, strict=False)
    new = run(market, target=target)
    assert new["status"] == "complete" and new["diagnostics"]["liquidation_reached"]
    assert len(new["funding"]) == 1
    for key in ("ledger", "orders", "positions", "funding", "funding_coverage"):
        pd.testing.assert_frame_equal(old[key], new[key], check_exact=True)
    pd.testing.assert_frame_equal(scores, old_scores, check_exact=True)
    pd.testing.assert_frame_equal(opens, old_opens, check_exact=True)
    pd.testing.assert_frame_equal(
        target_weights(scores, profile)["long_short"], original_targets, check_exact=True,
    )


@pytest.mark.parametrize("target", [False, True])
def test_placeholder_for_unheld_and_untraded_coin_does_not_halt(market, target):
    mark_placeholder(market, 2, "C")
    old = run(market, target=target, strict=False)
    new = run(market, target=target)
    assert new["status"] == "complete"
    pd.testing.assert_frame_equal(old["ledger"], new["ledger"], check_exact=True)


@pytest.mark.parametrize("placeholder", [False, True])
def test_missing_open_at_entry_records_failed_order_with_no_fake_fill(market, placeholder):
    days, _, opens, _, _, _ = market
    if placeholder:
        mark_placeholder(market, 1, "E")
    else:
        opens.loc[days[1], "E"] = np.nan
    result = run(market)
    orders = result["orders"].query("instrument == 'E'")
    assert len(orders) == 1
    assert orders.iloc[0].reason == "invalid_price"
    assert orders.iloc[0].status == "failed"
    assert orders.iloc[0].date == days[1]
    assert result["positions"]["E"].eq(0).all()
    assert result["status"] == "complete"
    assert result["diagnostics"]["failed_orders"] == 1


@pytest.mark.parametrize(("instrument", "direction"), [("E", 1), ("A", -1)])
@pytest.mark.parametrize("index", [2, 4])
def test_long_or_short_missing_mark_or_terminal_open_halts(market, instrument, direction, index):
    days, _, _, _, _, _ = market
    mark_placeholder(market, index, instrument)
    old = run(market, strict=False)
    for explicit_target in (False, True):
        result = run(market, target=explicit_target)
        diag = result["diagnostics"]
        assert old["status"] == "complete"
        assert result["status"] == "incomplete"
        assert diag["halt_reason"] == "unpriceable_held_position"
        assert diag["halt_date"] == days[index].date().isoformat()
        assert diag["halt_detail"]["instrument"] == instrument
        assert np.sign(diag["halt_detail"]["quantity"]) == direction
        assert result["ledger"].index[-1] == days[index-1]
        assert not diag["liquidation_reached"]
        assert diag["unpriceable_forced_exits"] == []
        assert result["orders"]["date"].lt(days[index]).all()
        pd.testing.assert_frame_equal(old["ledger"].loc[:days[index-1]], result["ledger"], check_exact=True)


def test_compare_one_interrupted_account_retains_only_date_bound_prefix(market):
    mark_placeholder(market, 2, "E")
    complete, stopped = run(market, strict=False), run(market)
    row, paired = compare_accounts(complete, stopped, label="fixture", periods_per_year=365)
    assert paired is None and row["cumulative_return_gap_pp"] is None
    assert row["days"] == 0
    assert row["common_prefix"]["start"] == row["common_prefix"]["through"] == "2025-01-02"
    row, paired = compare_accounts(stopped, stopped, label="same prefix", periods_per_year=365)
    assert paired is None and row["cumulative_return_gap_pp"] is None


def test_strategy_own_return_survives_interrupted_benchmark_and_report(tmp_path, market):
    days, scores, opens, quality, events, profile = market
    mark_placeholder(market, 2, "C")  # Held by equal-weight benchmark, never by the strategy.
    stage = SimpleNamespace(start=days[0], maturity=days[-1], name="fixture", open=opens,
                            eligible=pd.DataFrame(True, index=days, columns=opens.columns), quality=quality,
                            profile=profile, events=lambda: events, labels=-scores, sample=[0])
    benchmark = evaluate_benchmark(stage, tmp_path)
    report = evaluate_stage(scores, stage, tmp_path, "dfq", benchmark=benchmark)
    assert report["long_only"]["all_costs"]["full"]["total_return"] is not None
    assert benchmark["metrics"]["all_costs"]["execution"]["halt_detail"]["instrument"] == "C"
    assert report["long_excess"]["all_costs"] is None
    assert report["long_excess_prefix"]["all_costs"]["through"] == "2025-01-02"
    stages = {"fixture": {"benchmark": benchmark["metrics"], "arms": {"dfq": report}}}
    write_execution_report(tmp_path, {"stages": stages})
    output = (tmp_path / "RESULTS.md").read_text()
    assert "中止 | NA | 2025-01-02" in output
    assert "dfq | 多头 | 完成" in output
    assert "dfq 多头−等权 | NA" in output


def test_factor_manager_accepts_the_explicit_profile_override():
    assert FactorManager._split_params({"strict_execution_prices": True})[2]["strict_execution_prices"] is True
