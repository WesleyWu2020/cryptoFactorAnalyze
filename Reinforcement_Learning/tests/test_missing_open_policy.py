"""Missing-open execution policy tests (FTMUSDT placeholder repair).

The strict default halts a held position whose boundary open is unavailable
(``unpriceable_held_position``). The opt-in ``force_exit_last_valid`` policy
still quarantines placeholder opens, but closes such a holding at its last
valid observed open, charging fee and slippage once and recording an
``unpriceable_forced_exit`` order for every arm and the benchmark.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.market import (EXECUTION_PRICE_POLICY, FORCE_EXIT_PRICE_POLICY,
                                           evaluate_benchmark, evaluate_stage, execution_price_policy,
                                           resolve_missing_open_policy, target_account)
from Reinforcement_Learning.runner import read_config, verify_config
from factor_common.profiles import resolve_profile


@pytest.fixture
def market():
    days = pd.date_range("2025-01-01", periods=5, name="date")
    coins = list("ABCDE")
    signal = pd.DataFrame(np.nan, index=days, columns=coins)
    signal.iloc[0] = np.arange(5, dtype=float)
    opens = pd.DataFrame(100.0 + np.arange(25).reshape(5, 5), index=days, columns=coins)
    quality = pd.DataFrame(
        {"has_complete_kline": True, "has_placeholder_kline": False,
         "funding_coverage_status": "complete"},
        index=pd.MultiIndex.from_product([days, coins], names=["date", "instrument"]),
    )
    events = pd.DataFrame({"funding_time": [pd.Timestamp("2025-01-03 08:00", tz="UTC")],
                           "instrument": ["A"], "funding_rate": [0.002], "mark_price": [110.]})
    profile = resolve_profile("perp_1d", {"rebalance_days": 3, "n_groups": 5,
                                          "anchor_date": "2025-01-02"})
    return days, signal, opens, quality, events, profile


def _stage(market, *, policy=None, force_exit_in_config=False):
    days, signal, opens, quality, events, profile = market
    # E is held by both long_short (long leg) and the equal-weight benchmark.
    quality.loc[(days[2], "E"), ["has_complete_kline", "has_placeholder_kline"]] = [False, True]
    payload = dict(start=days[0], maturity=days[-1], name="fixture", open=opens,
                   eligible=pd.DataFrame(True, index=days, columns=opens.columns),
                   quality=quality, profile=profile, events=lambda: events,
                   labels=-signal, sample=[0])
    if force_exit_in_config:
        payload["config"] = {"missing_open_policy": "force_exit_last_valid"}
    return SimpleNamespace(**payload), days, opens, quality, events, profile


def test_policy_resolution_defaults_to_halt_and_validates_values():
    assert resolve_missing_open_policy({}) == "halt"
    assert resolve_missing_open_policy({"missing_open_policy": "force_exit_last_valid"}) == "force_exit_last_valid"
    assert execution_price_policy({}) == EXECUTION_PRICE_POLICY == "strict_observed_open"
    assert execution_price_policy(None, override="force_exit_last_valid") == FORCE_EXIT_PRICE_POLICY
    for bad in ("", "force", "strict_observed_open", True, None, 1):
        with pytest.raises(ValueError, match="missing_open_policy"):
            resolve_missing_open_policy({"missing_open_policy": bad})
    for bad in ("", "force", "strict_observed_open", True, 1):
        with pytest.raises(ValueError, match="missing_open_policy"):
            resolve_missing_open_policy({}, override=bad)
    assert resolve_missing_open_policy(
        {"missing_open_policy": "halt"}, override="force_exit_last_valid") == "force_exit_last_valid"


def test_verify_config_accepts_both_policies_and_rejects_unknown():
    config = read_config("Reinforcement_Learning/configs/dfq_external_v2_2024_25_26h2.json")
    verify_config(config)
    force = copy.deepcopy(config)
    force["missing_open_policy"] = "force_exit_last_valid"
    verify_config(force)
    assert execution_price_policy(force) == FORCE_EXIT_PRICE_POLICY
    bad = copy.deepcopy(config)
    bad["missing_open_policy"] = "force"
    with pytest.raises(ValueError, match="missing_open_policy"):
        verify_config(bad)


def test_force_exit_target_account_requires_strict_prices(market):
    days, signal, opens, quality, events, profile = market
    targets = pd.DataFrame(np.nan, index=days, columns=opens.columns)
    targets.iloc[0] = [0.2] * 5
    with pytest.raises(ValueError, match="strict_execution_prices"):
        target_account(targets, opens, events, quality, profile, signal_start=days[0],
                       signal_end=days[0], strict_execution_prices=False,
                       force_exit_on_missing_open=True)


def test_default_policy_still_halts_on_placeholder_holding(market):
    stage, days, opens, quality, events, profile = _stage(market)
    leads = pd.DataFrame(np.tile(np.arange(5.0), (5, 1)), index=days, columns=opens.columns)
    out = _tmp_path()
    bench_dir = out / "bench"
    bench_dir.mkdir()
    benchmark = evaluate_benchmark(stage, bench_dir)
    report = evaluate_stage(leads, stage, out, "dfq", benchmark=benchmark)
    assert benchmark["metrics"]["all_costs"]["status"] == "incomplete"
    assert benchmark["metrics"]["all_costs"]["execution"]["halt_reason"] == "unpriceable_held_position"
    assert report["long_short"]["all_costs"]["status"] == "incomplete"
    assert report["long_short"]["all_costs"]["execution"]["unpriceable_forced_exits"] == []


def test_force_exit_policy_completes_arms_and_benchmark_with_forced_exit_rows(market):
    stage, days, opens, quality, events, profile = _stage(market, force_exit_in_config=True)
    out = _tmp_path()
    bench_dir = out / "bench"
    bench_dir.mkdir()
    leads = pd.DataFrame(np.tile(np.arange(5.0), (5, 1)), index=days, columns=opens.columns)
    benchmark = evaluate_benchmark(stage, bench_dir)
    reports, accounts = evaluate_stage(leads, stage, out, "dfq", benchmark=benchmark,
                                       include_accounts=True)
    assert benchmark["metrics"]["all_costs"]["status"] == "complete"
    exit_price = float(opens.loc[days[1], "E"])
    for book in ("long_short", "long_only"):
        metrics = reports[book]["all_costs"]
        assert metrics["status"] == "complete", (book, metrics["execution"])
        forced = metrics["execution"]["unpriceable_forced_exits"]
        assert [row["instrument"] for row in forced] == ["E"]
        assert forced[0]["date"] == days[2].date().isoformat()
        assert forced[0]["price"] == pytest.approx(exit_price)
        orders = accounts[book]["scenarios"]["all_costs"]["orders"]
        exits = orders.loc[orders["reason"] == "unpriceable_forced_exit"]
        assert len(exits) == 1 and exits["instrument"].iloc[0] == "E"
        notional = abs(float(exits["order_quantity"].iloc[0])) * exit_price
        assert float(exits["fee"].iloc[0]) == pytest.approx(notional * profile.fee_rate, abs=1e-12)
        assert float(exits["slippage"].iloc[0]) == pytest.approx(notional * profile.slippage, abs=1e-12)
        ledger = accounts[book]["scenarios"]["all_costs"]["ledger"]
        previous = ledger["equity"].shift(1)
        previous.iloc[0] = profile.initial_equity
        residual = ledger["equity"] - previous - (ledger["price_pnl"] + ledger["funding_cashflow"]
                                                  - ledger["fee"] - ledger["slippage"])
        assert residual.abs().max() < 1e-9
        assert ledger.index[-1] == days[-1]
    bench_forced = benchmark["metrics"]["all_costs"]["execution"]["unpriceable_forced_exits"]
    assert "E" in [row["instrument"] for row in bench_forced]
    assert reports["long_excess"]["all_costs"] is not None


def test_force_exit_override_applies_without_changing_frozen_config(market):
    stage, days, opens, _, _, _ = _stage(market, policy=None)
    out = _tmp_path()
    bench_dir = out / "bench"
    bench_dir.mkdir()
    leads = pd.DataFrame(np.tile(np.arange(5.0), (5, 1)), index=days, columns=opens.columns)
    benchmark = evaluate_benchmark(stage, bench_dir, missing_open_policy="force_exit_last_valid")
    report = evaluate_stage(leads, stage, out, "dfq", benchmark=benchmark,
                            missing_open_policy="force_exit_last_valid")
    assert benchmark["metrics"]["all_costs"]["execution"]["halt_reason"] is None
    assert report["long_short"]["all_costs"]["status"] == "complete"
    assert report["long_short"]["all_costs"]["execution"]["unpriceable_forced_exits"][0]["instrument"] == "E"


def _tmp_path():
    from pathlib import Path
    import tempfile
    path = Path(tempfile.mkdtemp(prefix="dfq_missing_open_"))
    return path
