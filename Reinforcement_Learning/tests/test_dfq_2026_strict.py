from types import SimpleNamespace

import numpy as np
import pandas as pd

from factor_common.profiles import resolve_profile
from Reinforcement_Learning.dfq_2026.strict_run.evaluation import _benchmark, _proper_attribution
from Reinforcement_Learning.dfq_2026.strict_run.training import fork_pool


def test_shared_initial_fit_is_cloned_without_coupling_the_arms():
    baseline = SimpleNamespace(members=["one"], weights=np.array([0.3]), corr=np.array([[1.0]]),
                               single_ic_cache={"one": (52, 0.1)})
    first, second = fork_pool(baseline), fork_pool(baseline)
    first.members.append("another")
    first.weights[0] = -0.2
    first.corr[0, 0] = 0.9
    first.single_ic_cache["another"] = (10, 0.4)
    assert second.members == baseline.members == ["one"]
    assert second.weights[0] == baseline.weights[0] == 0.3
    assert second.corr[0, 0] == baseline.corr[0, 0] == 1.0
    assert second.single_ic_cache == baseline.single_ic_cache == {"one": (52, 0.1)}


def test_cost_attribution_uses_position_side_even_when_the_long_loses():
    days = pd.date_range("2026-01-01", periods=2)
    holdings = pd.DataFrame({"long": [1.0, 0.0], "short": [-1.0, 0.0]}, index=days)
    prices = pd.DataFrame({"long": [1.0, 0.8], "short": [1.0, 0.6]}, index=days)
    ledger = pd.DataFrame({"price_pnl": [0.0, 0.2], "funding_cashflow": [0.0, 0.0],
                           "fee": [0.0, 0.0], "slippage": [0.0, 0.0]}, index=days)
    account = {"scenarios": {"all_costs": {"status": "complete", "ledger": ledger, "positions": holdings,
                                           "valuation_prices": prices, "funding": None, "orders": None}}}
    result = _proper_attribution(account)
    assert result["reconciled"]
    assert np.isclose(result["totals"]["price_pnl_long"], -0.2)
    assert np.isclose(result["totals"]["price_pnl_short"], 0.4)


def test_benchmark_funding_diagnostic_keeps_the_real_terminal_fee(tmp_path):
    days = pd.date_range("2026-01-01", "2026-01-05")
    instruments = ["A", "B", "C", "D", "E"]
    profile = resolve_profile("perp_1d", {"include_funding": False, "n_groups": 5,
                                        "rebalance_days": 3, "anchor_date": "2024-01-01"})
    quality_index = pd.MultiIndex.from_product([days, instruments], names=["date", "instrument"])
    quality = pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False}, index=quality_index)
    events = pd.DataFrame(columns=["funding_time", "instrument", "funding_rate", "mark_price", "rate_type"])
    stage = SimpleNamespace(open=pd.DataFrame(1.0, index=days, columns=instruments),
                            eligible=pd.DataFrame(True, index=days, columns=instruments),
                            events=lambda: events, start=days[0], maturity=days[-1],
                            quality=quality, profile=profile, name="fixture")
    result = _benchmark(stage, tmp_path)
    ledger = result["ledgers"]["all_costs"]
    assert ledger.index[-1] == days[-1]
    assert result["metrics"]["all_costs"]["execution"]["liquidation_reached"]
    assert ledger.iloc[-1]["fee"] > 0
    assert ledger.iloc[-1]["slippage"] > 0
