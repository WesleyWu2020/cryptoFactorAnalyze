from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_common.backtest import run_target_backtest
from factor_common.profiles import resolve_profile
from portfolio.portfolio_builder.composite import (
    composite_score, composite_targets, weighted_composite_score, zscore,
)
from portfolio.portfolio_builder.fixed_weights import combine_targets
from portfolio.fixed_audit import compare_matrix
from portfolio.walkforward import (
    SearchConfig, account_targets, candidate_weights, daily_weights, fit_window,
    quarterly_windows,
)
from portfolio.walkforward_data import ResearchPanel, build_targets, load_panel


def panel_fixture(end="2025-04-08"):
    dates = pd.date_range("2024-01-01", end, name="date")
    names = ["f1", "f2", "f3"]
    cols = [f"C{i:02}" for i in range(10)]
    rng = np.random.default_rng(31)
    values = {name: pd.DataFrame(rng.normal(size=(len(dates), len(cols))), index=dates, columns=cols)
              for name in names}
    values["f3"].iloc[10, 0] = np.nan
    opens = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .012, (len(dates), len(cols))), axis=0)),
                         index=dates, columns=cols)
    config = SimpleNamespace(min_valid_instruments=5, gross_limit=.5, long_limit=.25,
                             short_limit=.25, single_limit=.15, net_limit=.05)
    profile = resolve_profile("perp_1d", {"n_groups": 5, "include_funding": True})
    index = pd.MultiIndex.from_product([dates, cols], names=["date", "instrument"])
    quality = pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False,
                            "funding_coverage_status": "not_applicable"}, index=index)
    events = pd.DataFrame(columns=["funding_time", "instrument", "funding_rate", "mark_price"])
    return ResearchPanel(config, profile, values, {k: zscore(v) for k, v in values.items()},
                         opens, events, quality, opens * np.nan, {k: {"direction": 1} for k in names})


@pytest.fixture
def in_memory_panel_config(tmp_path, monkeypatch):
    import portfolio.walkforward_data as data

    source = tmp_path / "causal_fixture.py"
    source.write_text(
        "TYPE = 'regular'\n"
        "META = dict(factor_name='causal_fixture', author='test', level='daily', "
        "category='test', description='Historical rolling mean')\n"
        "SETTING = dict(data_needed=['close'], universe='historical_top50', "
        "warmup_bars=2, preprocessing='none', params={}, factor_direction=-1)\n"
        "def calc_factor(data_ctx):\n"
        "    return data_ctx['close'].rolling(3, min_periods=3).mean()\n"
    )
    dates = pd.date_range("2024-03-25", "2024-04-10", name="date")
    columns = [f"C{i:02}" for i in range(10)]
    prices = pd.DataFrame(np.arange(len(dates) * len(columns)).reshape(len(dates), -1) + 100.,
                          index=dates, columns=columns)

    class MemoryProvider:
        def __init__(self, path, *, as_of):
            self.as_of = pd.Timestamp(as_of)

        def get_single_data(self, field, *, start, end):
            return prices.loc[start:min(pd.Timestamp(end), self.as_of)].copy()

        def get_universe(self, *, start, end):
            return self.get_single_data("close", start=start, end=end).notna()

        def get_funding(self, *, start, end, symbols):
            return pd.DataFrame(columns=["funding_time", "instrument", "funding_rate", "mark_price"])

        def get_quality(self, *, start, end, symbols):
            days = prices.loc[start:min(pd.Timestamp(end), self.as_of)].index
            index = pd.MultiIndex.from_product([days, symbols], names=["date", "instrument"])
            return pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False,
                                 "funding_coverage_status": "not_applicable"}, index=index)

    monkeypatch.setattr(data, "DataProvider", MemoryProvider)
    return SimpleNamespace(h5_path=tmp_path / "unused.h5", rebalance_days=3,
                           anchor_date="2024-01-02", n_groups=10, gross_limit=.5,
                           combine_mode="composite", factors=[SimpleNamespace(path=source)])


@pytest.mark.parametrize("rebalance_days", [1, 3])
def test_load_panel_preserves_composite_execution_profile_and_as_of(in_memory_panel_config, rebalance_days):
    config = in_memory_panel_config
    config.rebalance_days = rebalance_days
    kwargs = dict(start="2024-04-01", end="2024-04-10", fee_rate=.0005, slippage=.001)
    full = load_panel(config, as_of="2024-04-10", **kwargs)
    cutoff = load_panel(config, as_of="2024-04-07", **kwargs)

    assert cutoff.profile.rebalance_days == rebalance_days
    assert cutoff.profile.anchor_date == config.anchor_date
    assert cutoff.profile.n_groups == 10
    assert cutoff.profile.signal_delay_days == 1
    assert cutoff.profile.include_funding
    assert cutoff.profile.funding_price_mode == "strict"
    assert cutoff.opens.index[-1] == pd.Timestamp("2024-04-07")
    assert cutoff.diagnostics["static_findings"] == []
    for name in cutoff.names:
        pd.testing.assert_frame_equal(full.values[name].loc[:"2024-04-07"], cutoff.values[name])
        pd.testing.assert_frame_equal(full.standardized[name].loc[:"2024-04-07"], cutoff.standardized[name])
        pd.testing.assert_frame_equal(cutoff.standardized[name], -zscore(cutoff.values[name]))


@pytest.mark.parametrize("rebalance_days", [1, 3])
def test_load_panel_keeps_composite_only_constraint(in_memory_panel_config, rebalance_days):
    config = in_memory_panel_config
    config.rebalance_days = rebalance_days
    config.combine_mode = "members"
    with pytest.raises(ValueError, match="composite"):
        load_panel(config, start="2024-04-01", end="2024-04-10", as_of="2024-04-10",
                   fee_rate=.0005, slippage=.001)


def test_quarter_dates_and_completed_return_cutoff():
    cfg = SearchConfig()
    expand = quarterly_windows(cfg, "expanding")
    roll = quarterly_windows(cfg, "rolling")
    assert len(expand) == len(roll) == 6
    assert expand[0] == roll[0]
    assert expand[0]["signal_date"] == "2024-12-31"
    assert expand[0]["train_ledger_end"] == "2024-12-30"
    assert expand[0]["train_signal_end"] == "2024-12-28"
    assert expand[-1]["train_start"] == "2024-01-01"
    assert roll[-1]["train_start"] == "2025-04-01"
    assert expand[-1]["test_end"] == "2026-06-30"
    assert len(quarterly_windows(cfg, "expanding", as_of="2025-03-30")) == 1
    assert len(quarterly_windows(cfg, "expanding", as_of="2025-03-31")) == 2


def test_candidates_are_bounded_and_reproducible():
    cfg = SearchConfig(candidates=24)
    a = candidate_weights(7, cfg, seed=13)
    np.testing.assert_array_equal(a, candidate_weights(7, cfg, seed=13))
    assert a.shape == (24, 7)
    assert (a >= .01).all() and (a <= .3).all()
    np.testing.assert_allclose(a.sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(a[0], np.full(7, 1 / 7))
    with pytest.raises(ValueError, match="infeasible"):
        candidate_weights(3, cfg, seed=13)


def test_candidate_generation_recovers_when_dirichlet_rejection_stalls():
    previous = np.array([
        .013406598029278, .03020871363332661, .017292663612387897,
        .03472089720185267, .017624264446349416, .0590331859288477,
        .02973959111766762, .05935635907768488, .020037521638410362,
        .07692251164658429, .06448088096838708, .055433860514605394,
        .04807317272988578, .04035358674345022, .11452148328064934,
        .033604775590289876, .03261101500719616, .06456602417041676,
        .11089407227866041, .018076624628046274, .01405217473541861,
        .023894388018681975, .02109563500192252,
    ])
    config = SearchConfig(candidates=32, min_weight=.01, max_weight=.15)

    weights = candidate_weights(23, config, seed=20260101, previous=previous)

    assert weights.shape == (32, 23)
    assert (weights >= .01).all() and (weights <= .15).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_equal_targets_match_walkforward_composite_and_missing_mask():
    panel = panel_fixture("2024-01-20")
    weights = pd.DataFrame(1 / 3, index=panel.opens.index, columns=panel.names)
    target, _, _ = build_targets(panel, weights)
    score = weighted_composite_score(panel.standardized, weights)
    member, _ = composite_targets(score, replace(panel.profile, gross_exposure=1.0), 5)
    expected, _ = combine_targets({"composite": member}, {"composite": 1.0}, panel.config)
    pd.testing.assert_frame_equal(target, expected)


def test_build_targets_renormalizes_over_available_factors():
    panel = panel_fixture("2024-01-20")
    day = panel.opens.index[10]
    panel.standardized["f3"].loc[day] = np.nan
    weights = pd.DataFrame({name: 1 / 3 for name in panel.names},
                           index=panel.opens.index)

    target, diagnostics, _ = build_targets(panel, weights)

    assert diagnostics.loc[day, "valid_signal"]
    assert target.loc[day].abs().sum() > 0


def test_zscore_is_invariant_to_asset_column_order_at_near_zero_spread():
    rng = np.random.default_rng(0)
    columns = [f"C{i:03}" for i in range(50)]
    values = pd.DataFrame([1.0 + rng.normal(0.0, 1e-12, len(columns))], columns=columns)

    expected = zscore(values)
    reordered = zscore(values.loc[:, list(reversed(columns))]).reindex(columns=columns)

    pd.testing.assert_frame_equal(expected, reordered, rtol=0.0, atol=1e-12)


def test_cutoff_matrix_audit_treats_none_and_nan_as_same_missing_value():
    index = pd.date_range("2024-01-01", periods=2, name="date")
    full = pd.DataFrame({"A": pd.Series([None, True], index=index, dtype=object)})
    cutoff = pd.DataFrame({"A": pd.Series([np.nan, True], index=index, dtype=object)})

    result = compare_matrix(full, cutoff, "2024-01-02")

    assert result["max_abs_diff"] == 0.0


def test_new_quarter_weights_go_on_previous_signal():
    panel = panel_fixture()
    schedule = [{"signal_date": "2024-12-31", "test_end": "2025-03-31",
                 "weights": dict(zip(panel.names, [.2, .3, .5]))},
                {"signal_date": "2025-03-31", "test_end": "2025-06-30",
                 "weights": dict(zip(panel.names, [.4, .3, .3]))}]
    weights = daily_weights(panel, schedule)
    assert weights.loc["2025-03-30"].tolist() == [.2, .3, .5]
    assert weights.loc["2025-03-31"].tolist() == [.4, .3, .3]


def test_single_scenario_is_identical_to_default_accounting():
    panel = panel_fixture("2024-01-15")
    weights = pd.DataFrame(1 / 3, index=panel.opens.index, columns=panel.names)
    target, _, _ = build_targets(panel, weights)
    args = dict(signal_start="2024-01-01", signal_end="2024-01-13")
    full = account_targets(panel, target, **args)
    selected = account_targets(panel, target, **args, net_only=True)
    assert selected["status"] == "complete"
    assert list(selected["scenarios"]) == ["all_costs"]
    for key in ("ledger", "orders", "positions", "funding", "funding_coverage"):
        pd.testing.assert_frame_equal(full["scenarios"]["all_costs"][key], selected["scenarios"]["all_costs"][key])
    with pytest.raises(ValueError, match="scenario_names"):
        run_target_backtest(target, panel.opens, panel.events, panel.quality, panel.profile,
                            **args, scenario_names=())


@pytest.mark.parametrize("rebalance_days", [1, 3])
def test_fit_rejects_future_prices_funding_and_values(rebalance_days):
    panel = panel_fixture("2025-01-08")
    panel.profile = replace(panel.profile, rebalance_days=rebalance_days, n_groups=10)
    panel.config.min_valid_instruments = 10
    cfg = SearchConfig(candidates=2, workers=1, max_weight=.6, min_training_days=20)
    window = quarterly_windows(cfg, "expanding")[0]
    full = fit_window(panel, window, cfg)
    cut = fit_window(panel.slice("2024-01-01", "2024-12-30"), window, cfg)
    assert full["weights"] == cut["weights"]
    assert full["selected_candidate"] == cut["selected_candidate"]
    assert full["training_sharpe"] == cut["training_sharpe"]
    future = panel.opens.index >= "2024-12-31"
    panel.opens.loc[future] *= 100
    for name in panel.names:
        panel.standardized[name].loc[future] *= -100
    panel.events = pd.DataFrame([{"funding_time": pd.Timestamp("2024-12-31 08:00", tz="UTC"),
                                 "instrument": "C00", "funding_rate": 999., "mark_price": 999.}])
    changed = fit_window(panel, window, cfg)
    assert changed["weights"] == full["weights"]
    assert changed["training_sharpe"] == full["training_sharpe"]


def test_three_day_accounting_delays_quarter_change_until_anchored_execution():
    panel = panel_fixture("2025-04-07").slice("2024-12-31", "2025-04-07")
    panel.profile = replace(panel.profile, rebalance_days=3, n_groups=10, anchor_date="2024-01-02")
    panel.config.min_valid_instruments = 10
    schedule = [{"signal_date": "2024-12-31", "test_end": "2025-03-31",
                 "weights": dict(zip(panel.names, [.2, .3, .5]))},
                {"signal_date": "2025-03-31", "test_end": "2025-06-30",
                 "weights": dict(zip(panel.names, [.5, .3, .2]))}]
    weights = daily_weights(panel, schedule)
    targets, _, _ = build_targets(panel, weights)
    account = account_targets(panel, targets, signal_start="2024-12-31", signal_end="2025-04-05")
    assert account["status"] == "complete"
    expected_dates = list(pd.date_range("2025-01-02", "2025-04-05", freq="3D"))
    terminal = pd.Timestamp("2025-04-07")
    assert pd.to_datetime(account["diagnostics"]["scheduled_dates"]).tolist() == expected_dates + [terminal]
    assert weights.loc["2025-03-31"].tolist() == [.5, .3, .2]

    for scenario in account["scenarios"].values():
        positions, ledger = scenario["positions"], scenario["ledger"]
        # April 1 is between recurring executions; the account carries its quantities and NAV.
        pd.testing.assert_series_equal(positions.loc["2025-03-30"], positions.loc["2025-04-01"],
                                       check_names=False)
        assert ledger.loc["2025-04-01", "trade_notional"] == 0
        assert ledger.loc["2025-04-01", "equity"] - ledger.loc["2025-03-31", "equity"] == pytest.approx(
            ledger.loc["2025-04-01", "price_pnl"] + ledger.loc["2025-04-01", "funding_cashflow"])
        assert ledger.loc["2025-04-02", "return"] == pytest.approx(
            ledger.loc["2025-04-02", "equity"] / ledger.loc["2025-04-01", "equity"] - 1)
        orders = scenario["orders"]
        april_orders = orders.loc[orders.date == pd.Timestamp("2025-04-02")].set_index("instrument")
        assert not april_orders.empty
        pd.testing.assert_series_equal(april_orders.target_weight.sort_index(),
                                       targets.loc["2025-04-01", april_orders.index].sort_index(),
                                       check_names=False)
        assert scenario["diagnostics"]["liquidation_date"] == "2025-04-07"
        assert scenario["diagnostics"]["liquidation_reached"]
        assert not scenario["diagnostics"]["missing_tail"]
        assert positions.iloc[-1].abs().sum() == 0
        assert (orders.loc[orders.date == terminal, "target_weight"] == 0).all()
    assert account["scenarios"]["all_costs"]["ledger"].loc[terminal, "fee"] > 0


def test_continuous_accounting_crosses_quarter_without_reset():
    panel = panel_fixture("2025-04-05").slice("2024-12-31", "2025-04-05")
    schedule = [{"signal_date": "2024-12-31", "test_end": "2025-03-31",
                 "weights": dict(zip(panel.names, [.2, .3, .5]))},
                {"signal_date": "2025-03-31", "test_end": "2025-06-30",
                 "weights": dict(zip(panel.names, [.5, .3, .2]))}]
    targets, _, _ = build_targets(panel, daily_weights(panel, schedule))
    account = account_targets(panel, targets, signal_start="2024-12-31", signal_end="2025-04-03")
    net = account["scenarios"]["all_costs"]
    assert net["status"] == "complete"
    ledger = net["ledger"]
    assert (ledger.fee.loc["2025-04-01"] + ledger.slippage.loc["2025-04-01"]) > 0
    assert ledger.loc["2025-04-01", "return"] == pytest.approx(
        ledger.loc["2025-04-01", "equity"] / ledger.loc["2025-03-31", "equity"] - 1)
    assert net["positions"].loc["2025-03-31"].abs().sum() > 0
    assert net["positions"].iloc[-1].abs().sum() == 0


def test_incomplete_training_falls_back_to_equal():
    panel = panel_fixture("2024-12-30")
    panel.quality["funding_coverage_status"] = "unknown"
    cfg = SearchConfig(candidates=2, workers=1, max_weight=.6, min_training_days=20)
    fitted = fit_window(panel, quarterly_windows(cfg, "expanding")[0], cfg)
    assert fitted["fallback_equal"]
    assert all(not row["eligible"] for row in fitted["candidates"])
    assert list(fitted["weights"].values()) == [1 / 3] * 3


@pytest.mark.parametrize("rebalance_days", [1, 3])
def test_comparison_artifacts_and_cutoff_replay(tmp_path, monkeypatch, rebalance_days):
    import portfolio.main_walkforward as cli
    from portfolio.walkforward import run_comparison
    panel = panel_fixture("2024-07-06")
    panel.profile = replace(panel.profile, rebalance_days=rebalance_days, n_groups=10)
    panel.config.min_valid_instruments = 10
    cfg = SearchConfig(test_start="2024-04-01", test_end="2024-07-06",
                       candidates=2, workers=1, max_weight=.6, min_training_days=20)
    schedules, results = run_comparison(panel, cfg)
    assert set(results) == {"equal", "expanding", "rolling"}
    assert all(r["accounting"]["status"] == "complete" for r in results.values())
    summary = cli.write_results(tmp_path, cfg, schedules, results)
    assert all(m["all_costs"]["full"] is not None for m in summary.values())
    assert "height:460px" in (tmp_path / "report.html").read_text()
    assert (tmp_path / "quarter_weights.csv").exists()
    assert (tmp_path / "equal/all_costs/orders.parquet").exists()
    assert pd.read_csv(tmp_path / "quarter_metrics.csv").shape[0] == 6

    cutoff = pd.Timestamp("2024-07-02")
    monkeypatch.setattr(cli, "load_panel", lambda *args, **kwargs: panel.slice(cfg.train_start, cutoff))
    audit = cli.audit_comparison(panel, panel.config, cfg, schedules, results, cutoff)
    assert audit["status"] == "passed"
    assert len(audit["training_windows"]) == 4
    assert max(c["max_abs_diff"] for c in audit["checks"].values()) == 0

    cli.save_panel(panel, tmp_path / "inputs")
    loaded = cli.read_panel(panel.config, tmp_path / "inputs")
    pd.testing.assert_frame_equal(loaded.values["f1"], panel.values["f1"])
    assert cli.audit_comparison(loaded, panel.config, cfg, schedules, results, cutoff)["status"] == "passed"
    (tmp_path / "inputs/opens.parquet").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="input cache changed"):
        cli.read_panel(panel.config, tmp_path / "inputs")


def test_parallel_fit_matches_serial_exactly():
    panel = panel_fixture("2024-03-30")
    cfg = SearchConfig(test_start="2024-04-01", candidates=2, workers=1,
                       max_weight=.6, min_training_days=20)
    window = quarterly_windows(cfg, "expanding")[0]
    serial = fit_window(panel, window, cfg)
    parallel = fit_window(panel, window, replace(cfg, workers=2))
    assert parallel["weights"] == serial["weights"]
    assert parallel["training_sharpe"] == serial["training_sharpe"]
    assert parallel["selected_candidate"] == serial["selected_candidate"]


@pytest.mark.parametrize("kwargs", [
    {"test_start": "2025-01-02"}, {"test_end": "2024-12-31"},
    {"candidates": 1}, {"workers": 0}, {"min_weight": -.01}, {"max_weight": np.nan},
])
def test_invalid_search_configuration(kwargs):
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)


def test_cli_freeze_run_resume_and_checkpoint_tamper(tmp_path, monkeypatch):
    import json
    from dataclasses import make_dataclass
    import portfolio.main_walkforward as cli
    import portfolio.walkforward as wf
    panel = panel_fixture("2024-07-06")
    h5 = tmp_path / "source.h5"
    h5.write_bytes(b"frozen fixture input")
    config_path = tmp_path / "strategy.json"
    config_path.write_text("{}")
    Strategy = make_dataclass("FixtureStrategy", [("h5_path", object)] + [(k, object) for k in vars(panel.config)])
    strategy = Strategy(h5, **vars(panel.config))
    monkeypatch.setattr(cli, "load_strategy_config", lambda _: strategy)
    monkeypatch.setattr(cli, "load_panel", lambda config, **kwargs: replace(panel, config=config))
    monkeypatch.setattr(cli, "code_snapshot", lambda *args: {"fixture": "fixed"})
    monkeypatch.setattr(cli, "audit_comparison", lambda *args: {"status": "passed"})
    directory = tmp_path / "run"
    arguments = ["main_walkforward", "--strategy-config", str(config_path), "--run-dir", str(directory),
                 "--test-start", "2024-04-01", "--test-end", "2024-07-06", "--audit-cutoff", "2024-07-02",
                 "--candidates", "2", "--workers", "1", "--max-weight", ".6", "--min-training-days", "20"]
    monkeypatch.setattr("sys.argv", arguments)
    assert cli.main() == 0
    original = json.loads((directory / "metrics.json").read_text())
    monkeypatch.setattr(wf, "fit_window", lambda *args: pytest.fail("verified resume must reuse fits"))
    monkeypatch.setattr("sys.argv", arguments + ["--resume"])
    assert cli.main() == 0
    assert json.loads((directory / "metrics.json").read_text()) == original
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["audit_status"] == "passed"
    (directory / "fit_expanding_2024-04-01.json").write_text("{}")
    with pytest.raises(ValueError, match="training checkpoint changed"):
        cli.main()
