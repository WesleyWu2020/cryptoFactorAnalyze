"""Stage isolation, frozen ranking and honest failure/cash accounting."""
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm import walk_forward as wf
from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.config import SearchConfig, Stage, require_research_training
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
from Genetic_Algorithm.evolution import Candidate, SearchResult, search


def config(**kwargs):
    return SearchConfig(fitness_mode="all_costs_sharpe", hold_days=3,
                        stability_mode="continuous_leave_best_out",
                        chronological_search=True, n_groups=5, render_reports=False, **kwargs)


def test_stage_contract_rejects_screen_outer_and_partial_training():
    cfg = config()
    require_research_training(Stage("walk_forward_train", "2024-04-01", "2025-03-31"), cfg)
    for name in ("walk_forward_validation", "walk_forward_test", "train"):
        with pytest.raises(ValueError, match="walk_forward_train"):
            require_research_training(Stage(name, "2024-01-01", "2024-12-31"), cfg)
    with pytest.raises(ValueError, match="four complete"):
        require_research_training(Stage("walk_forward_train", "2024-01-01", "2024-09-30"), cfg)
    with pytest.raises(ValueError, match="cannot access selection_data"):
        search(SimpleNamespace(stage=Stage("walk_forward_train", "2024-01-01", "2024-12-31")),
               cfg, selection_data=object())
    with pytest.raises(ValueError, match="cannot use 2026"):
        wf.run_walk_forward("unused", "unused", cfg, allow_2026_test=True)
    with pytest.raises(ValueError, match="requires continuous 3-day"):
        SearchConfig(chronological_search=True)


def install_pipeline(monkeypatch, root, *, mode="normal", outer_shock=0.0):
    sequence = []
    trees = [Node("rank", (Node("close"),)), Node("rank", (Node("volume"),))]
    candidates = tuple(Candidate(t, expression_hash(t), (3.0 - i, 2.0 - i, -2), direction=1)
                       for i, t in enumerate(trees))
    source = {"value": 0}
    monkeypatch.setattr(wf, "_chronological_runtime_hashes", lambda: {"code": "fixed"})
    monkeypatch.setattr(wf, "_chronological_source_snapshot", lambda *args: dict(source))
    from Genetic_Algorithm import incremental
    monkeypatch.setattr(incremental, "reference_library_snapshot", lambda cfg: None)
    def load(path, stage, warmup, fields, **kwargs):
        sequence.append(stage.name)
        assert kwargs["bounded_intraday"] is True
        if stage.name == "walk_forward_validation":
            assert read_verified_manifest(root / "fold_01/shortlist.json")["candidates"]
        if stage.name == "walk_forward_test":
            doc = read_verified_manifest(root / "fold_01/frozen.json")
            assert len(doc["candidates"]) == (0 if mode == "rejected" else 1)
        dates = pd.date_range(stage.start, stage.end)
        panel = pd.DataFrame(np.tile(np.arange(1., 31.), (len(dates), 1)), index=dates)
        return SimpleNamespace(stage=stage, opens=panel, features={"close": panel, "volume": panel},
                               eligible=panel.notna(), quality_eligible=panel.notna(),
                               fingerprint=f"bounded-{stage.name}", audit={"accounting_fingerprint": "fixed"})
    def do_search(data, cfg):
        sequence.append("search")
        assert "walk_forward_validation" not in sequence
        return SearchResult(candidates, (), 2, research_diagnostics={"selection_access": False})
    def returns(data):
        r = pd.Series(np.resize([.002, -.0003, .001], len(data.opens)), index=data.opens.index)
        if data.stage.name == "walk_forward_test":
            r += outer_shock
        return r
    def cost(panel, data, cfg, direction, start, end, **kwargs):
        r = returns(data)
        if kwargs.get("include_positions"):
            return wf.summarize_returns(r), r, panel
        return wf.summarize_returns(r), r
    def dual(panel, data, cfg, direction, start, end, **kwargs):
        r = returns(data)
        return {name: {"metrics": wf.summarize_returns(r), "returns": r,
                       "positions": None, "ledger": r.to_frame("return")}
                for name in ("trading_net", "all_costs")}
    def screen(candidate, *args, **kwargs):
        sequence.append("screen")
        if mode == "failure":
            raise ValueError("uncertified funding")
        if mode == "changed":
            source["value"] = 1
        return {"expression_id": candidate.expression_id,
                "status": "rejected" if mode == "rejected" else "accepted",
                "reasons": ["net edge fails"] if mode == "rejected" else [],
                # Deliberately reverse screening Sharpe; frozen order must win.
                "metrics": {"sharpe": 100 if candidate == candidates[1] else 1}}
    monkeypatch.setattr(wf, "load_stage", load)
    monkeypatch.setattr(wf, "search", do_search)
    monkeypatch.setattr(wf, "deduplicate_training", lambda c, *args: c)
    monkeypatch.setattr(wf, "evaluate_cost_window", cost)
    monkeypatch.setattr(wf, "_screen_chronological_candidate", screen)
    from Genetic_Algorithm import cost_fitness
    monkeypatch.setattr(cost_fitness, "evaluate_dual_window", dual)
    return sequence, candidates


@pytest.mark.parametrize("mode", ["normal", "rejected", "failure", "changed"])
def test_freezes_order_before_read_and_fails_closed(monkeypatch, tmp_path, mode):
    root = tmp_path / mode
    sequence, candidates = install_pipeline(monkeypatch, root, mode=mode)
    cfg = config(frozen_limit=1)
    if mode in {"failure", "changed"}:
        with pytest.raises(ValueError, match="uncertified|source data changed"):
            wf.run_walk_forward("unused", root, cfg, first_test_start="2025-04-01", last_test_end="2025-06-30")
        assert "walk_forward_test" not in sequence
        assert not (root / "fold_01/frozen.json").exists()
        assert read_verified_manifest(root / "failure.json")["status"] == "failed"
        return
    result = wf.run_walk_forward("unused", root, cfg,
                                 first_test_start="2025-04-01", last_test_end="2025-06-30")
    frozen = read_verified_manifest(root / "fold_01/frozen.json")
    summary = read_verified_manifest(result["artifact"])
    if mode == "normal":
        assert frozen["candidates"][0]["expression_id"] == candidates[0].expression_id
        assert summary["folds"][0]["screening_pass_fraction"] == 1.0
    else:
        assert frozen["candidates"] == []
        assert summary["cash_fold_count"] == 1
        assert summary["all_costs_portfolio"]["total_return"] == 0
        assert not summary["passed"]
    assert not summary["unseen_claim_permitted"]
    assert not summary["uses_2026"]
    # Search runs once: later loaders are for fingerprint revalidation only.
    assert sequence.count("search") == 1


def test_extreme_outer_returns_cannot_change_shortlist_or_frozen_ranking(monkeypatch, tmp_path):
    commitments = []
    results = []
    for i, shock in enumerate((0., -.02)):
        root = tmp_path / str(i)
        install_pipeline(monkeypatch, root, outer_shock=shock)
        result = wf.run_walk_forward("unused", root, config(frozen_limit=1),
                                     first_test_start="2025-04-01", last_test_end="2025-06-30")
        commitments.append([read_verified_manifest(root / f"fold_01/{name}.json")["candidates"]
                            for name in ("shortlist", "frozen")])
        results.append(read_verified_manifest(result["artifact"])["all_costs_portfolio"]["total_return"])
    assert commitments[0] == commitments[1]
    assert results[0] > 0 > results[1]


def test_real_bounded_factor_cutoff_and_rolling_stage_search(gp_h5):
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from Genetic_Algorithm.cost_fitness import score_all_costs, training_parameter_stability
    from factor_common.labels import make_labels
    cfg = config(population=4, generations=1, max_history=90,
                 layered_elites=True, training_parameter_stability=True,
                 dsr_diagnostics=True)
    stage = Stage("walk_forward_train", "2024-04-01", "2025-03-31")
    data = load_stage(gp_h5, stage, cfg.max_history, stage_fields(cfg), include_accounting=True, bounded_intraday=True)
    tree = Node("rank", (Node("rolling_mean", (Node("volume"),), window=20),))
    values = evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index]
    cut_stage = Stage("walk_forward_train", stage.start, "2024-11-17")
    cut = load_stage(gp_h5, cut_stage, cfg.max_history, stage_fields(cfg), include_accounting=True, bounded_intraday=True)
    partial = evaluate_tree(tree, cut.features, cut.eligible).loc[cut.opens.index]
    pd.testing.assert_frame_equal(values.reindex_like(partial), partial)
    # Real accounting path accepts a rolling year; direction remains training-only.
    result = score_all_costs(values, make_labels(data.opens, 3), data, cfg, 3)
    assert result[4]["calibration_quarter"] == "2024Q2"
    assert not any("fixed 2024" in reason for reason in result[2])
    baseline = result[4].get("scoring_period")
    if baseline:
        evidence = training_parameter_stability(tree, result[3], data, cfg, baseline)
        assert evidence["backtest_count"] > 0
    mined = search(data, cfg)
    assert mined.evaluations > 0
    assert len(mined.generation_log) == 1


def test_future_price_shock_cannot_change_real_search(gp_h5):
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from data.crypto_quant.store import CryptoQuantStore
    cfg = config(population=4, generations=1, max_history=90,
                 dsr_diagnostics=True)
    stage = Stage("walk_forward_train", "2024-01-01", "2024-12-31")
    first = load_stage(gp_h5, stage, cfg.max_history, stage_fields(cfg), include_accounting=True, bounded_intraday=True)
    before = search(first, cfg)
    store = CryptoQuantStore(gp_h5)
    for name in ("klines_daily", "research_panel_daily"):
        frame = store.read(name)
        mask = pd.to_datetime(frame.date) > stage.end
        frame.loc[mask, ["open", "high", "low", "close", "quote_volume"]] *= 1e6
        store.replace(name, frame)
    second = load_stage(gp_h5, stage, cfg.max_history, stage_fields(cfg), include_accounting=True, bounded_intraday=True)
    after = search(second, cfg)
    assert first.fingerprint == second.fingerprint
    assert first.audit["accounting_fingerprint"] == second.audit["accounting_fingerprint"]
    assert before.candidates == after.candidates
    assert before.evaluations == after.evaluations
    assert before.fitness_diagnostics == after.fitness_diagnostics


@pytest.mark.parametrize("loader_options", [{}, {"bounded_intraday": True}], ids=["legacy-default", "explicit"])
def test_minute_loader_reads_only_requested_days(gp_h5, monkeypatch, loader_options):
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from pathlib import Path
    root = gp_h5.parent / "crypto_quant_5m/klines/S00USDT"
    root.mkdir(parents=True)
    rows = []
    for day in pd.date_range("2024-01-01", "2024-01-03"):
        grid = pd.date_range(day, periods=288, freq="5min").as_unit("ns")
        c = 100 * np.exp(np.cumsum(.0001 + .0002 * np.sin(np.arange(288))))
        op = np.r_[100., c[:-1]]
        rows.append(pd.DataFrame(dict(date=grid, close_time=grid + pd.Timedelta(minutes=5, milliseconds=-1),
            open=op, close=c, high=np.maximum(op, c) * 1.01, low=np.minimum(op, c) * .99,
            volume=1., quote_volume=c, trade_count=10, taker_buy_quote_volume=c * .5)))
    pd.concat(rows).to_parquet(root / "2024-01.parquet", index=False)
    future_file = root / "2024-02.parquet"
    rows[-1].assign(date=lambda frame: frame.date + pd.Timedelta(days=29),
                    close_time=lambda frame: frame.close_time + pd.Timedelta(days=29)).to_parquet(future_file, index=False)
    read_parquet = pd.read_parquet
    minute_reads = []

    def record_minute_rows(path, *args, **kwargs):
        frame = read_parquet(path, *args, **kwargs)
        if isinstance(path, (str, Path)) and Path(path).parent == root:
            minute_reads.append((Path(path), frame["date"].max()))
        return frame

    monkeypatch.setattr(pd, "read_parquet", record_minute_rows)
    field = "realized_vol_5m_daily"
    full = load_stage(gp_h5, Stage("walk_forward_validation", "2024-01-01", "2024-01-03"), 1,
                      ["open", field], **loader_options)
    full_reads = minute_reads.copy()
    minute_reads.clear()
    cut = load_stage(gp_h5, Stage("walk_forward_validation", "2024-01-01", "2024-01-02"), 1,
                     ["open", field], **loader_options)
    node = Node("rolling_mean", (Node(field),), window=2)
    full_values = evaluate_tree(node, full.features, full.eligible)
    cut_values = evaluate_tree(node, cut.features, cut.eligible)
    pd.testing.assert_frame_equal(full_values.loc[:cut.stage.end], cut_values, check_exact=True)
    assert cut_values.loc[cut.stage.end, "S00USDT"] > 0
    assert full_reads and all(path != future_file and stamp < full.stage.end + pd.Timedelta(days=1)
                              for path, stamp in full_reads)
    assert minute_reads and all(path != future_file and stamp < cut.stage.end + pd.Timedelta(days=1)
                                for path, stamp in minute_reads)
    assert cut.features[field].loc[cut.stage.start:, "S00USDT"].notna().all()
    assert cut.audit["intraday_daily"]["bounded_read"] is True


def test_single_quarter_parameter_check_uses_same_direction_and_dates(monkeypatch):
    from Genetic_Algorithm import incremental, cost_fitness
    stage = Stage("walk_forward_validation", "2025-01-01", "2025-03-31")
    panel = pd.DataFrame(1., index=pd.date_range(stage.start, stage.end), columns=["A"])
    data = SimpleNamespace(stage=stage, features={}, eligible=panel.notna(), opens=panel)
    seen = []
    monkeypatch.setattr(incremental, "evaluate_tree", lambda *a, **kw: panel)
    def cost(values, data, cfg, direction, start, end):
        seen.append((direction, start, end))
        return {"total_return": .1, "sharpe": 2.}, pd.Series(.001, index=panel.index)
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", cost)
    tree = Node("rolling_mean", (Node("close"),), window=20)
    evidence = incremental.parameter_stability(tree, -1, data, config())
    assert evidence["passed"]
    assert seen and set(seen) == {(-1, stage.start, stage.end)}


@pytest.mark.parametrize("mode", ["negative_trading", "missing_state", "uncertified"])
def test_quarter_screen_requires_trading_edge_and_complete_evidence(monkeypatch, mode):
    from Genetic_Algorithm import cost_fitness
    stage = Stage("walk_forward_validation", "2025-01-01", "2025-03-31")
    panel = pd.DataFrame(np.tile(np.arange(1., 31.), (90, 1)), index=pd.date_range(stage.start, stage.end))
    data = SimpleNamespace(stage=stage, opens=panel, features={"close": panel},
                           eligible=panel.notna(), quality_eligible=panel.notna())
    tree = Node("rank", (Node("close"),))
    candidate = Candidate(tree, expression_hash(tree), (2., 1., -2), direction=1)
    cfg = config(cross_regime_elites=mode == "missing_state", layered_elites=True,
                 training_parameter_stability=True)
    r = pd.Series(np.resize([.002, -.0003, .001], 90), index=panel.index)
    def dual(*args, **kwargs):
        if mode == "uncertified":
            raise ValueError("uncertified funding")
        trading = -r if mode == "negative_trading" else r
        return {"trading_net": {"returns": trading, "metrics": wf.summarize_returns(trading)},
                "all_costs": {"returns": r, "metrics": wf.summarize_returns(r)}}
    monkeypatch.setattr(cost_fitness, "evaluate_dual_window", dual)
    monkeypatch.setattr(cost_fitness, "regime_context", lambda *a, **kw: {})
    def missing(*a, **kw):
        assert kw["min_days"] == cfg.screening_min_state_days
        raise ValueError("insufficient liquidity/high state days")
    monkeypatch.setattr(cost_fitness, "cross_regime_evidence", missing)
    if mode == "uncertified":
        with pytest.raises(ValueError, match="uncertified"):
            wf._screen_chronological_candidate(candidate, data, cfg, None)
    else:
        result = wf._screen_chronological_candidate(candidate, data, cfg, {"thresholds": {}})
        assert result["status"] == ("insufficient_state_evidence" if mode == "missing_state" else "rejected")
        if mode == "missing_state":
            assert result["regimes"]["evidence_insufficient"]
        else:
            assert "screening trading-net edge fails" in result["reasons"]


@pytest.mark.parametrize("promotion", [False, True])
def test_real_search_screen_and_nonempty_outer_ledger(gp_h5, tmp_path, promotion):
    """Controlled offline trend panel exercises actual accepted-candidate paths."""
    from data.crypto_quant.store import CryptoQuantStore
    store = CryptoQuantStore(gp_h5)
    for name in ("klines_daily", "research_panel_daily"):
        frame = store.read(name)
        number = frame["symbol" if name == "klines_daily" else "binance_symbol"].str.slice(1, 3).astype(int)
        days = (pd.to_datetime(frame.date) - pd.Timestamp("2023-06-30")).dt.days
        target = 100 * np.exp(days * (.001 + number * .0002))
        scale = target / frame.close
        frame.loc[:, ["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"]] = (
            frame[["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"]].mul(scale, axis=0))
        store.replace(name, frame)
    cfg = config(population=2, generations=1, max_history=40,
                 chronological_promotion=promotion,
                 min_all_costs_sharpe=.5, robust_net_objective=True, validation_stability=True,
                 validation_parameter_stability=True, frozen_limit=1,
                 initial_trees=(Node("rank", (Node("volume"),)),))
    root = tmp_path / "real_pipeline"
    result = wf.run_walk_forward(gp_h5, root, cfg, first_test_start="2025-04-01", last_test_end="2025-06-30")
    summary = read_verified_manifest(result["artifact"])
    assert summary["folds"][0]["selected_count"] == 1
    candidate = summary["folds"][0]["candidates"][0]
    assert candidate["direction"] == 1
    assert candidate["metrics"]["trading_net"]["total_return"] > 0
    assert candidate["metrics"]["all_costs"]["total_return"] > 0
    ledgers = list((root / "fold_01").glob("*_ledger.csv"))
    assert len(ledgers) == 2
    for path in ledgers:
        ledger = pd.read_csv(path, index_col=0)
        assert pd.to_datetime(ledger.index).max() <= pd.Timestamp("2025-06-30")


def test_promotion_freezes_before_read_keeps_order_and_never_restarts(monkeypatch, tmp_path):
    root = tmp_path / "promotion"
    sequence, candidates = install_pipeline(monkeypatch, root)
    stages = []
    original_load = wf.load_stage
    def load(path, stage, *args, **kwargs):
        stages.append(stage)
        if stage.name == "walk_forward_promotion":
            short = read_verified_manifest(root / "fold_01/shortlist.json")
            assert short["train"]["end"].startswith("2024-09-30")
            assert [r["expression_id"] for r in short["candidates"]] == [c.expression_id for c in candidates]
        if stage.name == "walk_forward_validation":
            p = read_verified_manifest(root / "fold_01/promotion.json")
            assert p["promoted_candidates"][0]["expression_id"] == candidates[1].expression_id
        return original_load(path, stage, *args, **kwargs)
    def screen(candidate, data, cfg, *args, **kwargs):
        sequence.append("screen")
        rejected = data.stage.name == "walk_forward_promotion" and candidate == candidates[0]
        return {"expression_id": candidate.expression_id, "status": "rejected" if rejected else "accepted",
                "reasons": ["promotion trading loss"] if rejected else [], "metrics": {"sharpe": 999}}
    monkeypatch.setattr(wf, "load_stage", load)
    monkeypatch.setattr(wf, "_screen_chronological_candidate", screen)
    result = wf.run_walk_forward("unused", root, config(chronological_promotion=True, frozen_limit=1),
                                 first_test_start="2025-04-01", last_test_end="2025-06-30")
    frozen = read_verified_manifest(root / "fold_01/frozen.json")
    assert frozen["candidates"] == json.loads(json.dumps([wf._candidate_commitment(candidates[1])]))
    assert frozen["promotion_sha256"] == read_verified_manifest(root / "fold_01/promotion.json")["sha256"]
    assert sequence.count("search") == 1
    assert stages[0] == Stage("walk_forward_train", "2023-10-01", "2024-09-30")
    names = [s.name for s in stages]
    assert names.index("walk_forward_promotion") < names.index("walk_forward_validation") < names.index("walk_forward_test")
    assert read_verified_manifest(result["artifact"])["folds"][0]["promotion_count"] == 1


def test_promotion_failure_leaves_cash_without_search_feedback(monkeypatch, tmp_path):
    root = tmp_path / "promotion_cash"
    sequence, _ = install_pipeline(monkeypatch, root, mode="rejected")
    result = wf.run_walk_forward("unused", root, config(chronological_promotion=True),
                                 first_test_start="2025-04-01", last_test_end="2025-06-30")
    summary = read_verified_manifest(result["artifact"])
    assert sequence.count("search") == 1
    assert summary["cash_fold_count"] == 1
    assert summary["folds"][0]["promotion_count"] == 0
    assert read_verified_manifest(root / "fold_01/validation.json")["candidates"] == []


def test_observed_regimes_do_not_invent_missing_state_performance():
    from Genetic_Algorithm.cost_fitness import cross_regime_evidence
    dates = pd.date_range("2025-07-01", periods=92)
    returns = pd.Series(np.resize([.002, -.0003], len(dates)), index=dates)
    states = {"volatility": pd.Series(np.r_[np.zeros(80), np.ones(12)], index=dates),
              "beta": pd.Series(1., index=dates),
              "liquidity": pd.Series(np.resize([0., 1.], len(dates)), index=dates)}
    ctx = {"states": states, "styles": {}, "thresholds": dict.fromkeys(states, .5)}
    dual = {"all_costs": {"returns": returns, "positions": None}}
    evidence = cross_regime_evidence(dual, SimpleNamespace(), config(), ctx, start=dates[0],
                                    min_days=15, allow_unobserved=True)
    assert evidence["passed"]
    assert not evidence["full_state_coverage"]
    assert evidence["qualification_scope"] == "observed_states_only"
    assert evidence["unverified_states"]["beta_low"]["days"] == 0
    assert evidence["unverified_states"]["volatility_high"]["days"] == 12
    assert "beta_low" not in evidence["groups"]
    with pytest.raises(ValueError, match="insufficient"):
        cross_regime_evidence(dual, SimpleNamespace(), config(), ctx, start=dates[0], min_days=15)
    states["beta"][:] = np.nan
    blocked = cross_regime_evidence(dual, SimpleNamespace(), config(), ctx, start=dates[0],
                                   min_days=15, allow_unobserved=True)
    assert not blocked["passed"] and blocked["evidence_insufficient"]


def test_data_insufficiency_does_not_get_reported_as_alpha_loss(monkeypatch):
    from Genetic_Algorithm import cost_fitness
    stage = Stage("walk_forward_promotion", "2024-10-01", "2024-12-31")
    dates = pd.date_range(stage.start, stage.end)
    panel = pd.DataFrame(1., index=dates, columns=range(30))
    values = panel.copy()
    values.iloc[20:] = np.nan
    monkeypatch.setattr(wf, "evaluate_tree", lambda *args, **kwargs: values)
    def forbidden(*args, **kwargs):
        pytest.fail("insufficient data cannot be interpreted as negative alpha")
    monkeypatch.setattr(cost_fitness, "evaluate_dual_window", forbidden)
    tree = Node("close")
    data = SimpleNamespace(stage=stage, opens=panel, features={}, eligible=panel.notna(), quality_eligible=panel.notna())
    record = wf._screen_chronological_candidate(Candidate(tree, expression_hash(tree), (1, 1, -1), direction=1),
                                                data, config(), None)
    assert record["status"] == "insufficient_data"
    assert record["rejection_category"] == "data_insufficient"
    assert record["performance_assessed"] is False


def test_extra_search_quarter_requires_actual_minute_support():
    from factor_common.data_provider import INTRADAY_PATH_VERSION_V3
    stage = Stage("walk_forward_train", "2023-10-01", "2024-09-30")
    dates = pd.date_range(stage.start, stage.end)
    frame = pd.DataFrame(1., index=dates, columns=range(30))
    values = frame.copy()
    values.loc[:"2023-12-31"] = np.nan
    data = SimpleNamespace(opens=frame, quality_eligible=frame.notna(),
                           features={"realized_vol_5m_daily_v3": values})
    cfg = config(chronological_promotion=True, intraday_daily_features=True,
                 intraday_aggregation_version=INTRADAY_PATH_VERSION_V3)
    with pytest.raises(ValueError, match="insufficient historical minute data.*2023Q4"):
        wf._require_search_history(data, cfg)
