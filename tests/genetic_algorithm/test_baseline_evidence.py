from dataclasses import replace, asdict

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.baselines import fixed_baselines, paired_improvement, incremental_objective
from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
from Genetic_Algorithm.evidence import simultaneous_mean_gate, calibrate_evidence_gate
from Genetic_Algorithm.evolution import search, Candidate, SearchResult


def config(**overrides):
    values = dict(chronological_search=True, chronological_promotion=True, hold_days=3,
        fitness_mode="all_costs_sharpe", stability_mode="continuous_leave_best_out",
        constrained_templates=True, baseline_guided_search=True, quality_diversity_elites=True,
        layered_elites=True, training_parameter_stability=True, robust_net_objective=True,
        parameter_plateau_fitness=True, cross_regime_elites=True, training_reference_objective="similarity_only",
        intraday_daily_features=True, intraday_tolerant_operators=True,
        intraday_aggregation_version="closed_utc_activity_v3", adaptive_variation=False,
        windows=(10, 20, 40), max_history=240, max_depth=3, max_nodes=7,
        population=2, generations=1, training_parameter_stability_top_k=1,
        evidence_bootstrap_repeats=199, render_reports=False, min_pairs=2)
    values.update(overrides)
    return SearchConfig(**values)


def panel():
    dates = pd.date_range("2023-05-06", "2024-12-31")
    rng = np.random.default_rng(82)
    frame = pd.DataFrame(np.exp(rng.normal(size=(len(dates), 6)) * .03), index=dates, columns=list("ABCDEF"))
    return StageData(Stage("walk_forward_train", "2024-01-01", "2024-12-31"),
                     {"close": frame, "quote_volume": frame * 1000}, frame.notna(),
                     frame.loc["2024":].notna(), frame.loc["2024":], "train", {},
                     pd.DataFrame(), pd.DataFrame())


@pytest.mark.parametrize("arm,count", [("daily", 20), ("intraday", 48), ("mixed", 68)])
def test_baseline_bank_is_predeclared_and_not_reduced_by_small_population(arm, count):
    cfg = config(search_space=arm)
    assert len(fixed_baselines(cfg)) == count
    assert len({expression_hash(t) for t in fixed_baselines(cfg)}) == count


def test_economic_family_checks_terminal_mechanisms_instead_of_raw_dependencies():
    from Genetic_Algorithm.evolution import _semantic_valid
    tree = Node("add", (Node("rank", (Node("taker_base_ratio"),)),
                        Node("rank", (Node("flow_price_corr_5m_daily_v3"),))))
    # The denominator volume is a data dependency, not a second mechanism.
    _semantic_valid(tree, config())
    unrelated = Node("add", (Node("rank", (Node("taker_base_ratio"),)),
                             Node("rank", (Node("realized_vol_5m_daily_v3"),))))
    with pytest.raises(ValueError, match="templates"):
        _semantic_valid(unrelated, config())


def test_fixed_and_generated_formula_values_are_cutoff_invariant():
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.evolution import _random_tree
    data = panel(); cfg = config(semantic_generation=True)
    frame = data.features["close"]
    features = {name: frame * (j + 1) for j, name in enumerate(stage_fields(cfg))}
    cutoff = pd.Timestamp("2024-09-30")
    rng = np.random.default_rng(31)
    trees = (*fixed_baselines(cfg), *(_random_tree(rng, cfg) for _ in range(30)))
    for tree in trees:
        full = evaluate_tree(tree, features, data.eligible).loc[:cutoff]
        partial = evaluate_tree(tree, {name: values.loc[:cutoff] for name, values in features.items()},
                                data.eligible.loc[:cutoff]).reindex_like(full)
        assert full.isna().equals(partial.isna())
        np.testing.assert_allclose(full, partial, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_increment_uses_paired_account_uncertainty_and_rejects_alignment_changes():
    dates = pd.date_range("2024-04-01", periods=200)
    common = pd.Series(np.random.default_rng(5).normal(0, .02, len(dates)), index=dates)
    child = common + .0005
    evidence = paired_improvement(child, common, config())
    assert evidence["passed"] and evidence["lower_bound"] == pytest.approx(.0005)
    assert evidence["standard_error"] < 1e-12
    assert not paired_improvement(common, common, config())["passed"]
    with pytest.raises(ValueError, match="matching"):
        paired_improvement(child, common.iloc[1:], config())


def test_anchor_is_strongest_matching_training_baseline_and_neighbors_cannot_bypass_it():
    data = panel(); dates = pd.date_range("2024-04-01", "2024-12-31")
    r = pd.Series(np.resize([.002, -.001], len(dates)), index=dates)
    weak = Node("taker_base_ratio")
    strong = Node("rolling_mean_available", (weak,), window=20)
    child = Node("rolling_median_available", (weak,), window=10)
    data.baseline_evidence.update(ready=True, fixed_ids={expression_hash(weak), expression_hash(strong)}, accounts=[
        {"tree": weak, "expression_id": expression_hash(weak), "score": (1.,), "direction": 1, "returns": r - .01},
        {"tree": strong, "expression_id": expression_hash(strong), "score": (2.,), "direction": 1, "returns": r}])
    score, reasons, evidence = incremental_objective(child, r + .0005, data, config(), (3., 1., -2))
    assert not reasons and evidence["anchor"]["expression_id"] == expression_hash(strong)
    assert score[0] == 3  # parent and child are ranked by the same own-quality estimand
    # A perturbation equal to a fixed-bank formula must still use the child's
    # original anchor, and cannot escape the delta test by its expression ID.
    score, reasons, evidence = incremental_objective(strong, r, data, config(), (3., 1., -2),
                                                    anchor_id=expression_hash(strong))
    assert reasons and score[0] <= 0
    data.baseline_evidence["accounts"] = []
    assert incremental_objective(child, r, data, config(), (3., 1., -2))[1]


def test_search_checks_all_baselines_before_breeding_and_keeps_simple_survivors(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf
    cfg = config(search_space="daily")
    data = panel(); checked = []; regime_checked = []
    dates = data.opens.loc["2024-04-01":].index
    returns = pd.Series(np.resize([.003, -.001, .002], len(dates)), index=dates)
    values = data.opens.copy()
    def evaluate(tree, subject, labels, cfg):
        identifier = expression_hash(tree)
        subject.fitness_diagnostics[identifier] = {"scoring_period": {"total_return": .1, "sharpe": 2.},
                                                  "baseline_incremental": {"kind": "fixed_baseline"}}
        subject.selection_evidence[identifier] = (returns, values)
        return {"score": (2., 1., -1), "eligible": True, "values": values, "direction": 1}
    cfg = replace(cfg, evaluate_candidate=evaluate)
    def params(tree, *args):
        checked.append(expression_hash(tree))
        failed = tree.op == "rolling_mean_available" and tree.window == 40
        return {"applicable": True, "neighbor_objective_q25": -1. if failed else 1.8,
                "all_neighbors_valid": True, "penalty_units": 0., "backtest_count": 2,
                "positive_fraction": 0. if failed else 1.}
    monkeypatch.setattr(cf, "training_parameter_stability", params)
    monkeypatch.setattr(cf, "regime_context", lambda data: {"thresholds": {"fixed": 1.}})
    def dual(value, *args, **kwargs):
        regime_checked.append(1)
        return {"all_costs": {"returns": returns, "positions": values}}
    monkeypatch.setattr(cf, "evaluate_dual_window", dual)
    monkeypatch.setattr(cf, "cross_regime_evidence", lambda *a, **k: {"passed": True})
    result = search(data, cfg)
    assert len(checked) == 20 and len(set(checked)) == 20
    assert result.generation_log[0]["cumulative_parameter_stability_backtests"] == 2 * len(checked)
    assert len(regime_checked) == 15
    report = result.research_diagnostics["baseline_search"]
    assert report["predeclared_count"] == 20 and report["fully_checked_pass_count"] == 15
    assert all(row["parameter_checked"] for row in report["records"])
    assert len(result.candidates) == 15  # breeding population is only two
    assert {a["expression_id"] for a in data.baseline_evidence["accounts"]} == {c.expression_id for c in result.candidates}


def test_joint_gate_requires_true_delta_and_preserves_duplicate_account_dependence():
    dates = pd.date_range("2025-01-01", periods=90)
    noise = pd.Series(np.random.default_rng(1).normal(0, .001, len(dates)), index=dates)
    accounts = {"net": noise + .003, "delta": pd.Series(0., index=dates)}
    gate = simultaneous_mean_gate(accounts, repeats=199, seed=18)
    assert gate["records"]["net"]["passed"]
    assert not gate["records"]["delta"]["passed"]
    duplicate = simultaneous_mean_gate({**accounts, "net_copy": accounts["net"]}, repeats=199, seed=18)
    assert gate["records"]["net"] == duplicate["records"]["net"]
    assert not gate["exact_p_value"]


@pytest.mark.parametrize("problem", ["nan", "date", "gap", "resolution", "deterministic"])
def test_independent_evidence_fails_closed(problem):
    dates = pd.date_range("2025-01-01", periods=90)
    r = pd.Series(np.random.default_rng(4).normal(size=90), index=dates)
    accounts = {"a": r, "b": r.copy()}; kwargs = {"repeats": 199}
    if problem == "nan": accounts["b"].iloc[2] = np.nan
    if problem == "date": accounts["b"] = accounts["b"].iloc[:-1]
    if problem == "gap": accounts = {"a": r.drop(dates[4])}
    if problem == "resolution": kwargs["repeats"] = 18
    if problem == "deterministic": accounts["b"][:] = .001
    with pytest.raises(ValueError): simultaneous_mean_gate(accounts, **kwargs)


def test_synthetic_calibration_reports_size_and_power_without_market_feedback():
    result = calibrate_evidence_gate(repeats=199, trials=40)
    assert result["status"] == "passed"
    assert result["power_curve"][-1]["detection_rate"] >= .8
    assert result["familywise_null_detection_rate"] <= result["null_tolerance"]
    assert result["synthetic_only"] and not result["threshold_tuning_from_market_results"]


@pytest.mark.parametrize("smoke", [False, True])
@pytest.mark.parametrize("variant", ["legacy", "cash_discovery", "temporal"])
def test_native_protocol_freezes_all_training_before_joint_promotion_and_outer(monkeypatch, tmp_path, smoke, variant):
    from Genetic_Algorithm import baseline_protocol as bp, walk_forward as wf, incremental
    from Genetic_Algorithm.artifacts import read_verified_manifest
    from factor_common.metrics import summarize_returns
    root = tmp_path / "run"; reads = []; searches = []
    cfg = config(validation_parameter_stability=True)
    if variant != "legacy":
        cfg = replace(cfg, baseline_comparison_mode="valid_accounts",
                      temporal_state_selection=variant == "temporal")
    for module in (bp, wf):
        monkeypatch.setattr(module, "_chronological_runtime_hashes", lambda: {"code": "fixed"})
        monkeypatch.setattr(module, "_chronological_source_snapshot", lambda *a: {"data": "fixed"})
        monkeypatch.setattr(module, "_require_search_history", lambda *a: None)
    monkeypatch.setattr(incremental, "reference_library_snapshot", lambda cfg: None)
    monkeypatch.setattr(bp, "calibrate_evidence_gate", lambda **k: {"status": "passed", "synthetic_only": True})
    monkeypatch.setattr(bp, "regime_context", lambda data: {"thresholds": {"volatility": 1.}})
    from Genetic_Algorithm import cost_fitness
    monkeypatch.setattr(cost_fitness, "regime_context", lambda data, **kw: {"thresholds": {"volatility": 1.}})
    def load(h5, stage, *a, **kw):
        reads.append(stage.name)
        assert stage.end < pd.Timestamp("2026-01-01")
        if stage.name == "walk_forward_promotion":
            assert len(searches) == 3
            assert read_verified_manifest(root / "controls_01/candidate_bank.json")["status"] == "frozen"
        if stage.name == "walk_forward_test":
            frozen = list(root.glob("arm_*/fold_01/frozen.json"))
            assert frozen and all(read_verified_manifest(p)["promotion_sha256"] for p in frozen)
        dates = pd.date_range(stage.start - pd.Timedelta(days=240), stage.end)
        columns = list("ABCDEFGHIJ")
        x = pd.DataFrame(np.tile(np.arange(1., 11.), (len(dates), 1)), index=dates, columns=columns)
        features = {"close": x, "quote_volume": x,
                    "taker_buy_base_volume": x * .3, "volume": x,
                    "volume_return_corr_5m_daily_v3": x / 10}
        return StageData(stage, features, x.notna(), x.loc[stage.start:].notna(), x.loc[stage.start:],
                         stage.name + str(stage.start.date()), {"accounting_fingerprint": "fixed"},
                         pd.DataFrame(), pd.DataFrame())
    for module in (bp, wf): monkeypatch.setattr(module, "load_stage", load)
    bases = {"daily": Node("taker_base_ratio"),
             "intraday": Node("volume_return_corr_5m_daily_v3"),
             "mixed": Node("volume_return_corr_5m_daily_v3")}
    def search(data, cfg, **kw):
        assert "walk_forward_promotion" not in reads
        searches.append(cfg.search_space)
        base = bases[cfg.search_space]; anchor = Candidate(base, expression_hash(base), (2., 1., -1), direction=1)
        child = Node("rolling_median_available", (base,), window=10)
        c = Candidate(child, expression_hash(child), (3., 1., -2), direction=1)
        diagnostics = {anchor.expression_id: {"baseline_incremental": {"kind": "fixed_baseline"}},
            c.expression_id: {"baseline_incremental": {"kind": "incremental_child", "anchor": {
                "expression_id": anchor.expression_id, "ast": asdict(base), "direction": 1, "score": list(anchor.score)}}}}
        if variant == "cash_discovery":
            diagnostics[c.expression_id]["baseline_incremental"] = {"kind": "independent_discovery", "anchor": None,
                "comparison_spec": {"mode": "cash_discovery", "anchor_id": None}}
        if variant == "temporal":
            for item in diagnostics.values(): item["temporal_state"] = {"score": .001, "status": "supported"}
        return SearchResult((c, anchor), (), 20, fitness_diagnostics=diagnostics)
    monkeypatch.setattr(bp, "search", search)
    def screen(c, *a, **kw):
        return {"expression_id": c.expression_id, "status": "accepted", "reasons": [], "metrics": {"sharpe": 1.}}
    for module in (bp, wf): monkeypatch.setattr(module, "_screen_chronological_candidate", screen)
    monkeypatch.setattr(wf, "deduplicate_training", lambda candidates, *a: candidates)
    def account(values, data, *a, **kw):
        rng = np.random.default_rng(188)
        r = pd.Series(.003 + rng.normal(0, .0003, len(data.opens)), index=data.opens.index)
        # Distinguishable frozen child account, with nonconstant positive delta.
        if values.iloc[0].isna().any(): r += .002 + rng.normal(0, .0002, len(r))
        return (summarize_returns(r), r, values) if kw.get("include_positions") else (summarize_returns(r), r)
    # Tag child values while keeping their computation/panels causal.
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    def evaluate(tree, features, eligible, **kw):
        x = evaluate_tree(tree, features, eligible, **kw)
        if tree.op == "rolling_median_available": x = x * 1.1
        return x
    # Use an account function that distinguishes child ranks via their level.
    def dual(values, data, *a, **kw):
        rng = np.random.default_rng(88)
        child = (values.mean(axis=1).iloc[-1] > .57) if values.mean(axis=1).iloc[-1] < 1 else False
        r = pd.Series(.003 + rng.normal(0, .0003, len(data.opens)), index=data.opens.index)
        if child: r += .002 + rng.normal(0, .0002, len(r))
        return {name: {"metrics": summarize_returns(r), "returns": r, "ledger": r.to_frame("return")}
                for name in ("all_costs", "trading_net")}
    monkeypatch.setattr(bp, "evaluate_tree", evaluate)
    monkeypatch.setattr(bp, "evaluate_dual_window", dual)
    monkeypatch.setattr(wf, "evaluate_cost_window", account)
    monkeypatch.setattr(cost_fitness, "evaluate_dual_window", dual)
    output = bp.run_baseline_protocol("unused", root, cfg, last_outer="2025-09-30", smoke=smoke)
    doc = read_verified_manifest(output)
    assert len(searches) == 3 and doc["past_displacement_is_diagnostic_only"]
    assert doc["uses_2026"] is False
    gate = read_verified_manifest(root / "controls_01/independent_gate.json")
    assert gate["joint_test"]["hypothesis_count"] >= 4
    bank = read_verified_manifest(root / "controls_01/candidate_bank.json")
    for key, entry in bank["entries"].items():
        columns = [n for n in gate["joint_test"]["records"] if n.startswith(key + ":")]
        assert len(columns) == (4 if entry["anchor"] else 2)
    if variant == "cash_discovery":
        assert any(e["kind"] == "independent_discovery" for e in bank["entries"].values())
        assert not any(n.endswith(":increment") for n in gate["joint_test"]["records"])
    if smoke: assert all(a["folds"][0]["selected_count"] == 0 for a in doc["arms"].values())
    else: assert any(a["folds"][0]["selected_count"] > 0 for a in doc["arms"].values())


def test_baseline_mode_cannot_bypass_independent_promotion(tmp_path):
    from Genetic_Algorithm.walk_forward import run_chronological_walk_forward
    with pytest.raises(ValueError, match="independent"):
        run_chronological_walk_forward("unused", tmp_path / "run", config(),
                                       first_test_start="2025-07-01", last_test_end="2025-09-30")


def test_per_fold_resolution_is_checked_before_loading_any_prices(tmp_path):
    from Genetic_Algorithm.baseline_protocol import run_baseline_protocol
    with pytest.raises(ValueError, match="per-fold"):
        run_baseline_protocol("unused", tmp_path / "run", config(evidence_bootstrap_repeats=19))
    assert not (tmp_path / "run").exists()


def test_calibration_failure_stops_before_real_search_or_market_load(monkeypatch, tmp_path):
    from Genetic_Algorithm import baseline_protocol as bp, incremental
    monkeypatch.setattr(bp, "_chronological_runtime_hashes", lambda: {})
    monkeypatch.setattr(bp, "_chronological_source_snapshot", lambda *a: {})
    monkeypatch.setattr(incremental, "reference_library_snapshot", lambda cfg: None)
    monkeypatch.setattr(bp, "calibrate_evidence_gate", lambda **k: {"status": "failed"})
    def forbidden(*a, **k): raise AssertionError("market data read before calibration passed")
    monkeypatch.setattr(bp, "load_stage", forbidden)
    monkeypatch.setattr(bp, "search", forbidden)
    with pytest.raises(ValueError, match="calibration failed"):
        bp.run_baseline_protocol("unused", tmp_path / "run", config(), last_outer="2025-09-30")
    assert (tmp_path / "run/status.txt").read_text().strip() == "failed"


def test_research_entry_dispatches_to_new_mode_and_honors_explicit_alpha(monkeypatch, tmp_path):
    from Genetic_Algorithm import baseline_protocol as bp, research_protocol as rp
    calls = []
    def run(h5, root, cfg, **kwargs):
        calls.append((cfg, kwargs)); return root
    monkeypatch.setattr(bp, "run_baseline_protocol", run)
    rp.run_protocol("unused", tmp_path / "first", config())
    assert calls[-1][1]["diagnostic_repeats"] == 0
    rp.run_protocol("unused", tmp_path / "second", config(), repeats=2, alpha=.025)
    assert calls[-1][1]["diagnostic_repeats"] == 2
    assert calls[-1][0].evidence_alpha == .025
