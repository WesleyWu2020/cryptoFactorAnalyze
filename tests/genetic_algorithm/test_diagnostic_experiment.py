from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.config import Stage
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.diagnostic_experiment import load_design, comparison_configs, training_summary
from Genetic_Algorithm.evolution import Candidate, SearchResult
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash


DESIGN = Path(__file__).resolve().parents[2] / "Genetic_Algorithm/configs/search_diagnostic_experiment.json"


def test_committed_design_has_all_methods_seeds_budget_tiers_and_existing_gates():
    design, base = load_design(DESIGN)
    configs = comparison_configs(base, design)
    assert len(configs) == 13
    assert sum(c.search_backtest_budget for c in configs.values()) * 2 == 20480
    assert base.generations == 128
    assert base.hold_days == 3 and base.reference_factor == "GP_Factor"
    assert base.return_correlation_limit == .6
    for cfg in configs.values():
        assert cfg.search_space == "mixed" and cfg.search_evaluation_budget == 4096
        assert cfg.validation_parameter_stability and cfg.training_parameter_stability
        assert cfg.fresh_edit_parent_selection and cfg.decision_value_parameter_checks
        assert cfg.n_groups == 5 and cfg.reference_factor == "GP_Factor"


@pytest.mark.parametrize("key,value", [
    ("seeds", [49, 49]), ("seeds", [True]), ("seeds", []),
    ("backtest_budgets", [256, 512]), ("base_evaluation_safety_cap", 512),
    ("generations", 2), ("search_space", "intraday"),
    ("last_outer", "2026-03-31"), ("base_config", "../config.json")])
def test_invalid_or_later_data_design_is_rejected_before_execution(tmp_path, key, value):
    raw = json.loads(DESIGN.read_text()); raw[key] = value
    path = tmp_path / "design.json"; path.write_text(json.dumps(raw))
    with pytest.raises(ValueError): load_design(path)


def test_comparison_rejects_cost_feature_or_admission_changes():
    from Genetic_Algorithm.baseline_protocol import _comparison_configs
    design, base = load_design(DESIGN)
    good = comparison_configs(base, design)
    for cfg in [replace(base, min_all_costs_sharpe=.1), replace(base, return_correlation_limit=.9),
                replace(base, parameter_min_positive_fraction=.5)]:
        with pytest.raises(ValueError, match="preserve"):
            _comparison_configs(base, {"changed": cfg})
    with pytest.raises(ValueError, match="identity"):
        _comparison_configs(base, {"../escaped": next(iter(good.values()))})


def test_training_summary_distinguishes_positive_returns_quality_and_progress():
    result = SearchResult((), (), 4, fitness_diagnostics={
        "a": {"exploration_score": [-1.], "three_day_accounts": {
            "all_costs": {"total_return": .2}, "trading_net": {"total_return": .1}},
            "position_membership_id": "same"},
        "b": {"exploration_score": [2.], "position_membership_id": "same",
            "baseline_incremental": {"passed": True}},
        "alias": {"rank_alias_of": "a"}}, research_diagnostics={
            "diagnostic_variation": {"outcomes": [
                {"status": "measured", "progress": True}, {"status": "invalid_or_position_alias"}]}})
    out = training_summary(result)
    assert out["positive_dual_return_records"] == 1
    assert out["positive_absolute_quality_records"] == 1
    assert out["unique_position_memberships"] == 1
    assert out["complete_incremental_feedback"] == 1 and out["incremental_progress"] == 1


def test_all_comparison_searches_freeze_before_promotion_and_pay_separate_reference_costs(monkeypatch, tmp_path):
    from Genetic_Algorithm import baseline_protocol as bp, incremental
    _, base = load_design(DESIGN)
    base = replace(base, evidence_bootstrap_repeats=99)
    configs = {name: replace(base, search_strategy=strategy, search_backtest_budget=512,
                             search_evaluation_budget=4096, seed=seed)
               for name, strategy, seed in [("baseline", "baseline", 49),
                   ("random_s73", "random", 73), ("genetic_s101", "genetic", 101)]}
    searches, gates, reads = [], [], []
    root = tmp_path / "experiment"
    monkeypatch.setattr(bp, "_chronological_runtime_hashes", lambda: {})
    monkeypatch.setattr(bp, "_chronological_source_snapshot", lambda *a: {})
    monkeypatch.setattr(bp, "_require_search_history", lambda *a: None)
    monkeypatch.setattr(incremental, "reference_library_snapshot", lambda cfg: None)
    monkeypatch.setattr(bp, "calibrate_evidence_gate", lambda **kw: {"status": "passed"})
    monkeypatch.setattr(bp, "training_regime_context", lambda *a: {"thresholds": {"volatility": 1.}})

    def load(h5, stage, *a, **kw):
        assert stage.end < pd.Timestamp("2026-01-01")
        reads.append(stage.name)
        if stage.name == "walk_forward_promotion":
            assert len(searches) == 6
            assert all((root / f"controls_{i:02d}/candidate_bank.json").exists() for i in (1, 2))
        dates = pd.date_range(stage.start - pd.Timedelta(days=240), stage.end)
        x = pd.DataFrame(1., index=dates, columns=list("AB"))
        return StageData(stage, {"close": x}, x.notna(), x.loc[stage.start:].notna(),
            x.loc[stage.start:], stage.name + str(stage.start), {"accounting_fingerprint": "fixed"},
            pd.DataFrame(), pd.DataFrame())

    monkeypatch.setattr(bp, "load_stage", load)
    tree = Node("return_1d"); identifier = expression_hash(tree)
    candidate = Candidate(tree, identifier, (1., 1., -1), direction=1)

    def search(data, cfg, **kw):
        assert "walk_forward_promotion" not in reads
        assert data.reference_evidence == {}
        data.reference_evidence["paid_once"] = True
        searches.append((cfg.search_strategy, cfg.seed))
        return SearchResult((candidate,), (), 1, fitness_diagnostics={
            identifier: {"baseline_incremental": {"kind": "fixed_baseline"}}})

    monkeypatch.setattr(bp, "search", search)
    monkeypatch.setattr(bp, "evaluate_tree", lambda tree, features, eligible: features["close"])

    def dual(values, data, cfg, direction, start, end):
        r = pd.Series(np.resize([.001, -.0001], len(data.opens)), index=data.opens.index)
        return {name: {"returns": r, "metrics": {"sharpe": 1.}}
                for name in ("all_costs", "trading_net")}

    monkeypatch.setattr(bp, "evaluate_dual_window", dual)
    monkeypatch.setattr(bp, "_screen_chronological_candidate", lambda *a: {
        "status": "accepted", "reasons": []})

    def joint(accounts, **kw):
        assert len(searches) == 6
        assert len(accounts) == 2  # Same frozen formula from three methods is tested once.
        gates.append(kw)
        return {"records": {k: {"passed": True} for k in accounts}, "hypothesis_count": 2}

    monkeypatch.setattr(bp, "simultaneous_mean_gate", joint)

    def quarterly(h5, folder, cfg, **kwargs):
        assert len(gates) == 2
        folder.mkdir()
        artifact = write_artifact(folder / "summary.json", {"passed": True,
            "all_costs_portfolio": {}, "folds": [
                {"shortlist_count": 1, "promotion_count": 1, "selected_count": 1}]}, immutable=True)
        return {"artifact": str(artifact)}

    monkeypatch.setattr(bp, "run_chronological_walk_forward", quarterly)
    path = bp.run_baseline_protocol("unused", root, base, search_configs=configs)
    assert len(read_verified_manifest(path)["arms"]) == 3
    assert all(g["alpha"] == .025 for g in gates)
    for i in (1, 2):
        bank = read_verified_manifest(root / f"controls_{i:02d}/candidate_bank.json")
        assert len(bank["entries"]) == 1
        assert len(next(iter(bank["entries"].values()))["arms"]) == 3
    plan = read_verified_manifest(root / "experiment.json")
    assert plan["comparison_design"]["independent_reference_cache_per_search"]
