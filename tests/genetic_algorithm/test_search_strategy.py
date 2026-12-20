"""Controls isolate proposal generation while retaining real ledger accounting."""
import pytest

import Genetic_Algorithm.evolution as ev
from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count
from Genetic_Algorithm.search_budget import charge_backtest
from test_baseline_evidence import panel
from test_frontier_decision_budget import cfg
from test_robust_exploration_guidance import platform


def run_control(monkeypatch, strategy="random", *, quality=2., eligible=False,
                parameter_pass=True, fail_nonfixed=False, **overrides):
    import Genetic_Algorithm.baselines as baselines
    import Genetic_Algorithm.cost_fitness as cf
    from Genetic_Algorithm.incremental import neighboring_trees

    fixed = [Node("return_1d"), Node("rolling_mean_available", (Node("return_1d"),), window=20)]
    fixed_ids = {expression_hash(t) for t in fixed}
    calls, observed, checks, regimes = [], [], [], []

    def evaluate(tree, subject, labels, config):
        identifier = expression_hash(tree)
        observed.append(identifier)
        for _ in range(3):
            charge_backtest(subject)
            calls.append("base")
        if fail_nonfixed and identifier not in fixed_ids:
            subject.fitness_diagnostics[identifier] = {"rank_alias_of": next(iter(fixed_ids))}
            raise ev.CandidateInvalidError("exact training rank alias before backtest")
        record = platform(quality, checked=False)
        record.update(scoring_period={"total_return": .1, "sharpe": 2.},
                      position_membership_id=identifier)
        record["baseline_incremental"] = {"kind": "fixed_baseline" if identifier in fixed_ids
                                          else "independent_discovery"}
        subject.fitness_diagnostics[identifier] = record
        subject.selection_evidence[identifier] = (
            subject.opens.mean(axis=1).pct_change().fillna(0.), subject.opens)
        return {"score": (quality if eligible else 0., 1., -node_count(tree)), "eligible": eligible,
                "reasons": () if eligible else ("base admission rejected",),
                "values": subject.opens, "direction": 1}

    def parameter(tree, direction, subject, config, metrics):
        n = len(neighboring_trees(tree, config.parameter_perturbation))
        for _ in range(n * 2):
            charge_backtest(subject)
            calls.append("parameter")
        checks.append(expression_hash(tree))
        q = 1.5 if parameter_pass else -1.
        return {**platform(q25=q)["training_parameter_stability"], "applicable": bool(n),
                "variants": [], "backtest_count": n * 2, "penalty_units": 0.,
                "all_neighbors_valid": True, "positive_fraction": float(parameter_pass),
                "neighbor_objective_q25": q, "neighbor_temporal_q25": .001}

    def dual(values, subject, *args, **kwargs):
        charge_backtest(subject)
        calls.append("regime")
        regimes.append(1)
        return {}

    monkeypatch.setattr(baselines, "fixed_baselines", lambda config: fixed)
    monkeypatch.setattr(cf, "training_parameter_stability", parameter)
    monkeypatch.setattr(cf, "training_regime_context", lambda *args: {"thresholds": {}})
    monkeypatch.setattr(cf, "cross_regime_evidence", lambda *args, **kwargs: {"passed": True})
    monkeypatch.setattr(cf, "evaluate_dual_window", dual)
    settings = dict(search_strategy=strategy, population=4, generations=128,
                    evaluate_candidate=evaluate, search_backtest_budget=120,
                    feedback_completion_reserve=8)
    settings.update(overrides)
    config = cfg(**settings)
    return ev.search(panel(), config), calls, observed, checks, regimes


def test_strategy_default_and_validation():
    assert SearchConfig().search_strategy == "genetic"
    for strategy in ("evolution", None, True):
        with pytest.raises(ValueError, match="search_strategy"):
            SearchConfig(search_strategy=strategy)
    for strategy in ("random", "baseline"):
        with pytest.raises(ValueError, match="bounded chronological"):
            SearchConfig(search_strategy=strategy)
        with pytest.raises(ValueError, match="initial winner"):
            cfg(search_strategy=strategy, initial_trees=(Node("return_1d"),))


def test_random_never_breeds_or_uses_frontier_templates_and_stays_in_real_budget(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("random control entered a breeding path")
    for name in ("_variation", "_tournament", "FreshEditFrontier", "fresh_mechanism_templates"):
        monkeypatch.setattr(ev, name, forbidden)
    result, calls, observed, _, _ = run_control(monkeypatch)
    strategy = result.research_diagnostics["search_strategy"]
    assert strategy["name"] == "random" and not strategy["breeding_enabled"]
    assert strategy["proposal_rng_independent_of_selection"]
    assert strategy["unique_control_proposals"] > 4
    assert len(observed) == len(set(observed))
    assert not result.research_diagnostics["diagnostic_variation"]["outcomes"]
    assert "fresh_edit_frontier" not in result.research_diagnostics
    assert all(not log.get("variation_lineage") and not log.get("parent_uses") for log in result.generation_log)
    assert result.research_diagnostics["backtest_budget"]["used"] == len(calls) <= 120
    assert "parameter" in calls


def test_random_proposal_prefix_does_not_depend_on_quality_or_parameter_outcomes():
    records = []
    for quality, passed in ((-1., False), (2., True)):
        with pytest.MonkeyPatch.context() as patch:
            result, *_ = run_control(patch, quality=quality, parameter_pass=passed)
            records.append(result.research_diagnostics["search_strategy"]["proposal_expression_ids"])
    assert records[0] and records[1]
    shorter = min(map(len, records))
    assert records[0][:shorter] == records[1][:shorter]


def test_template_matched_random_and_ga_share_a_precommitted_prefix(monkeypatch):
    records = {}
    for strategy, quality in (("genetic", 2.), ("random", -1.)):
        with monkeypatch.context() as patch:
            result, calls, observed, _, _ = run_control(
                patch, strategy, quality=quality, matched_template_prior=True,
                separate_parameter_evidence=True, behavior_account_search=True,
                symmetric_interaction_templates=True, pair_discovery_budget_fraction=.2,
                scheduled_discovery_continuation=(strategy == "genetic"),
                feedback_batch_size=1, generations=3, population=12,
            )
        prior = result.research_diagnostics["matched_template_prior"]
        ids = [row["expression_id"] for row in prior["proposals"]]
        assert len(ids) == len(set(ids)) > 0
        assert {row["source"] for row in prior["proposals"]} == {"pair_discovery", "mechanism_template"}
        assert observed[2:2 + len(ids)] == ids
        assert prior["evaluated_expression_ids"] == ids
        budget = result.research_diagnostics["backtest_budget"]
        assert budget["actual_calls"] == len(calls)
        assert budget["used"] <= 120
        assert result.research_diagnostics["pair_discovery"]["actual_base_account_calls"] <= 24
        records[strategy] = prior
        if strategy == "random":
            assert all(not log.get("variation_lineage") and not log.get("parent_uses")
                       for log in result.generation_log)
            assert not result.research_diagnostics["search_strategy"]["breeding_enabled"]
    assert records["genetic"] == records["random"]


def test_frozen_market_template_manifest_is_common_and_cutoff_invariant():
    from pathlib import Path
    import numpy as np
    import pandas as pd

    from Genetic_Algorithm.baselines import fixed_baselines
    from Genetic_Algorithm.cost_fitness import cost_profile
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.preparation_reuse_experiment import experiment_config
    from factor_common.grouping import target_weights
    from scripts.run_ga_matched_templates import configurations, template_rows

    arms = configurations(experiment_config(Path.cwd()))
    ga, random = (arms[name] for name in ("matched_genetic", "matched_random"))
    fixed = {expression_hash(tree) for tree in fixed_baselines(ga)}
    assert fixed == {expression_hash(tree) for tree in fixed_baselines(random)}
    assert template_rows(ga, fixed) == template_rows(random, fixed)
    assert not arms["random"].matched_template_prior
    assert all(c.hold_days == 3 and c.n_groups == 5 and c.search_backtest_budget == 128 for c in arms.values())

    dates = pd.date_range("2024-01-01", periods=100, name="date")
    assets = list("ABCDEFGH")
    rng = np.random.default_rng(87)
    shape = len(dates), len(assets)
    quality = pd.DataFrame(rng.random(shape) > .1, index=dates, columns=assets)
    plans = ev.matched_template_plan(ga, fixed)
    assert len(plans) == 16
    fields = set().union(*(ev.required_fields(tree) for _, tree in plans))
    context = {field: pd.DataFrame(rng.uniform(1., 10., shape), index=dates, columns=assets)
               for field in sorted(fields)}
    cutoff = dates[-16]
    prefix = {name: panel.loc[:cutoff] for name, panel in context.items()}
    profile = cost_profile(ga, 1)
    for _, tree in plans:
        full = evaluate_tree(tree, context, quality).loc[:cutoff]
        short = evaluate_tree(tree, prefix, quality.loc[:cutoff])
        assert short.notna().any().any()
        pd.testing.assert_frame_equal(full, short, check_exact=True)
        pd.testing.assert_frame_equal(target_weights(full, profile)["long_short"],
                                      target_weights(short, profile)["long_short"], check_exact=True)


def test_random_proposal_prefix_is_stable_across_budget_tiers():
    records = []
    for budget in (64, 120):
        with pytest.MonkeyPatch.context() as patch:
            result, *_ = run_control(patch, search_backtest_budget=budget)
            records.append(result.research_diagnostics["search_strategy"]["proposal_expression_ids"])
    assert records[0] == records[1][:len(records[0])]


def test_fixed_baseline_only_checks_fixed_formulas_once_without_filling_budget(monkeypatch):
    monkeypatch.setattr(ev, "_random_tree", lambda *args, **kwargs: pytest.fail("baseline sampled a formula"))
    monkeypatch.setattr(ev, "fresh_mechanism_templates", lambda *args: pytest.fail("baseline seeded mechanisms"))
    result, calls, observed, checks, regimes = run_control(monkeypatch, "baseline", eligible=True)
    assert len(observed) == len(set(observed)) == result.evaluations == 2
    assert len(checks) == len(regimes) == 2
    # The common diversity gate can reduce these deliberately identical
    # mocked accounts to a single checked representative.
    assert result.candidates and {c.expression_id for c in result.candidates} <= set(observed)
    assert result.research_diagnostics["backtest_budget"]["used"] == len(calls) < 120
    assert not result.research_diagnostics["search_strategy"]["proposal_expression_ids"]
    assert result.research_diagnostics["search_strategy"]["baseline_does_not_fill_unused_budget"]


def test_baseline_allows_exact_base_evaluation_cap(monkeypatch):
    result, *_ = run_control(monkeypatch, "baseline", search_evaluation_budget=2)
    assert result.evaluations == 2


def test_random_rank_aliases_never_receive_breeding_credit_or_reenter_evaluation(monkeypatch):
    result, calls, observed, *_ = run_control(monkeypatch, fail_nonfixed=True)
    assert len(observed) == len(set(observed))
    assert not result.candidates
    assert not result.research_diagnostics["diagnostic_variation"]["outcomes"]
    assert result.research_diagnostics["backtest_budget"]["used"] == len(calls) <= 120


def test_random_stops_bounded_when_only_repeated_fixed_formula_is_drawable(monkeypatch):
    monkeypatch.setattr(ev, "_random_tree", lambda *args, **kwargs: Node("return_1d"))
    result, calls, observed, *_ = run_control(monkeypatch)
    assert result.evaluations == len(observed) == 2
    assert result.research_diagnostics["search_strategy"]["formation_stop"] == \
        "bounded_fresh_proposal_attempts_exhausted"
    assert len(calls) < 120


def test_random_candidates_still_require_parameter_and_regime_checks(monkeypatch):
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    import numpy as np
    import pandas as pd

    result, calls, _, checks, regimes = run_control(monkeypatch, eligible=True)
    assert result.candidates and checks and regimes
    for c in result.candidates:
        assert c.expression_id in checks
        assert result.fitness_diagnostics[c.expression_id]["cross_regime_selection"]["passed"]
    assert result.research_diagnostics["backtest_budget"]["used"] == len(calls) <= 120
    # The grammar used by the control also remains cutoff invariant.
    config = cfg(search_strategy="random")
    data = panel(); source = data.features["close"]
    rng = np.random.default_rng(17)
    features = {name: pd.DataFrame(rng.uniform(.1, 2., source.shape), index=source.index, columns=source.columns)
                for name in stage_fields(config)}
    cutoff = pd.Timestamp("2024-09-30")
    for _ in range(10):
        tree = ev._random_tree(rng, config)
        full = evaluate_tree(tree, features, data.eligible).loc[:cutoff]
        truncated = evaluate_tree(tree, {k: v.loc[:cutoff] for k, v in features.items()},
                                  data.eligible.loc[:cutoff]).reindex_like(full)
        np.testing.assert_allclose(full, truncated, atol=1e-12, rtol=1e-12, equal_nan=True)


def test_failed_parameter_platform_cannot_be_admitted_by_random_control(monkeypatch):
    result, calls, _, checks, _ = run_control(monkeypatch, eligible=True, parameter_pass=False)
    assert checks
    assert any(r.get("training_parameter_stability", {}).get("applicable")
               for r in result.fitness_diagnostics.values())
    for candidate in result.candidates:
        stability = result.fitness_diagnostics[candidate.expression_id]["training_parameter_stability"]
        assert not stability["applicable"]
    assert result.research_diagnostics["backtest_budget"]["used"] == len(calls) <= 120
