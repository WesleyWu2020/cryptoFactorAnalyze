"""Training direction and opportunity accounting, without relaxing admission."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.baselines import incremental_objective, register_comparison
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count
from Genetic_Algorithm.evolution import Candidate, search
from Genetic_Algorithm.research import (ExplorationArchive, exploration_delta, exploration_order,
    exploration_parent, exploration_pareto_ranks, exploration_vector)
from Genetic_Algorithm.research import supported_exploration
from test_baseline_evidence import panel
from test_effective_variation import cfg as previous_config


def cfg(**overrides):
    defaults = dict(exploration_incremental_pareto=True, exploration_opportunity_protection=True)
    defaults.update(overrides)
    return previous_config(**defaults)


def candidate(name, window=10):
    tree = Node("rolling_mean_available", (Node("taker_base_ratio"),), window=window)
    return Candidate(tree, name, (0., -1., -2), False, ("quality",), 1)


def evidence(quality, delta=None, *, kind="incremental_child", time=.001, valid=True):
    incremental = {"kind": kind}
    if delta is not None:
        incremental["accounts"] = {k: {"lower_bound": delta} for k in ("all_costs", "trading_net")}
    return {"exploration_score": [quality, 0., -2], "exploration_validity_passed": valid,
            "baseline_incremental": incremental, "temporal_state": {"score": time}}


def bank(config):
    data = panel()
    tree = Node("taker_base_ratio")
    returns = pd.Series(np.resize([-.003, .001], 200), index=pd.date_range("2024-04-01", periods=200))
    dual = {k: {"returns": returns.copy()} for k in ("all_costs", "trading_net")}
    data.baseline_evidence.update(ready=False, fixed_ids={expression_hash(tree)}, comparison_accounts={})
    register_comparison(tree, dual, data, config, 1)
    data.baseline_evidence["ready"] = True
    return data, tree, returns


def test_paired_increment_changes_fronts_and_archive_capacity_not_just_a_tie_break():
    c = cfg(population=4, exploration_niche_capacity=2, exploration_opportunity_protection=False)
    strong_absolute, strong_delta, dominated = [candidate(n, w) for n, w in [("a", 10), ("b", 20), ("c", 40)]]
    d = {"a": evidence(3., -.001), "b": evidence(2., .002), "c": evidence(2.5, -.002)}
    ranks = exploration_pareto_ranks([strong_absolute, strong_delta, dominated], d, c)
    assert ranks["a"][1] == ranks["b"][1] == 0 and ranks["c"][1] == 1
    archive = ExplorationArchive(c, d)
    assert {i.expression_id for i in archive.update([strong_absolute, dominated, strong_delta], 0, set(), 4)} == {"a", "b"}
    # Lexicographic quality would have kept a,c. Tournament ranks are computed
    # from the whole niche, so an increment-rich b has a reproduction path.
    rng = np.random.default_rng(49)
    selected = [exploration_parent([strong_absolute, strong_delta, dominated], d, c, rng).expression_id
                for _ in range(300)]
    assert selected.count("b") > 30


def test_missing_delta_and_time_are_not_zero_or_crowding_boundary_rewards():
    c = cfg(exploration_opportunity_protection=False)
    items = [candidate(n) for n in ("measured", "missing_delta", "missing_time")]
    d = {"measured": evidence(1., -.01), "missing_delta": evidence(100.),
         "missing_time": evidence(100., .1, time=None)}
    assert exploration_vector(items[1], d, c) == ("incremental_child", 2, (100., .001))
    assert exploration_delta(d["missing_delta"]) is None
    assert [i.expression_id for i in exploration_order(items, d, c)] == ["measured", "missing_time", "missing_delta"]
    rng = np.random.default_rng(7)
    assert all(exploration_parent(items, d, c, rng).expression_id == "measured" for _ in range(30))


def test_fixed_baselines_cash_and_children_are_separate_comparison_classes():
    c = cfg(exploration_opportunity_protection=False)
    items = [candidate(n) for n in ("fixed", "cash", "child", "unknown")]
    d = {"fixed": evidence(2., kind="fixed_baseline"), "cash": evidence(3., kind="independent_discovery"),
         "child": evidence(1., -.002), "unknown": evidence(100., kind="unavailable")}
    assert exploration_vector(items[0], d, c)[2] == (2., .001)
    assert exploration_vector(items[1], d, c)[2] == (3., .001)
    rng = np.random.default_rng(19)
    chosen = {exploration_parent(items, d, c, rng).expression_id for _ in range(120)}
    assert chosen == {"fixed", "cash", "child"}
    assert exploration_order(items, d, c)[-1].expression_id == "unknown"
    assert supported_exploration([], d, c) == []  # a checked-elite-only parent pool


@pytest.mark.parametrize("kind", ["incremental_child", "unverified"])
def test_missing_increment_cannot_gain_opportunity_priority_or_lifetime_from_raw_quality(kind):
    c = cfg(population=4, exploration_niche_capacity=1)
    measured, missing = candidate("measured", 10), candidate("missing", 20)
    d = {"measured": evidence(-1., -.001), "missing": evidence(100., kind=kind)}
    archive = ExplorationArchive(c, d)
    assert archive.update([measured, missing], 0, set(), 4) == [measured]
    assert not archive.needs_opportunity(missing, 2)
    rng = np.random.default_rng(19)
    assert all(exploration_parent([measured, missing], d, c, rng, archive=archive, generation=1) == measured
               for _ in range(20))


def test_time_support_is_resolved_before_opportunity_priority():
    c = cfg(population=4, exploration_niche_capacity=1)
    measured, missing = candidate("measured", 10), candidate("missing", 20)
    d = {"measured": evidence(-1., -.001), "missing": evidence(100., .001, time=None)}
    archive = ExplorationArchive(c, d)
    assert archive.update([measured, missing], 0, set(), 4) == [measured]
    rng = np.random.default_rng(19)
    assert exploration_parent([measured, missing], d, c, rng, archive=archive, generation=1) == measured


def test_dual_increment_uses_weaker_side_and_preserves_negative_absolute_quality():
    c = cfg(); data, anchor, r = bank(c)
    tree = Node("rolling_median_available", (anchor,), window=20)
    dual = {"all_costs": {"returns": r + .001}, "trading_net": {"returns": r - .0001}}
    score, reasons, record = incremental_objective(tree, r + .001, data, c, (2., 1., -2), dual=dual, direction=1)
    assert record["accounts"]["all_costs"]["passed"]
    assert not record["accounts"]["trading_net"]["passed"]
    assert record["lower_bound"] == pytest.approx(-.0001) and record["weaker_account"] == "trading_net"
    assert reasons and score[0] <= 0
    winning = {k: {"returns": r + .0001} for k in dual}
    score, reasons, record = incremental_objective(tree, r + .0001, data, c, (-1., -.2, -2), dual=winning, direction=1)
    assert record["passed"] and score[0] == -1.
    assert all(record["accounts"][k]["paired_account"] for k in dual)
    assert record["comparison_spec"]["anchor_id"] == expression_hash(anchor)


@pytest.mark.parametrize("change", ["dates", "funded_ledger", "neighbor_direction", "neighbor_cost", "anchor_direction", "anchor_cost"])
def test_frozen_dual_comparisons_reject_calendar_direction_and_cost_changes(change):
    c = cfg(); data, anchor, r = bank(c)
    tree = Node("rolling_median_available", (anchor,), window=20)
    dual = {k: {"returns": r + .001} for k in ("all_costs", "trading_net")}
    _, _, first = incremental_objective(tree, r + .001, data, c, (2., 1., -2), dual=dual, direction=1)
    spec = first["comparison_spec"]; direction = 1; evaluated = r + .001
    if change == "dates": dual["trading_net"]["returns"] = evaluated.iloc[1:]
    if change == "funded_ledger": evaluated = evaluated + .01
    if change == "neighbor_direction": direction = -1
    if change == "neighbor_cost": c = replace(c, hold_days=3, n_groups=6)
    if change == "anchor_direction": data.baseline_evidence["comparison_accounts"][expression_hash(anchor)]["direction"] = -1
    if change == "anchor_cost": data.baseline_evidence["comparison_accounts"][expression_hash(anchor)]["profile"]["n_groups"] = 6
    with pytest.raises(ValueError):
        incremental_objective(tree, evaluated, data, c, (2., 1., -2), dual=dual, direction=direction, frozen_spec=spec)


def test_parameter_neighbors_keep_dual_accounts_and_the_original_spec(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf
    # Load the lazily imported neighboring-tree helper before patching its
    # sibling evaluator; otherwise its imported alias survives this test.
    from Genetic_Algorithm import incremental
    from Genetic_Algorithm.daily_intraday import evaluator
    c = cfg(); data, anchor, r = bank(c)
    tree = Node("rolling_mean_available", (anchor,), window=20)
    dual = {k: {"returns": r + .001} for k in ("all_costs", "trading_net")}
    _, _, initial = incremental_objective(tree, r + .001, data, c, (2., 1., -2), dual=dual, direction=1)
    data.fitness_diagnostics[expression_hash(tree)] = {"baseline_incremental": initial}
    metrics = {"total_return": .1, "sharpe": 2.}
    monkeypatch.setattr(evaluator, "evaluate_tree", lambda *a, **kw: data.opens)
    monkeypatch.setattr(cf, "evaluate_cost_window", lambda *a, **kw: (metrics, r + .001))
    monkeypatch.setattr(cf, "evaluate_dual_window", lambda *a, **kw: dual)
    monkeypatch.setattr(cf, "training_net_stability", lambda *a: {"quarters": {"Q": metrics}})
    monkeypatch.setattr(cf, "aggregate_cost_score", lambda *a, **kw: ((2., 1., -2), ()))
    from Genetic_Algorithm import temporal
    monkeypatch.setattr(temporal, "temporal_state_evidence", lambda *a: {"score": .001})
    data.baseline_evidence["temporal_context"] = {}
    result = cf.training_parameter_stability(tree, 1, data, c, metrics)
    assert len(result["variants"]) == 2
    assert all(v["baseline_incremental"]["comparison_spec"] == initial["comparison_spec"] for v in result["variants"])
    assert all(len(v["baseline_incremental"]["accounts"]) == 2 for v in result["variants"])


def test_unused_good_parent_is_protected_but_cache_aliases_never_extend_maximum_age():
    c = cfg(population=4); p = candidate("parent"); d = {"parent": evidence(1., -.001)}
    archive = ExplorationArchive(c, d)
    archive.update([p], 0, set(), 4)
    row = {"parents": ["parent"], "child": "cached_alias", "ast_changed": True,
           "first_evaluation": False, "effective_offspring": False}
    archive.record_lineage([row] * 3)
    assert archive.update([p], 2, set(), 4) == [p]
    assert archive.report(2)[0]["actual_contributions"] == 3
    assert archive.report(2)[0]["effective_offspring"] == 0
    assert archive.update([p], 3, set(), 4) == [p]
    assert archive.update([p], 4, set(), 4) == []
    assert archive.update([p], 8, set(), 4) == []
    assert archive.born["parent"] == 0


def test_effective_quota_is_distinct_children_and_not_formula_or_duplicate_proposals():
    c = cfg(); p = candidate("parent"); archive = ExplorationArchive(c, {"parent": evidence(1., -.001)})
    archive.update([p], 0, set(), 2)
    def row(child, effective):
        return {"parents": ["parent"], "child": child, "ast_changed": True,
                "first_evaluation": True, "effective_offspring": effective}
    archive.record_lineage([row("equivalent_positions", False), row("first", True), row("first", True)])
    assert len(archive.effective_children["parent"]) == 1 and archive.active(2)
    archive.record_lineage([row("second", True)])
    assert not archive.active(2)


@pytest.mark.parametrize("quality,delta,valid", [(0., -.001, True), (2., .001, False)])
def test_no_quality_or_invalid_basic_data_does_not_receive_protection(quality, delta, valid):
    c = cfg(); p = candidate("parent"); archive = ExplorationArchive(c, {"parent": evidence(quality, delta, valid=valid)})
    archive.update([p], 0, set(), 2)
    assert not archive.active(2)


def test_positive_dual_increment_can_protect_exploration_without_granting_admission():
    c = cfg(); p = candidate("parent"); archive = ExplorationArchive(c, {"parent": evidence(-.2, .001)})
    assert archive.update([p], 0, set(), 2) == [p]
    assert archive.active(2) == [p] and not p.eligible


def test_dominated_parent_is_not_protected_and_opportunities_prefer_unused_representative():
    c = cfg(population=4); a, b = candidate("weak", 10), candidate("strong", 20)
    d = {"weak": evidence(1., -.001), "strong": evidence(2., .001)}
    archive = ExplorationArchive(c, d)
    archive.update([a, b], 0, set(), 4)
    assert archive.active(2) == [b]
    # Nondominated peers: the used one cannot consume the next priority slot.
    d["weak"] = evidence(3., -.001)
    archive.update([a, b], 1, set(), 4)
    archive.contributions["strong"] = 3
    rng = np.random.default_rng(9)
    assert exploration_parent([a, b], d, c, rng, archive=archive, generation=1) == a
    assert exploration_parent([a, b], d, c, rng, archive=archive, generation=1, pending={"weak": 4}) == b


def test_budgeted_search_is_reproducible_and_does_not_admit_exploratory_survivors():
    def run(pareto, protect):
        calls = []
        def evaluate(tree, data, labels, c):
            identifier = expression_hash(tree); calls.append(identifier)
            raw = int(identifier[:4], 16) / 65536
            kind = "fixed_baseline" if identifier in data.baseline_evidence["fixed_ids"] else "incremental_child"
            data.fitness_diagnostics[identifier] = {**evidence(.1 + raw, .001 - raw * .002, kind=kind),
                                                     "position_membership_id": identifier}
            return {"score": (0., -1., -node_count(tree)), "eligible": False,
                    "reasons": ("quality",), "values": data.opens, "direction": 1}
        c = cfg(population=6, generations=20, search_space="daily", search_evaluation_budget=32,
                evaluate_candidate=evaluate, exploration_incremental_pareto=pareto,
                exploration_opportunity_protection=protect)
        result = search(panel(), c)
        assert result.evaluations == len(calls) == 32
        assert not result.candidates
        assert result.generation_log[-1]["evaluation_budget_exhausted"]
        for g in result.generation_log[1:]:
            assert max(g["parent_uses"].values(), default=0) <= c.exploration_parent_use_limit
            assert max(g["parent_family_uses"].values(), default=0) <= c.exploration_parent_use_limit
            for row in g["variation_lineage"]:
                if row["effective_offspring"]:
                    assert row["first_evaluation"] and row["ast_changed"] and not row["cached_before_proposal"]
        return result
    legacy = run(False, False); pareto = run(True, False); complete = run(True, True)
    assert legacy.evaluations == pareto.evaluations == complete.evaluations
    assert complete.generation_log == run(True, True).generation_log


def test_first_evaluation_with_old_positions_gets_no_opportunity_credit(monkeypatch):
    def evaluate(tree, data, labels, c):
        identifier = expression_hash(tree)
        data.fitness_diagnostics[identifier] = {**evidence(1., .001, kind="fixed_baseline"),
                                              "position_membership_id": "all_formulas_same_position"}
        return {"score": (0., -1., -node_count(tree)), "eligible": False,
                "reasons": ("quality",), "values": data.opens, "direction": 1}
    c = cfg(population=6, generations=3, search_space="daily", evaluate_candidate=evaluate)
    result = search(panel(), c)
    rows = [row for g in result.generation_log[1:] for row in g["variation_lineage"]]
    assert any(row["first_evaluation"] for row in rows)
    assert not any(row["effective_offspring"] for row in rows)
    assert all(row["effective_offspring"] == 0 for g in result.generation_log for row in g["exploration_archive"])


def test_late_account_error_keeps_raw_diagnostic_but_cannot_protect_invalid_parent(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf, baselines
    c = cfg(temporal_state_selection=False, mechanism_context_templates=False, min_quarter_days=1)
    data = panel(); dates = data.opens.loc["2024-04-01":].index
    r = pd.Series(np.resize([.003, -.001], len(dates)), index=dates)
    positions = data.opens.loc[dates] * 0 + 1
    metrics = {"total_return": .2, "sharpe": 2.}
    monkeypatch.setattr(cf, "_daily_ic", lambda *a: pd.DataFrame({"date": data.opens.index, "rank_ic": .1, "n_pairs": 6}))
    monkeypatch.setattr(cf, "evaluate_cost_window", lambda *a, **kw: (metrics, r, positions))
    monkeypatch.setattr(cf, "evaluate_dual_window", lambda *a, **kw: {k: {"returns": r, "metrics": metrics}
                                                                                    for k in ("all_costs", "trading_net")})
    monkeypatch.setattr(cf, "training_net_stability", lambda *a: {"quarters": {"Q": metrics}})
    monkeypatch.setattr(cf, "aggregate_cost_score", lambda *a, **kw: ((2., 1., -1), ()))
    monkeypatch.setattr(cf, "funding_adverse_evidence", lambda *a: {"passed": True})
    def fail(*args, **kwargs):
        raise ValueError("uncertified paired trading account")
    monkeypatch.setattr(baselines, "incremental_objective", fail)
    tree = Node("return_1d")
    score, passed, reasons, direction, diagnostic = cf.score_all_costs(data.opens, data.opens, data, c, 1, baseline_tree=tree)
    assert not passed and diagnostic["exploration_score"][0] == 2.
    assert not diagnostic["exploration_validity_passed"]
    item = Candidate(tree, expression_hash(tree), score, passed, reasons, direction)
    archive = ExplorationArchive(c, {item.expression_id: diagnostic})
    archive.update([item], 0, set(), 2)
    assert not archive.active(2)


def test_invalid_child_computation_does_not_consume_effective_opportunity_quota():
    def evaluate(tree, data, labels, c):
        identifier = expression_hash(tree)
        fixed = identifier in data.baseline_evidence["fixed_ids"]
        data.fitness_diagnostics[identifier] = {
            **evidence(1., .001, kind="fixed_baseline" if fixed else "incremental_child", valid=fixed),
            "position_membership_id": identifier}
        return {"score": (0., -1., -node_count(tree)), "eligible": False,
                "reasons": ("uncertified accounting" if not fixed else "quality",),
                "values": data.opens, "direction": 1}
    result = search(panel(), cfg(population=6, generations=5, search_space="daily", evaluate_candidate=evaluate))
    rows = [r for g in result.generation_log[1:] for r in g["variation_lineage"]]
    assert any(r["first_evaluation"] for r in rows)
    assert not any(r["effective_offspring"] for r in rows)


@pytest.mark.parametrize("changes", [{"search_evaluation_budget": True}, {"search_evaluation_budget": 0},
    {"exploration_min_effective_offspring": 0}, {"exploration_max_age": 1},
    {"exploration_incremental_pareto": False}, {"exploration_opportunity_protection": "true"}])
def test_invalid_opportunity_config_is_rejected(changes):
    with pytest.raises((TypeError, ValueError)):
        cfg(**changes)


def test_evaluation_budget_cannot_truncate_the_fixed_baseline_bank():
    with pytest.raises(ValueError, match="every fixed baseline"):
        search(panel(), cfg(search_space="daily", search_evaluation_budget=20))
