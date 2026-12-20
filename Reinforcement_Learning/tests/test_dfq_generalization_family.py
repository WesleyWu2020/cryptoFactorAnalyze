import pytest

from Reinforcement_Learning.dfq_generalization.family import aggregate_family, evaluation_plan, window_nodes
from Reinforcement_Learning.grammar import Grammar


def test_family_contains_parent_and_only_adjacent_window_changes():
    grammar = Grammar()
    parent = grammar.parse_formula("TsMean(close, 10)")
    variants = window_nodes(parent)
    formulas = {item.node.formula() for item in variants}
    assert formulas == {"TsMean(close, 10)", "TsMean(close, 5)", "TsMean(close, 20)"}
    plan = evaluation_plan(parent)
    assert len(plan) == 9
    assert sum(item["parent"] for item in plan) == 1
    assert len({item["family_id"] for item in plan}) == 1


def test_commutative_parent_does_not_duplicate_family():
    grammar = Grammar()
    left = grammar.parse_formula("Add(TsMean(close, 5), ret1)")
    right = grammar.parse_formula("Add(ret1, TsMean(close, 5))")
    assert evaluation_plan(left) == evaluation_plan(right)


def test_family_q25_requires_complete_preregistered_plan_and_never_picks_best():
    parent = Grammar().parse_formula("TsMean(close, 10)")
    plan = evaluation_plan(parent)
    keys = [(item["variant_id"], item["phase"]) for item in plan]
    measured = {key: (-10. if i == 0 else float(i)) for i, key in enumerate(keys)}
    result = aggregate_family(plan, measured)
    assert result["status"] == "ok"
    assert result["score"] == pytest.approx(2.0)
    assert result["score"] != max(measured.values())
    del measured[keys[0]]
    incomplete = aggregate_family(plan, measured)
    assert incomplete["status"] == "incomplete"
    assert incomplete["score"] is None
