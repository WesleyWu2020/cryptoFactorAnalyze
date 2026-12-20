import pytest

from Reinforcement_Learning.dfq_generalization.mechanisms import (
    MECHANISMS, MechanismGrammar, MechanismScheduler, SHARES, allocate,
)
from Reinforcement_Learning.grammar import Node


def test_all_eight_mechanisms_and_exact_matched_budget():
    assert len(MECHANISMS) == 8
    assert allocate(4096) == {"structured": 1639, "mutation": 1024,
                              "free_ppo": 819, "matched_random": 614}
    for total in (1, 7, 100, 4097):
        assert sum(allocate(total).values()) == total
    assert sum(SHARES.values()) == 1


def test_mechanism_gate_requires_economic_groups_and_bounds_depth():
    grammar = MechanismGrammar(max_tokens=16, feature_set="ext_v1", mechanism="orderflow_pressure")
    valid = grammar.parse_formula("Mul(TsMean(taker_share, 5), Lag(ret1, 5))")
    missing_orderflow = Node("TsMean", (Node("ret1"), 5))
    wrong_operator = Node("VwapReversal", (Node("open"), Node("close"), Node("open"), Node("close")))
    assert grammar.accepts(valid)
    assert not grammar.accepts(missing_orderflow)
    assert not grammar.accepts(wrong_operator)


def test_mechanism_masks_never_enable_forbidden_leaf_or_operator():
    for name in MECHANISMS:
        grammar = MechanismGrammar(max_tokens=16, feature_set="ext_v1", mechanism=name)
        mask = grammar.mask((), remaining=16)
        assert mask.any()
        for index, action in enumerate(grammar.actions):
            if action.value in grammar.feature_names and action.value not in MECHANISMS[name].features:
                assert not mask[index]


def test_scheduler_covers_each_mechanism_and_sets_grammar():
    scheduler = MechanismScheduler("structured", seed=41)
    chosen = [scheduler.schedule() for _ in range(16)]
    assert set(chosen) == set(MECHANISMS)
    assert all(chosen.count(name) == 2 for name in MECHANISMS)
    grammar = MechanismGrammar(max_tokens=16, feature_set="ext_v1")
    schedule = scheduler.env_schedule(grammar)
    template, features = schedule(0)
    assert template == "free"
    assert grammar.mechanism is not None
    assert features == grammar.mechanism.features
