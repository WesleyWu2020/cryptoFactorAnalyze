from types import SimpleNamespace

import pytest

from Reinforcement_Learning.dfq_net_consensus.objective import (
    NetConsensusScorer, build_prior, consensus_signature, positive_net,
)
from Reinforcement_Learning.grammar import Grammar


def record(seed, signature, net, folds=(1, 1, -1)):
    return {"seed": seed, "net_evaluated": True,
            "consensus": {"signature": signature},
            "components": {"n": net},
            "folds": [{"net_bp": value} for value in folds]}


def test_economic_family_signature_canonicalizes_commutative_operators():
    grammar = Grammar(feature_set="ext_v1")
    left = grammar.parse_formula("Add(TsMean(close, 5), Rank(taker_share))")
    right = grammar.parse_formula("Add(Rank(taker_share), TsMean(ret1, 5))")
    assert consensus_signature(left) == consensus_signature(right)
    assert "F:momentum" in consensus_signature(left)
    assert "F:orderflow" in consensus_signature(left)


def test_prior_requires_two_net_evaluated_seeds_and_positive_rule():
    records = [record(41, "shared", 2), record(42, "shared", 1),
               record(43, "single", 3), record(44, "shared", -1)]
    prior = build_prior(records)
    assert prior["shared"] == {"net_evaluated_seed_count": 3,
                               "net_positive_seed_count": 2, "bonus": pytest.approx(.25)}
    assert "single" not in prior
    assert positive_net(records[0])
    assert not positive_net(record(45, "bad", 1, folds=(1, -1, -1)))


class FakeTemporal:
    fast = False

    def __init__(self):
        self.full_calls = 0

    def evaluate(self, node, *, full=False):
        if not full:
            return {"reward": .2, "status": "ok", "folds": []}
        self.full_calls += 1
        return {"reward": .4, "status": "ok", "components": {"n": 2.},
                "folds": [{"net_bp": 1.}, {"net_bp": 2.}, {"net_bp": -1.}]}

    def behavior(self, node):
        return {"targets": node.formula()}

    def final_direction(self, node):
        return {"direction": -1}


def test_scorer_uses_exact_net_and_frozen_consensus_bonus():
    temporal = FakeTemporal()
    signature = consensus_signature(Grammar().parse_formula("Add(ret1, close)"))
    scorer = NetConsensusScorer(temporal, prior={signature: {
        "net_evaluated_seed_count": 2, "net_positive_seed_count": 1, "bonus": .15}},
        seed=41, phase="phase2")
    result = scorer.evaluate(Grammar().parse_formula("Add(ret1, close)"))
    assert result["reward"] == pytest.approx(.55)
    assert result["temporal_reward_before_consensus"] == .4
    assert result["net_evaluated"]
    assert temporal.full_calls == 1
    assert scorer.records[0]["final_direction"]["direction"] == -1
    assert positive_net(scorer.records[0])
