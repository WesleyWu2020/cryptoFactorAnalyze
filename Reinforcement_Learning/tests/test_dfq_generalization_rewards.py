import numpy as np
import pytest

from Reinforcement_Learning.dfq_generalization.rewards import (
    METHODS, audit_fold, robust_composite, score_candidate, stable_unit, stratified_audit,
)
from Reinforcement_Learning.dfq_net_consensus.objective import NetConsensusScorer
from Reinforcement_Learning.grammar import Grammar


def test_robust_composite_penalizes_dispersion_parameter_loss_and_complexity():
    base = robust_composite([2, 2, 2], [2, 2, 2], tokens=5, token_limit=20)
    dispersed = robust_composite([6, -2, 2], [2, 2, 2], tokens=5, token_limit=20)
    fragile = robust_composite([2, 2, 2], [2, -4, -4], tokens=5, token_limit=20)
    complex_ = robust_composite([2, 2, 2], [2, 2, 2], tokens=20, token_limit=20)
    assert base == pytest.approx(1 - .05 * .25)
    assert dispersed < base
    assert fragile < base
    assert complex_ < base


def test_all_seven_rewards_and_forward_top_decile_audit():
    row = {"single_ic": .01, "residual": .2,
           "stability": {"segment_ic": [.01, .02, .03]}, "complexity": {"tokens": 5}}
    scores = score_candidate(row, segment_net=[1, 2, 3], family_net=[0, 2, 3], regime_net=[-1, 2])
    assert tuple(scores) == METHODS
    assert scores["R2_time_median_ic"] == .02
    assert scores["R3_time_median_net"] == 2
    assert scores["R4_parameter_q25_net"] == 1
    report = audit_fold({"a": scores, "b": {**scores, "R3_time_median_net": -2}},
                        {"a": 3., "b": -3.})
    assert report["R3_time_median_net"]["spearman"] == pytest.approx(1)
    assert report["R3_time_median_net"]["top"] == ["a"]
    assert report["R3_time_median_net"]["top_minus_all_bp"] == 3


def test_stratified_audit_is_reproducible_and_covers_small_strata():
    rows = {f"f{i}": {"status": "ok" if i < 9 else "unavailable", "coverage": .8}
            for i in range(10)}
    first = stratified_audit(rows, rows, fraction=.15, seed=41)
    second = stratified_audit(rows, rows, fraction=.15, seed=41)
    assert first == second
    assert len(first) == 2  # one from each stratum
    assert stable_unit(41, "a") == stable_unit(41, "a")
    assert stable_unit(41, "a") != stable_unit(42, "a")


class RejectedTemporal:
    def __init__(self):
        self.full_calls = 0

    def evaluate(self, node, *, full=False):
        if not full:
            return {"reward": -.2, "status": "ok", "folds": []}
        self.full_calls += 1
        return {"reward": .4, "status": "ok", "components": {"n": 1.},
                "folds": [{"net_bp": 1.}, {"net_bp": 1.}]}

    def final_direction(self, node):
        return {"direction": 1}


def test_fast_rejection_audit_is_opt_in_and_deterministic():
    node = Grammar().parse_formula("Neg(ret1)")
    ordinary = NetConsensusScorer(RejectedTemporal(), seed=41, phase="p")
    assert not ordinary.evaluate(node)["net_evaluated"]
    audited = NetConsensusScorer(RejectedTemporal(), seed=41, phase="p", audit_fraction=1.)
    result = audited.evaluate(node)
    assert result["net_evaluated"] and result["fast_audit_sampled"]
    assert not result["fast_gate_passed"]
    assert audited.temporal.full_calls == 1
