import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements.robust_gate import (
    benjamini_hochberg,
    bootstrap_delta,
    structure_signature,
)
from Reinforcement_Learning.dfq_v3.pool3 import ResidualPool
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.market import INITIAL_FORMULAS
from Reinforcement_Learning.pool import Pool


def synthetic_panels():
    rng = np.random.default_rng(22)
    index = pd.date_range("2024-02-01", periods=60)
    columns = [f"asset_{number}" for number in range(13)]
    labels = pd.DataFrame(rng.normal(size=(len(index), len(columns))), index=index, columns=columns)
    eligible = labels.notna()
    panels = {name: pd.DataFrame(rng.normal(size=labels.shape), index=index, columns=columns)
              for name in ("open", "close", "high", "low", "quote_volume")}
    return labels, eligible, panels


@pytest.mark.parametrize("construction", ["refit", "anchor_zero"])
def test_capacity_eviction_never_removes_protected_initial_members(construction):
    labels, eligible, panels = synthetic_panels()
    grammar = Grammar()
    config = {"capacity": 3, "adam_steps": 2, "learning_rate": .01, "l1_scaled": .001,
              "correlation_limit": .99, "construction": construction, "protect_initial": True}
    pool = Pool(lambda node: panels[node.args[0].name], eligible, labels,
                np.arange(len(labels)), config, 40)
    first, second, third, fourth = [grammar.parse_formula(f"Abs({name})")
                                    for name in ("open", "close", "high", "low")]
    pool.propose(first, seed_name="first")
    pool.propose(second, seed_name="second")
    initial = {member["formula"]: member["weight"] for member in pool.freeze()}
    assert pool.propose(third)["reason"] == "accepted"
    event = pool.propose(fourth)
    assert event["reason"] in {"accepted_with_eviction", "candidate_evicted"}
    assert event["evicted_formula"] in {third.formula(), fourth.formula()}
    survivor = third if event["evicted_formula"] == fourth.formula() else fourth
    frozen = {member["formula"]: member["weight"] for member in pool.freeze()}
    assert set(frozen) == {first.formula(), second.formula(), survivor.formula()}
    if construction == "anchor_zero":
        assert frozen[first.formula()] == initial[first.formula()]
        assert frozen[second.formula()] == initial[second.formula()]


def test_complexity_rejection_and_structure_signature():
    grammar = Grammar(max_tokens=12)
    deep = grammar.parse_formula("Log(Abs(Neg(Rank(CsZ(close)))))")
    repeated = grammar.parse_formula("TsMean(TsStd(close, 5), 5)")
    assert deep.operator_depth() == 5
    assert repeated.repeats_window()
    assert structure_signature(grammar.parse_formula("TsMean(close, 5)")) == \
        structure_signature(grammar.parse_formula("TsMean(volume, 5)"))
    pool = ResidualPool.__new__(ResidualPool)
    pool.proposals = 0
    pool.combination_pearson_ic = None
    pool.initializing = False
    pool.config = {"max_candidate_tokens": 12, "max_operator_depth": 4,
                   "allow_repeated_windows": False}
    assert pool.propose(deep)["reason"] == "complexity_depth"
    assert pool.propose(repeated)["reason"] == "complexity_repeated_window"
    anchor = Grammar(max_tokens=13).parse_formula(INITIAL_FORMULAS["ppreversal"])
    assert len(anchor.rpn()) == 13
    assert pool.propose(anchor)["reason"] == "complexity_tokens"


def test_bootstrap_and_bh_are_deterministic():
    index = pd.date_range("2024-01-01", periods=120)
    series = pd.Series(np.sin(np.arange(120) / 7) * .01 + .02, index=index)
    left = bootstrap_delta(series, block=10, draws=500, seed=7)
    right = bootstrap_delta(series, block=10, draws=500, seed=7)
    assert left == right
    assert left["p_value"] < .05
    q, accepted = benjamini_hochberg([.001, .02, .2, 1.0], q_max=.1)
    assert accepted.tolist() == [True, True, False, False]
    assert np.all(np.diff(q[np.argsort([.001, .02, .2, 1.0])]) >= 0)
