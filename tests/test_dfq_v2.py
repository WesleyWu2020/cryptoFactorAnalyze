"""Regression tests for the DFQ v2 ablations (Registers A, B, C1, C2).

The fixtures are synthetic panels, so the suite is fast and does not need the
production H5. Everything asserted here is a property the ablations rely on:

* the budget mask is *exact* (it can never strand an episode and never blocks a
  completion), including window tokens, multi-ary operators and the last step;
* ``window_copies=1`` changes the action vocabulary but not canonical formula
  semantics;
* the control knobs reproduce the v1 pool bit-for-bit on a replayed sequence;
* anchored weighting cannot move an existing weight, and eviction still works;
* the delta reward is the paired incremental IC, and ``delta_relu`` clips it;
* ``white_reality_check`` centres each candidate under the null.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_v2 import grammar2, grammar2 as G
from Reinforcement_Learning.dfq_v2.env2 import BudgetEnv
from Reinforcement_Learning.dfq_v2.pool2 import IncrementalPool
from Reinforcement_Learning.dfq_v2.replay import episodes, nodes_from_events
from Reinforcement_Learning.grammar import Evaluator, FEATURES, Grammar
from Reinforcement_Learning.market import INITIAL_FORMULAS
from Reinforcement_Learning.mining.inference import white_reality_check
from Reinforcement_Learning.pool import Pool

DAYS = 150
SYMBOLS = tuple(f"C{i:02d}USDT" for i in range(14))
CONFIG = {"capacity": 200, "adam_steps": 32, "learning_rate": 0.01, "l1_scaled": 0.001,
          "correlation_limit": 0.99, "weight_mode": "refit_all", "reward_mode": "level",
          "construction": "refit", "anchor_scale": None}


def _context(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=DAYS, freq="D")
    close = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (DAYS, len(SYMBOLS))), axis=0)) * 100,
                         index=index, columns=SYMBOLS)
    noise = lambda scale=0.01: pd.DataFrame(  # noqa: E731
        close.to_numpy() * rng.normal(0, scale, close.shape), index=index, columns=SYMBOLS)
    volume = pd.DataFrame(np.abs(rng.normal(1e6, 2e5, close.shape)), index=index, columns=SYMBOLS)
    return {
        "open": close.shift(1).fillna(close.iloc[0]), "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": volume, "quote_volume": volume * close,
        "trade_count": pd.DataFrame(rng.integers(500, 5000, close.shape).astype(float),
                                    index=index, columns=SYMBOLS),
        "taker_buy_quote_volume": volume * close * 0.5,
        "funding": pd.DataFrame(rng.normal(0, 1e-4, close.shape), index=index, columns=SYMBOLS),
    }


def _panels(seed: int = 7):
    context = _context(seed)
    eligible = pd.DataFrame(True, index=context["close"].index, columns=SYMBOLS)
    labels = (context["close"].shift(-3) / context["close"] - 1).where(eligible)
    evaluator = Evaluator(context, eligible, features=FEATURES)
    sample = np.arange(DAYS)
    return context, eligible, labels, evaluator, sample


def _pool(kind="v2", **overrides):
    _, eligible, labels, evaluator, sample = _panels()
    config = {**CONFIG, **overrides}
    cls = IncrementalPool if kind == "v2" else Pool
    return cls(evaluator, eligible, labels, sample, config, 3)


def _initial_grammar() -> Grammar:
    return Grammar(20, 10)


# --------------------------------------------------------------- register C2

def test_min_extra_is_exact_for_windows_and_multi_ary():
    grammar = grammar2.make_grammar({"max_tokens": 20, "window_copies": 10})
    P, W = G.PANEL, G.WINDOW
    assert grammar.min_extra(()) == 1                       # a bare panel is complete
    assert grammar.min_extra((P,)) == 0
    assert grammar.min_extra((P, P)) == 1                   # one binary join
    assert grammar.min_extra((P, W)) == 1                   # any (P,W) operator
    assert grammar.min_extra((P, P, W)) == 1                # TsCorr pops three
    assert grammar.min_extra((P, P, P, P, W)) == 2          # (P,W) op, then VwapReversal
    assert grammar.min_extra((P,) * 4) == 1                 # VwapReversal takes four
    assert grammar.min_extra((P,) * 20) == 7                # 20 -> 17 -> ... -> 2 -> 1


def test_budget_mask_is_never_stranding():
    grammar = grammar2.make_grammar({"max_tokens": 20, "window_copies": 10})
    rng = np.random.default_rng(11)
    for _ in range(400):
        stack: list = []
        used = 0
        while used < grammar.max_tokens:
            remaining = grammar.max_tokens - used
            mask = grammar.budget_mask(stack, remaining)
            assert mask.any(), "mask must always offer a legal action"
            action = int(rng.choice(np.flatnonzero(mask)))
            if action == 0:
                assert grammar.is_complete(stack)
                break
            grammar.push(stack, action)
            used += 1
        else:
            assert grammar.is_complete(stack), "a full budget must still complete"


def test_budget_mask_forces_completion_on_the_last_token():
    grammar = grammar2.make_grammar({"max_tokens": 6, "window_copies": 10})
    stack = [grammar.parse_rpn(("BEG", "ret1", 20, "TsMean", "SEP"))]
    assert grammar.is_complete(stack)
    stack = [grammar.parse_rpn(("BEG", "ret1", "SEP")), grammar.parse_rpn(("BEG", "close", "SEP"))]
    mask = grammar.budget_mask(stack, 1)
    legal = [i for i in np.flatnonzero(mask) if i != 0]
    assert legal, "a join must remain available"
    for action in legal:
        probe = list(stack)
        grammar.push(probe, int(action))
        assert grammar.is_complete(probe)


def test_early_sep_stays_legal_when_the_stack_is_complete():
    grammar = grammar2.make_grammar({"max_tokens": 20, "window_copies": 10})
    stack = [grammar.parse_rpn(("BEG", "ret1", "SEP"))]
    mask = grammar.budget_mask(stack, 19)
    assert mask[0], "SEP must stay available so an episode can end early"


def test_budget_env_never_records_an_incomplete_episode():
    variant = {"completion_mask": True, "max_tokens": 20, "window_copies": 10}
    grammar = grammar2.make_grammar(variant)
    pool = _pool()
    for name, formula in INITIAL_FORMULAS.items():
        pool.propose(grammar.parse_formula(formula), seed_name=name)
    events: list[dict] = []
    env = BudgetEnv(grammar, pool, events.append)
    rng = np.random.default_rng(3)
    from Reinforcement_Learning.ppo import random_rollout

    random_rollout(env, rng, 1200)
    assert events
    # An episode may end on SEP or on the token ceiling; what must never happen
    # is a ceiling episode that did not reduce to a single panel.
    assert not any(event["reason"] == "length_incomplete" for event in events)
    for event in events:
        if event.get("end") == "length":
            assert event["formula"] is not None
        else:
            assert event.get("end") == "sep"


# --------------------------------------------------------------- register C1

def test_window_copies_one_keeps_canonical_semantics():
    wide = Grammar(20, 10)
    narrow = Grammar(20, 1)
    assert len(wide.actions) == 84 and len(narrow.actions) == 39
    assert narrow.action_ids.get("5@2") is None
    for formula in INITIAL_FORMULAS.values():
        assert wide.parse_formula(formula) == narrow.parse_formula(formula)
    probe = narrow.parse_rpn(("BEG", "ret1", 20, "TsMean", "SEP"))
    assert probe.formula() == "TsMean(ret1, 20)"


# ------------------------------------------------------------ registers A, B

def test_control_knobs_reproduce_the_v1_pool():
    v1, v2 = _pool("v1"), _pool("v2")
    grammar = _initial_grammar()
    nodes = [grammar.parse_formula(f) for f in INITIAL_FORMULAS.values()]
    nodes += [grammar.parse_formula(f) for f in
              ("Neg(ret1)", "TsStd(ret1, 20)", "Rank(TsMean(range_fraction, 10))",
               "TsCorr(ret1, taker_share, 20)", "Sub(TsMean(close, 5), TsMean(close, 20))")]
    left = [v1.propose(n) for n in nodes]
    right = [v2.propose(n) for n in nodes]
    assert [e["reason"] for e in left] == [e["reason"] for e in right]
    assert [e["reward"] for e in left] == [e["reward"] for e in right]
    assert v1.freeze() == v2.freeze()
    assert np.array_equal(v1.corr, v2.corr)
    assert v1.combination_pearson_ic == v2.combination_pearson_ic


def test_anchored_weighting_cannot_move_existing_weights():
    grammar = _initial_grammar()
    nodes = [grammar.parse_formula(f) for f in INITIAL_FORMULAS.values()]
    nodes += [grammar.parse_formula(f) for f in
              ("Neg(ret1)", "TsStd(ret1, 20)", "Rank(TsMean(range_fraction, 10))")]
    for mode, scale in (("anchor_fit", None), ("anchor_scale", 0.10)):
        pool = _pool(weight_mode=mode, anchor_scale=scale)
        pool.initializing = True
        for node in nodes[:5]:
            pool.propose(node)
        pool.initializing = False
        step0 = pool.weights.copy()
        for node in nodes[5:]:
            pool.propose(node)
        assert np.array_equal(pool.weights[:5], step0)
        assert np.isfinite(pool.weights).all()


def test_anchor_scale_magnitude_is_the_registered_fraction():
    pool = _pool(weight_mode="anchor_scale", anchor_scale=0.10)
    grammar = _initial_grammar()
    for formula in INITIAL_FORMULAS.values():
        pool.propose(grammar.parse_formula(formula))
    base = np.abs(pool.weights.copy()).mean()
    pool.propose(grammar.parse_formula("Neg(ret1)"))
    assert pool.weights[-1] == pytest.approx(-0.10 * base)


def test_capacity_still_evicts_and_reports_it():
    grammar = _initial_grammar()
    pool = _pool(capacity=3)
    events = [pool.propose(grammar.parse_formula(f), seed_name=n)
              for n, f in INITIAL_FORMULAS.items()]
    assert len(pool.members) == 3
    kinds = [e["reason"] for e in events]
    assert kinds[-1] in {"candidate_evicted", "accepted_with_eviction"}
    assert "evicted_formula" in events[-1]
    assert len(pool.weights) == len(pool.members) == 3
    assert pool.corr.shape == (3, 3)


def test_delta_reward_is_the_paired_increment():
    grammar = _initial_grammar()
    pool = _pool(reward_mode="delta")
    for formula in INITIAL_FORMULAS.values():
        pool.propose(grammar.parse_formula(formula))
    before = pool.combination_daily_ic.copy()
    event = pool.propose(grammar.parse_formula("Neg(ret1)"))
    if event["reason"] != "accepted":
        pytest.skip("probe was rejected; nothing to compare")
    after = pool.combination_daily_ic
    paired = np.isfinite(after) & np.isfinite(before)
    expected = float(np.mean(after[paired] - before[paired]))
    assert event["paired_delta_train_pearson_ic"] == pytest.approx(expected)
    assert event["reward"] == pytest.approx(expected)
    assert event["reward_basis"] == "delta"


def test_delta_relu_clips_only_the_negative_side():
    grammar = _initial_grammar()
    pool = _pool(reward_mode="delta_relu")
    for formula in INITIAL_FORMULAS.values():
        pool.propose(grammar.parse_formula(formula))
    event = pool.propose(grammar.parse_formula("Neg(ret1)"))
    if event["reason"] != "accepted":
        pytest.skip("probe was rejected; nothing to compare")
    delta = event["paired_delta_train_pearson_ic"]
    assert event["reward"] == pytest.approx(max(delta, 0.0))
    assert event["delta_combination_train_pearson_ic"] is not None


def test_level_reward_is_the_whole_pool_ic():
    grammar = _initial_grammar()
    pool = _pool(reward_mode="level")
    for formula in INITIAL_FORMULAS.values():
        pool.propose(grammar.parse_formula(formula))
    event = pool.propose(grammar.parse_formula("Neg(ret1)"))
    if event["reason"] != "accepted":
        pytest.skip("probe was rejected; nothing to compare")
    assert event["reward"] == event["combination_train_pearson_ic"]
    assert event["reward_basis"] == "level"


# --------------------------------------------------------------- replay/logs

def test_episode_token_accounting_sums_to_the_budget():
    events = [
        {"action_ids": [2, 3, 4, 0]},           # 4 tokens
        {"action_ids": [5] * 20, "reason": "length_incomplete"},
        {"action_ids": [6, 7, 0]},
        {"reason": "rejected_without_actions"},
    ]
    grammar = _initial_grammar()
    total = sum(cost for _, _, cost in episodes(events, grammar))
    assert total == 4 + 20 + 3
    nodes = nodes_from_events(events, grammar)
    assert nodes == [] or all(node is None or hasattr(node, "formula") for node in nodes)


def test_replay_reproduces_a_frozen_pool():
    grammar = _initial_grammar()
    pool = _pool()
    for formula in INITIAL_FORMULAS.values():
        pool.propose(grammar.parse_formula(formula))
    nodes = [grammar.parse_formula(f) for f in ("Neg(ret1)", "TsStd(ret1, 20)",
                                                "Rank(TsMean(range_fraction, 10))")]
    recorded = []
    for node in nodes:
        event = pool.propose(node)
        recorded.append(event)
    frozen = pool.freeze()
    fresh = _pool()
    for formula in INITIAL_FORMULAS.values():
        fresh.propose(grammar.parse_formula(formula))
    for node in nodes:
        fresh.propose(node)
    assert fresh.freeze() == frozen


# ------------------------------------------------------------ inference fix

def test_reality_check_centres_under_the_null():
    rng = np.random.default_rng(0)
    index = pd.date_range("2025-01-01", periods=250)
    noise = pd.DataFrame(rng.normal(0, 0.01, (250, 20)), index=index)
    result = white_reality_check(noise, draws=2000)
    # Under the null the bootstrap maximum must be centred on the selection
    # bias of the max, not on the observed maximum itself.
    assert result["centred"] is True
    assert result["null_mean"] < result["statistic"] + 1e-12
    assert result["p_value"] > 0.01


def test_reality_check_detects_a_known_positive_effect():
    rng = np.random.default_rng(1)
    index = pd.date_range("2025-01-01", periods=250)
    values = rng.normal(0, 0.01, (250, 20))
    values[:, 0] = 0.01 + rng.normal(0, 0.01, 250)
    daily = pd.DataFrame(values, index=index)
    result = white_reality_check(daily, draws=2000)
    assert result["statistic"] > 0.009
    assert result["p_value"] < 0.01


def test_uncentred_null_would_hide_the_effect():
    """The archived implementation resampled the raw series; that is the defect."""
    rng = np.random.default_rng(1)
    values = rng.normal(0, 0.01, (250, 20))
    values[:, 0] = 0.01 + rng.normal(0, 0.01, 250)
    statistic = float(values.mean(axis=0).max())
    block, draws = 10, 2000
    starts = np.random.default_rng(20261202).integers(0, 250 - block + 1,
                                                      size=(draws, int(np.ceil(250 / block))))
    indexes = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :250]
    null = np.nanmax(np.nanmean(values[indexes], axis=1), axis=1)
    p_old = float((np.sum(null >= statistic) + 1) / (len(null) + 1))
    assert p_old > 0.05, "the uncentred null is centred on the observed maximum"


# ---------------------------------------------------------------- corpus

def test_every_registered_variant_is_verifiable():
    from pathlib import Path

    from Reinforcement_Learning.dfq_v2 import variants

    configs = Path(__file__).resolve().parents[1] / "Reinforcement_Learning" / "dfq_v2" / "configs"
    names = sorted(p.name for p in configs.glob("*.json") if p.name != "base.json")
    assert names
    for name in names:
        variant = variants.load(configs / name)
        variants.verify(variant)
        assert variant["label_days"] == variant["rebalance_days"] == 3
        assert variant["steps"] == 4096 and variant["seeds"] == [41, 42, 43, 44, 45]
        knobs = variants.knob_summary(variant)
        assert knobs["changed_count"] == (0 if name.startswith("control") else knobs["changed_count"])
