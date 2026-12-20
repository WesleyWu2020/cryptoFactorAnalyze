"""Reconstructed regressions for the deleted ``Reinforcement_Learning/research/`` tests.

Provenance
    ``Reinforcement_Learning/research/`` was removed on 2026-12-08 20:48, and the
    whole ``Reinforcement_Learning/`` tree is untracked (``git status`` reports
    ``?? Reinforcement_Learning/``), so there is no git history and no archive to
    restore from. ``tests/test_dfq_mask_2024.py``, ``test_dfq_mining_upgrade.py``
    and ``test_dfq_mining_r2.py`` therefore still fail at import, and this file
    replaces the parts of their contract that the *surviving* code can actually
    be held to.

What is re-established here (against live code, not the deleted modules)
    1. the budget mask is exactly "this action leaves a completable expression",
       checked by a concrete depth-first search rather than the kind-BFS the
       implementation uses;
    2. every masked episode terminates in a complete formula — the property the
       old mask test asserted for ``max_tokens`` up to 8;
    3. dropping the ten window copies does not change any formula's AST;
    4. the block bootstrap interval and the centred White reality check behave as
       the mining tests asserted (known effect detected, noise not).

What cannot be re-verified, and is recorded as such in the round's report
    * the archived-episode replays (``research/dfq_mask_2024.replay``) and their
      assertion that 1,187 archived formulas terminate exactly;
    * the hidden-target-shift and subtree-stream studies, whose worlds, gates and
      scoring modules are gone;
    * the 5-minute feature engineering tests (``research.dfq_mining_2026_r2``);
    * ``tests/test_delisting_settlement.py``'s nine assertions, which import
      ``research.holding_period_pair_2025``; the live settlement hook they
      exercised is covered by ``tests/test_backtest_execution_policy.py``.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_v2.grammar2 import BoundedGrammar
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.mining.inference import interval, white_reality_check


def _walk(grammar, tokens, rng, count=120):
    """A bounded random sample of concrete stacks reachable in <= ``tokens`` pushes."""
    out = []
    while len(out) < count:
        stack: list = []
        for _ in range(tokens):
            mask = grammar.mask(stack)
            choices = [int(a) for a in np.flatnonzero(mask) if int(a) != 0]
            if not choices:
                break
            grammar.push(stack, int(rng.choice(choices)))
            out.append(list(stack))
    return out


def _can_complete(grammar, stack, remaining, memo=None) -> bool:
    """Concrete DFS: can ``stack`` reach a complete expression in <= remaining tokens?"""
    if grammar.is_complete(stack):
        return True
    if remaining <= 0:
        return False
    key = (tuple(np.asarray(stack, dtype=object).tolist()) if False else tuple(id(x) for x in stack), remaining)
    if memo is not None and key in memo:
        return memo[key]
    result = False
    for action in np.flatnonzero(grammar.mask(stack)):
        if action == 0:
            continue
        moved = list(stack)
        try:
            grammar.push(moved, int(action))
        except (IndexError, ValueError):
            continue
        if _can_complete(grammar, moved, remaining - 1, memo):
            result = True
            break
    if memo is not None:
        memo[key] = result
    return result


@pytest.mark.parametrize("max_tokens", [4, 5])
def test_budget_mask_matches_concrete_dfs(max_tokens):
    grammar = BoundedGrammar(max_tokens=max_tokens, window_copies=1)
    rng = np.random.default_rng(max_tokens)
    memo: dict = {}
    checked = 0
    for stack in _walk(grammar, max_tokens, rng, count=40):
        remaining = max_tokens - len(stack)
        if remaining <= 0:
            continue
        mask = grammar.budget_mask(stack, remaining)
        for action in np.flatnonzero(grammar.mask(stack)):
            if action == 0:
                continue
            moved = list(stack)
            grammar.push(moved, int(action))
            expected = _can_complete(grammar, moved, remaining - 1, memo)
            assert bool(mask[action]) == expected, (stack, action, remaining)
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("max_tokens", [4, 5, 6, 8])
def test_every_masked_episode_ends_complete(max_tokens):
    """Drive the real environment and assert the masked path never dies on length."""
    from Reinforcement_Learning.dfq_v2.env2 import BudgetEnv

    class _Pool:
        def propose(self, node, seed_name=None):
            return {"reward": 0.0, "reason": "accepted", "formula": node.formula()}

    grammar = BoundedGrammar(max_tokens=max_tokens, window_copies=1)
    rng = np.random.default_rng(max_tokens)
    for _ in range(25):
        env = BudgetEnv(grammar, _Pool())
        env.reset()
        done = False
        while not done:
            mask = env.action_masks()
            assert mask.any(), "the mask stranded the episode"
            _, _, done, _, info = env.step(int(rng.choice(np.flatnonzero(mask))))
        # The two legal terminations: SEP on a complete stack, or the completing
        # token landing exactly on the budget. Both must leave a complete stack.
        assert info["end"] in {"sep", "length"}, info
        assert grammar.is_complete(env.stack), info
        assert info.get("reason") != "length_incomplete", info


def test_early_sep_is_still_allowed():
    grammar = BoundedGrammar(max_tokens=6, window_copies=1)
    stack = [grammar.parse_formula("close")]
    mask = grammar.budget_mask(stack, remaining=5)
    assert mask[0], "SEP must never be filtered on a complete stack"


def test_window_copies_change_nothing_about_formulas():
    loose = Grammar(max_tokens=20, window_copies=10)
    tight = Grammar(max_tokens=20, window_copies=1)
    formulas = ["TsMean(Log(close), 20)", "TsStd(ret1, 20)", "Lag(TsSum(volume, 5), 40)"]
    for formula in formulas:
        assert loose.parse_formula(formula).record() == tight.parse_formula(formula).record()
        assert loose.parse_formula(formula).formula() == tight.parse_formula(formula).formula()


def test_interval_brackets_the_mean_and_collapses_on_a_constant():
    rng = np.random.default_rng(3)
    index = pd.date_range("2025-01-01", periods=300)
    values = pd.Series(rng.normal(loc=0.001, scale=0.01, size=300), index=index)
    low, high = interval(values, block=5, draws=2000, seed=11)
    assert low < values.mean() < high
    flat = pd.Series(np.full(300, 0.002), index=index)
    low, high = interval(flat, block=5, draws=500, seed=11)
    assert low == pytest.approx(0.002) and high == pytest.approx(0.002)


def test_reality_check_detects_a_known_effect_and_not_noise():
    rng = np.random.default_rng(5)
    noise = pd.DataFrame(rng.normal(size=(250, 4)) * 0.01)
    quiet = white_reality_check(noise, block=10, draws=500, seed=7)
    assert quiet["p_value"] > 0.05

    planted = noise.copy()
    planted[0] = noise[0].to_numpy() + 0.01
    loud = white_reality_check(planted, block=10, draws=500, seed=7)
    assert loud["p_value"] < 0.01
    assert loud["statistic"] > quiet["statistic"]
