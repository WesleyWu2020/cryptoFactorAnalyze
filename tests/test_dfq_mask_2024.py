"""Directed tests for the residual-length action mask (2024 study)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.grammar import Grammar, Kind, Node, Token
from Reinforcement_Learning.ppo import FormulaEnv, build_model, learn_rollout, random_rollout
from Reinforcement_Learning.research.dfq_mask_2024 import replay as R
from Reinforcement_Learning.research.dfq_mask_2024.env import MaskedFormulaEnv
from Reinforcement_Learning.research.dfq_mask_2024.residual import (
    IMPOSSIBLE, action_mask, after_push, can_finish, completion_cost, residual_mask,
    signatures_of, stack_kinds)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "Reinforcement_Learning" / "research" / "reward_diagnostic_2024" / "run_2024"


class TinyGrammar(Grammar):
    """Real ``mask``/``push`` logic over a vocabulary small enough to enumerate."""

    def __init__(self, max_tokens=5, window_copies=2):
        self.max_tokens = max_tokens
        self.feature_set = "legacy"
        self.feature_names = ("a", "b")
        P, W = Kind.PANEL, Kind.WINDOW
        specs = {"Add": (P, P), "Sub": (P, P), "VwapReversal": (P, P, P, P), "Abs": (P,),
                 "Lag": (P, W), "TsMean": (P, W), "TsCorr": (P, P, W)}
        self.actions = (
            Token("SEP", Kind.CONTROL, "SEP"),
            *(Token(name, P, name) for name in self.feature_names),
            *(Token(f"{w}@{i + 1}", W, w) for w in (5,) for i in range(window_copies)),
            *(Token(name, Kind.OPERATOR, name) for name in specs),
        )
        self.pad_id = len(self.actions)
        self.beg_id = self.pad_id + 1
        self.action_ids = {token.text: i for i, token in enumerate(self.actions)}
        self.signatures = tuple(specs.get(token.text, ()) if token.kind == Kind.OPERATOR else ()
                                for token in self.actions)


class StubPool:
    """Accepts every complete formula; enough to exercise the environment."""

    def propose(self, node):
        return {"reason": "accepted", "reward": 0.0, "formula": node.formula()}


def complete(grammar, stack) -> bool:
    return len(stack) == 1 and isinstance(stack[0], Node)


def producible(grammar, mode, max_tokens):
    """Every formula the environment can emit under one mask mode."""
    out = {}

    def dfs(stack, steps):
        mask = action_mask(grammar, stack, steps, mode)
        for action in np.flatnonzero(mask):
            if action == 0:
                if complete(grammar, stack):
                    out.setdefault(stack[0].formula(), steps + 1)
                continue
            following = list(stack)
            grammar.push(following, action)
            if steps + 1 == max_tokens:
                if complete(grammar, following):
                    out.setdefault(following[0].formula(), steps + 1)
                continue
            dfs(following, steps + 1)

    dfs([], 0)
    return out


def reachable_states(grammar, limit):
    seen = {()}
    frontier = [([], 0, ())]
    states = set()
    while frontier:
        next_frontier = []
        for stack, steps, kinds in frontier:
            states.add(kinds)
            if steps >= limit:
                continue
            for action in np.flatnonzero(grammar.mask(stack)):
                if action == 0:
                    continue
                following = list(stack)
                grammar.push(following, action)
                key = stack_kinds(following)
                if key not in seen:
                    seen.add(key)
                    next_frontier.append((following, steps + 1, key))
        frontier = next_frontier
    return sorted(states, key=lambda s: (len(s), s))


def exists_termination(grammar, kinds, remaining, memo=None):
    """Independent brute force: can this typed stack still end legally?"""
    memo = {} if memo is None else memo
    key = (kinds, remaining)
    if key in memo:
        return memo[key]
    if not kinds:
        # the only move is a panel token; one token left already ends the episode
        memo[key] = remaining >= 1
    elif len(kinds) == 1 and kinds[0] == "P":
        memo[key] = True
    elif remaining == 0:
        memo[key] = False
    else:
        answer = False
        for signature in signatures_of(grammar):
            if not signature:
                continue
            size = len(signature)
            if size <= len(kinds) and tuple(kinds[-size:]) == signature:
                following = tuple(kinds[:-size]) + ("P",)
            elif size >= 2 and signature[-1] == "W" and size - 1 <= len(kinds) \
                    and tuple(kinds[-(size - 1):]) == signature[:-1]:
                following = tuple(kinds[:len(kinds) - (size - 1)]) + ("P",)
            else:
                continue
            if exists_termination(grammar, following, remaining - 1, memo):
                answer = True
                break
        memo[key] = answer
    return memo[key]


def test_archived_environment_source_is_unchanged():
    """The mask must not move the recorded code fingerprint of archived runs."""
    registered = json.loads((ARCHIVE / "registered.json").read_text())
    expected = registered["sources"]["Reinforcement_Learning/ppo.py"]
    actual = hashlib.file_digest((ROOT / "Reinforcement_Learning" / "ppo.py").open("rb"),
                                 "sha256").hexdigest()
    assert actual == expected


def test_legacy_mode_is_the_parent_behaviour():
    grammar = Grammar(20, 10)
    plain = FormulaEnv(grammar, StubPool())
    masked = MaskedFormulaEnv(grammar, StubPool(), mask_mode="legacy")
    plain.reset()
    masked.reset()
    rng = np.random.default_rng(0)
    for _ in range(400):
        np.testing.assert_array_equal(masked.action_masks(), plain.action_masks())
        action = int(rng.choice(np.flatnonzero(plain.action_masks())))
        plain.step(action)
        masked.step(action)
        if plain.ended:
            plain.reset()
            masked.reset()


def test_completion_cost_matches_bruteforce_bfs():
    grammar = TinyGrammar(max_tokens=5)
    for state in reachable_states(grammar, 5):
        # BFS over the same transition system, independent of the Dijkstra helper
        distance = {tuple(state): 0}
        queue = [tuple(state)]
        if not state:
            distance[("P",)] = 1          # the empty stack must first take a panel
        while queue:
            current = queue.pop(0)
            if len(current) == 1 and current[0] == "P":
                break
            for signature in signatures_of(grammar):
                if not signature:
                    continue
                size = len(signature)
                if size <= len(current) and tuple(current[-size:]) == signature:
                    following = tuple(current[:-size]) + ("P",)
                elif size >= 2 and signature[-1] == "W" and size - 1 <= len(current) \
                        and tuple(current[-(size - 1):]) == signature[:-1]:
                    following = tuple(current[:len(current) - (size - 1)]) + ("P",)
                else:
                    continue
                if following not in distance:
                    distance[following] = distance[current] + 1
                    queue.append(following)
        expected = distance.get(("P",), IMPOSSIBLE)
        assert completion_cost(grammar, state) == expected, state


def test_can_finish_matches_exhaustive_termination():
    grammar = TinyGrammar(max_tokens=5)
    for state in reachable_states(grammar, 5):
        for remaining in range(0, 7):
            assert can_finish(grammar, state, remaining) == exists_termination(
                grammar, tuple(state), remaining), (state, remaining)


@pytest.mark.parametrize("max_tokens", [3, 4, 5])
def test_exhaustive_formula_sets_are_identical(max_tokens):
    grammar = TinyGrammar(max_tokens=max_tokens)
    legacy = producible(grammar, "legacy", max_tokens)
    residual = producible(grammar, "residual", max_tokens)
    assert set(legacy) == set(residual)
    assert legacy  # the vocabulary really does produce formulas at this budget


def test_exhaustive_set_covers_the_required_shapes():
    """Multi-argument operators, windows, exact fit, early SEP, repeated windows."""
    grammar = TinyGrammar(max_tokens=5)
    formulas = producible(grammar, "residual", 5)
    joined = " ".join(formulas)
    assert "VwapReversal" in joined          # 4-ary operator
    assert "TsCorr" in joined                # panel/panel/window operator
    assert "Lag" in joined                   # window argument
    assert "a" in formulas                   # early SEP on a bare feature (2 tokens)
    # exact fit: a formula that ends on the last token without SEP
    assert any(length == 5 for length in formulas.values())
    # repeated window tokens are illegal under both masks
    stack = [Node("a")]
    grammar.push(stack, grammar.action_ids["5@1"])
    assert not grammar.mask(stack)[grammar.action_ids["5@2"]]
    assert not action_mask(grammar, stack, 2, "residual")[grammar.action_ids["5@2"]]


def test_window_copies_are_masked_together():
    for grammar in (TinyGrammar(max_tokens=5), Grammar(20, 10)):
        windows = [i for i, token in enumerate(grammar.actions) if token.kind == Kind.WINDOW]
        rng = np.random.default_rng(3)
        for _ in range(30):
            stack = []
            steps = 0
            while steps < grammar.max_tokens - 1:
                mask = action_mask(grammar, stack, steps, "residual")
                options = np.flatnonzero(mask)
                if not len(options):
                    break
                action = int(rng.choice(options))
                if action == 0:
                    break
                grammar.push(stack, action)
                steps += 1
            mask = action_mask(grammar, stack, steps, "residual")
            values = {}
            for index in windows:
                token = grammar.actions[index]
                values.setdefault(token.value, set()).add(bool(mask[index]))
            assert all(len(flags) == 1 for flags in values.values()), values


def test_exact_budget_completion_is_kept():
    grammar = Grammar(20, 10)
    stack = [Node("close"), Node("high")]
    mask = residual_mask(grammar, stack, 19)          # one token left, two panels
    kept = {grammar.actions[i].text for i in np.flatnonzero(mask)}
    assert kept == {"Add", "Sub", "Mul", "Div"}
    assert can_finish(grammar, ("P", "P"), 1)


def test_early_sep_is_preserved():
    grammar = Grammar(20, 10)
    stack = [Node("close")]
    assert residual_mask(grammar, stack, 1)[0], "an already-complete stack keeps its SEP"
    assert can_finish(grammar, ("P",), 1)
    # with a single token left, a feature push would leave two panels and no budget
    assert not residual_mask(grammar, stack, 19)[grammar.action_ids["high"]]
    # with a comfortable budget the same push is legal
    assert residual_mask(grammar, stack, 1)[grammar.action_ids["high"]]


def test_residual_mask_is_a_subset_of_the_legacy_mask():
    grammar = Grammar(20, 10)
    rng = np.random.default_rng(11)
    for _ in range(200):
        stack = []
        steps = 0
        while steps < grammar.max_tokens:
            legacy = grammar.mask(stack)
            new = action_mask(grammar, stack, steps, "residual")
            assert not np.any(new & ~legacy)
            assert new.any(), (steps, stack_kinds(stack))
            action = int(rng.choice(np.flatnonzero(new)))
            if action == 0:
                break
            grammar.push(stack, action)
            steps += 1


def test_formal_grammar_episodes_are_always_complete():
    grammar = Grammar(20, 10)
    events = []
    env = MaskedFormulaEnv(grammar, StubPool(), emit=events.append, mask_mode="residual")
    rng = np.random.default_rng(5)
    random_rollout(env, rng, 4096)
    assert env.token_steps == 4096
    assert len(events) > 100
    assert all(event["formula"] is not None for event in events)
    assert {event["end"] for event in events} <= {"sep", "length"}
    assert max(len(event["action_ids"]) for event in events) <= grammar.max_tokens


def test_ppo_and_random_search_share_the_mask():
    grammar = Grammar(20, 10)
    config = {"steps": 64, "torch_threads": 1,
              "ppo": {"n_steps": 64, "n_epochs": 1, "batch_size": 32},
              "transformer": {"layers": 1, "d_model": 16, "heads": 2, "ffn": 32, "dropout": 0.0}}
    events = []
    env = MaskedFormulaEnv(grammar, StubPool(), emit=events.append, mask_mode="residual")
    model = build_model(env, config, seed=41)
    learn_rollout(model, 64, 32)
    assert events and all(event["formula"] is not None for event in events)
    random_events = []
    env2 = MaskedFormulaEnv(grammar, StubPool(), emit=random_events.append, mask_mode="residual")
    random_rollout(env2, np.random.default_rng(41), 512)
    assert random_events and all(event["formula"] is not None for event in random_events)


def test_archived_episodes_replay_exactly():
    grammar = Grammar(20, 10)
    path = ARCHIVE / "Q3" / "dfq_41" / "candidates.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    dead = 0
    for event in events:
        item = R.replay(grammar, event["action_ids"])
        assert item.replayed_end == event["end"]
        assert item.replayed_formula == event.get("formula")
        if item.first_dead_step is not None:
            dead += 1
            assert item.feasible_at_decision >= 1
    assert dead > 0


def test_archived_dead_ends_all_had_a_way_out():
    path = ROOT / "Reinforcement_Learning" / "research" / "dfq_mask_2024" / "out" / "deadend_totals.json"
    if not path.exists():
        pytest.skip("run the replay first")
    totals = json.loads(path.read_text())
    assert totals["exact_replay"] == totals["episodes"]
    assert totals["dead_end_episodes"] > 0
    assert totals["dead_with_feasible_alternative"] == totals["dead_end_episodes"]


def test_bootstrap_matches_the_frozen_estimator():
    from Reinforcement_Learning.mining.inference import interval as frozen_interval

    from Reinforcement_Learning.research.dfq_mask_2024.bootstrap import index_matrix, interval

    rng = np.random.default_rng(7)
    series = pd.Series(rng.normal(size=120), index=pd.date_range("2024-07-01", periods=120, name="date"))
    indexes = index_matrix(len(series))
    low, high = interval(series.to_numpy(), indexes)
    expected = frozen_interval(series, block=7, draws=2000, seed=20261203)
    assert (low, high) == pytest.approx(expected, rel=0, abs=1e-15)


def test_seed_signal_matches_the_archived_overlay():
    """The 90/10 mixture must be the archived ``preflight.overlay`` with one slot."""
    from Reinforcement_Learning.pool import normalize
    from Reinforcement_Learning.research.dfq_mask_2024.quality import seed_signal
    from Reinforcement_Learning.research.fixed_initial_overlay.preflight import overlay

    grammar = TinyGrammar(max_tokens=5)
    dates = pd.date_range("2024-01-01", periods=12, name="date")
    symbols = list("ABCDEFGH")
    rng = np.random.default_rng(3)
    eligible = pd.DataFrame(True, index=dates, columns=symbols)
    eligible.loc[:, "H"] = False
    panels = {name: pd.DataFrame(rng.normal(size=(12, 8)), index=dates, columns=symbols)
              for name in ("a", "b")}

    class FakeEvaluator:
        def __init__(self):
            self.eligible = eligible

        def __call__(self, node):
            # only the mixture arithmetic is under test here; any consistent
            # panel works, so operator nodes map onto their first feature
            return panels["a"] if node.name == "a" else panels["b"]

    class FakeStage:
        def __init__(self):
            self.eligible = eligible
            self.evaluator = FakeEvaluator()

    base_frame = pd.DataFrame(rng.normal(size=(12, 8)), index=dates, columns=symbols).where(eligible)
    base = normalize(base_frame.to_numpy(), eligible.to_numpy(), fill=True)
    members = [{"formula": "a", "rpn": ["a"], "ast": {"name": "a", "args": []}, "weight": 0.7},
               {"formula": "TsMean(b, 5)", "rpn": ["b", 5, "TsMean"],
                "ast": {"name": "TsMean", "args": [{"name": "b", "args": []}, 5]}, "weight": -0.4}]
    nodes = [(grammar.parse_formula(m["formula"]), m["weight"]) for m in members]
    plan = {"search": {"seeds": [0]},
            "signal": {"new_mix": 0.10, "overlay_min_raw_union_names": 3}}
    expected, _ = overlay(pd.DataFrame(base, index=dates, columns=symbols), [nodes],
                          FakeEvaluator(), plan)
    actual = seed_signal(FakeStage(), grammar, base, members, set())
    np.testing.assert_allclose(actual, expected.to_numpy(), rtol=0, atol=1e-12)
