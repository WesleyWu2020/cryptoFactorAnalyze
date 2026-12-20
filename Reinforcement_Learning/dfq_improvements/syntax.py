"""Equal-token comparison with a no-market sampler and label-free target checks."""
from collections import Counter
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
from sb3_contrib.common.maskable.utils import get_action_masks

from factor_common.grouping import target_weights
from Reinforcement_Learning.grammar import Grammar, Kind, Node
from Reinforcement_Learning.ppo import FormulaEnv, random_rollout

from . import protocol as p


class CapturePool:
    def __init__(self):
        self.nodes = []

    def propose(self, node):
        self.nodes.append(node)
        return {"formula": node.formula(), "reason": "complete", "reward": 0.0}


def canonical(node):
    args = tuple(canonical(arg) if isinstance(arg, Node) else arg for arg in node.args)
    if node.name in {"Add", "Mul"}:
        args = tuple(sorted(args, key=Node.formula))
    return Node(node.name, args)


def exhaustive():
    legacy = Grammar(max_tokens=6)
    bounded = Grammar(max_tokens=6, completion_mask=True)
    mapping = {}
    for action, (token, signature) in enumerate(zip(legacy.actions, legacy.signatures)):
        mapping.setdefault((token.kind, signature), []).append(action)
    representatives = [same[0] for same in mapping.values()]
    checked = 0
    reached = Counter()

    def visit(stack, used):
        nonlocal checked
        mask = legacy.mask(stack)
        if used == legacy.max_tokens:
            return legacy.is_complete(stack)
        expected = np.zeros_like(mask)
        for choices in mapping.values():
            action = choices[0]
            if not mask[action]:
                continue
            if action == 0:
                expected[choices] = True
                continue
            moved = stack.copy()
            legacy.push(moved, action)
            feasible = visit(moved, used + 1)
            expected[choices] = feasible
            if feasible and legacy.is_complete(moved):
                reached[moved[0].name] += 1
        actual = bounded.mask(stack, remaining=bounded.max_tokens - used)
        np.testing.assert_array_equal(actual, expected)
        checked += 1
        return bool(expected[representatives].any())

    assert visit([], 0)
    # Each type representative covers every action with the same signature.
    for name in ("Lag", "Add", "VwapReversal", "TsCorr"):
        assert reached[name], name
    env = FormulaEnv(Grammar(max_tokens=2, completion_mask=True), CapturePool())
    env.reset()
    assert env.step(env.grammar.action_ids["close"])[2] is False
    mask = get_action_masks(env)
    assert mask[0] and mask[env.grammar.action_ids["Neg"]]
    assert not mask[env.grammar.action_ids["open"]] and not mask[env.grammar.action_ids["5@1"]]
    assert env.step(env.grammar.action_ids["Neg"])[4]["end"] == "length"
    env.reset()
    env.step(env.grammar.action_ids["close"])
    assert env.step(0)[4]["end"] == "sep"
    return {"prefixes_exhaustively_checked": checked, "completed_type_representatives": reached,
            "explicit_sep_and_at_limit": True, "maskable_ppo_consumer": True}


def replay():
    source = p.OUT.parent / "dfq_verify_a2_2026_12_13"
    result = {}
    for arm in ("dfq_41", "random_41"):
        env = FormulaEnv(Grammar(), CapturePool())
        steps, completed = 0, 0
        for line in (source / arm / "candidates.jsonl").read_text().splitlines():
            row = json.loads(line)
            env.reset()
            for action in row["action_ids"]:
                _, _, done, _, event = env.step(action)
                steps += 1
            assert done and event["end"] == row["end"] and event["formula"] == row["formula"]
            assert event["token_step"] == row["token_step"]
            completed += 1
        result[arm] = {"attempts_replayed": completed, "steps_replayed": steps}
    return result


def sample(grammar, seed, steps, *, match_window_frequency=False):
    pool, events = CapturePool(), []
    env = FormulaEnv(grammar, pool, events.append)
    rng = np.random.default_rng(seed)
    start = perf_counter()
    if match_window_frequency:
        env.reset()
        weights = np.array([10 if token.kind == Kind.WINDOW else 1 for token in grammar.actions])
        for _ in range(steps):
            actions = np.flatnonzero(env.action_masks())
            probs = weights[actions] / weights[actions].sum()
            if env.step(int(rng.choice(actions, p=probs)))[2]:
                env.reset()
    else:
        random_rollout(env, rng, steps)
    elapsed = perf_counter() - start
    tail = len(env.tokens) - 1
    assert env.token_steps == steps and sum(len(x["action_ids"]) for x in events) + tail == steps
    return pool.nodes, events, tail, elapsed


def target_signature(target):
    rows = np.asarray(target, dtype=float)
    rounded = np.round(rows, 12)
    rounded[rounded == 0] = 0.0
    return sha256(rounded.tobytes()).hexdigest()


def market_targets(stage, node, dates, prof):
    values = stage.evaluator(node).loc[dates[0]:dates[-1]]
    return target_weights(values, prof)["long_short"].loc[dates]


def run(out):
    tests = exhaustive()
    historical = replay()
    rows, nodes_by_arm = {}, {}
    for name, bounded, copies, matched in (
            ("legacy", False, 10, False), ("bounded", True, 10, False),
            ("compressed", True, 1, False), ("compressed_matched", True, 1, True)):
        grammar = Grammar(window_copies=copies, completion_mask=bounded)
        rows[name], nodes_by_arm[name] = [], []
        for seed in p.SEEDS:
            nodes, events, tail, elapsed = sample(grammar, seed, p.STEPS, match_window_frequency=matched)
            if bounded:
                assert len(nodes) == len(events)
            nodes_by_arm[name].extend(nodes)
            rows[name].append({
                "seed": seed, "steps": p.STEPS, "terminal": len(events), "complete": len(nodes),
                "length_incomplete": len(events) - len(nodes), "tail_steps": tail, "elapsed_seconds": elapsed,
                "vocab_size": len(grammar.actions), "empty_masks": 0, "illegal_actions": 0,
                "single_feature": sum(not node.args for node in nodes),
                "repeated_unary": sum(node.repeats_unary() for node in nodes),
                "unique_structures": len({canonical(node) for node in nodes}),
                "length_histogram": Counter(len(node.rpn()) for node in nodes),
            })
    p.dump(out / "syntax.json", {"tests": tests, "legacy_replay": historical, "by_arm": rows,
                                 "unique_across_seeds": {name: len({canonical(x) for x in nodes})
                                                         for name, nodes in nodes_by_arm.items()}})
    stage = p.stage(p.SYNTAX_WINDOW[1])
    assert stage.labels is None
    dates = p.grid(stage.open.index, *p.SYNTAX_WINDOW)
    prof = p.profile()
    measured = {}
    for name, nodes in nodes_by_arm.items():
        stage.evaluator.cache.clear()
        start = perf_counter()
        unique = {canonical(node): node for node in nodes}
        reasons, signatures = Counter(), set()
        for node in unique.values():
            target = market_targets(stage, node, dates, prof)
            valid = int(target.notna().any(axis=1).sum())
            active = int(target.abs().sum(axis=1).gt(1e-12).sum())
            if valid == 0:
                reasons["insufficient_all_dates"] += 1
            elif active == 0:
                reasons["all_flat_after_ties"] += 1
            elif active < len(dates) * p.MIN_COVERAGE:
                reasons["low_active_date_coverage"] += 1
            else:
                signatures.add(target_signature(target))
        evaluation_seconds = perf_counter() - start
        total_seconds = evaluation_seconds + sum(row["elapsed_seconds"] for row in rows[name])
        measured[name] = {"structures": len(unique), "rejects": reasons,
                          "unique_active_signed_targets": len(signatures),
                          "holdings_check_seconds": evaluation_seconds,
                          "unique_targets_per_hour_generation_and_grouping": len(signatures) * 3600 / total_seconds}
    p.dump(out / "syntax_market.json", {"window": p.SYNTAX_WINDOW, "rebalance_dates": len(dates),
                                         "minimum_active_share": p.MIN_COVERAGE, "arms": measured})
    return measured
