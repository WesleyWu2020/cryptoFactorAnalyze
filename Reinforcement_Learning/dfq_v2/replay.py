"""Replay a recorded action sequence into any pool, and re-weight a frozen pool.

Two uses:

* **equivalence** — feeding the archived v1 action sequence into
  ``IncrementalPool`` with the v1 knobs must reproduce the v1 pool exactly.
  That is the regression test that keeps the control arm honest.
* **weight-scheme replay** — the same ordered candidate sequence, the same
  admission decisions, only the weighting rule changed (A's requirement:
  "用同一批有序候选做旧权重方案与新权重方案的逐项对照").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..grammar import Grammar
from ..market import validation_pearson
from .pool2 import IncrementalPool


def load_events(path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def episodes(events, grammar: Grammar):
    """Yield ``(event, node_or_None, tokens_spent)`` for every recorded episode."""
    for event in events:
        ids = event.get("action_ids")
        if not ids:
            continue
        stack: list = []
        ok = True
        for action in ids:
            try:
                grammar.push(stack, int(action))
            except (IndexError, TypeError, ValueError):
                ok = False
                break
        node = stack[0] if ok and grammar.is_complete(stack) else None
        # ``action_ids`` is ``tokens[1:]``: it already contains the closing
        # SEP (or the length-cap token), so its length is the token cost.
        yield event, node, len(ids)


def nodes_from_events(events, grammar: Grammar, *, complete_only: bool = True):
    """Parse recorded ``action_ids`` back into the node the environment proposed."""
    nodes = []
    for event, node, _ in episodes(events, grammar):
        if node is None:
            if complete_only:
                continue
            nodes.append(None)
        else:
            nodes.append(node)
    return nodes


def replay_into(pool, nodes) -> list[dict]:
    return [pool.propose(node) for node in nodes]


def scheme_weights(members: list[dict], scheme: str, *, base_names, base_weight: dict,
                   scale: float = 0.10) -> list[dict]:
    """Re-weight a frozen member list without touching any formula.

    ``C``   the stored Adam weights (what v1 shipped).
    ``K``   initial five as stored, new members only when their stored weight > 0.
    ``Se``  every member at sign(w) * 1 (learned direction, equal magnitude).
    ``As``  initial five at step-0 weights, each new member at ``scale`` of the
            mean |base weight| with the sign of its stored weight.
    ``anchor_fit`` keeps whatever the replay itself produced (identity).
    """
    if scheme in {"C", "anchor_fit"}:
        return [dict(m) for m in members]
    if scheme == "K":
        kept = []
        for member in members:
            if member["name"] in base_names:
                kept.append(dict(member))
            elif member["weight"] > 0:
                kept.append(dict(member))
        return kept
    if scheme == "Se":
        return [{**m, "weight": 1.0 if m["weight"] >= 0 else -1.0} for m in members]
    if scheme == "As":
        magnitude = scale * float(np.mean([abs(v) for v in base_weight.values()]))
        out = []
        for member in members:
            if member["name"] in base_names:
                out.append({**member, "weight": base_weight[member["name"]]})
            else:
                out.append({**member, "weight": magnitude if member["weight"] >= 0 else -magnitude})
        return out
    raise ValueError(f"unknown weight scheme {scheme!r}")


def ensemble_ic(stage, grammar, members: list[dict]) -> float | None:
    return validation_pearson(stage.values([members], grammar), stage)


def pool_identity(frozen: list[dict]) -> tuple:
    """A comparable fingerprint of a frozen pool: names, formulas and weights."""
    return tuple((m["name"], m["formula"], float(m["weight"])) for m in frozen)
