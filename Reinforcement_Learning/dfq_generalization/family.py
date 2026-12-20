"""Preregistered parameter/phase families; members are never independent alphas."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from Reinforcement_Learning.dfq_improvements.syntax import canonical
from Reinforcement_Learning.dfq_robustness.archive import walk
from Reinforcement_Learning.dfq_robustness.variation import replace_at
from Reinforcement_Learning.grammar import WINDOWS, Node

PHASES = (-1, 0, 1)


@dataclass(frozen=True)
class Variant:
    family_id: str
    variant_id: str
    node: Node
    parent: Node
    window_path: tuple[int, ...] | None
    window: int | None


def family_id(node):
    node = canonical(node)
    payload = json.dumps(node.record(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def window_nodes(parent):
    """One adjacent registered-window mutation, with no validation-time choice."""
    parent = canonical(parent)
    root = family_id(parent)
    variants = [Variant(root, root + ":parent", parent, parent, None, None)]
    seen = {parent}
    for path, item in walk(parent):
        if type(item) is not int or item not in WINDOWS:
            continue
        position = WINDOWS.index(item)
        for adjacent in (position - 1, position + 1):
            if not 0 <= adjacent < len(WINDOWS):
                continue
            child = canonical(replace_at(parent, path, WINDOWS[adjacent]))
            if child in seen:
                continue
            seen.add(child)
            raw = f"{path}:{item}->{WINDOWS[adjacent]}"
            digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
            variants.append(Variant(root, root + ":" + digest, child, parent, path, WINDOWS[adjacent]))
    return tuple(variants)


def evaluation_plan(parent, *, phases=PHASES):
    """Cartesian product of structural neighbours and execution phases."""
    if not phases or 0 not in phases or len(set(phases)) != len(phases):
        raise ValueError("phases must be unique and include the unshifted zero phase")
    return tuple({"variant_id": variant.variant_id, "family_id": variant.family_id,
                  "node": variant.node, "phase": int(phase), "parent": phase == 0 and variant.window_path is None}
                 for variant in window_nodes(parent) for phase in phases)


def aggregate_family(plan, measured_net):
    """Return one Q25 score only when the complete preregistered plan is measured."""
    expected = {(item["variant_id"], int(item["phase"])) for item in plan}
    observed = {key: float(value) for key, value in measured_net.items()
                if value is not None and np.isfinite(value)}
    if expected != observed.keys():
        return {"status": "incomplete", "score": None, "expected": len(expected),
                "measured": len(observed), "missing": sorted(expected - observed.keys())}
    values = np.array([observed[key] for key in sorted(expected)])
    return {"status": "ok", "score": float(np.quantile(values, .25)),
            "median": float(np.median(values)), "worst": float(values.min()),
            "positive_share": float((values > 0).mean()), "members": len(values),
            "expected": len(expected), "measured": len(observed)}
