"""Two-level exact-net reward and economic-family structural consensus.

The expensive full account is opened only after the registered fast temporal
score is positive. All decisions use the training-stage TemporalReward; no outer
stage is available to this module.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from Reinforcement_Learning.dfq_improvements.syntax import canonical
from Reinforcement_Learning.dfq_robustness.archive import FAMILIES
from Reinforcement_Learning.grammar import Node

FAMILY_PRIORITY = ("momentum", "relative_strength", "orderflow", "funding", "tail",
                   "liquidity", "volatility")
LEAF_FAMILY = {}
for family in FAMILY_PRIORITY:
    for name in FAMILIES[family]:
        LEAF_FAMILY.setdefault(name, family)


def consensus_signature(node: Node) -> str:
    """Preserve operators/windows while abstracting leaves into economic families."""
    node = canonical(node)
    if not node.args:
        return f"F:{LEAF_FAMILY.get(node.name, 'other')}"
    args = ",".join(consensus_signature(arg) if isinstance(arg, Node) else str(arg)
                    for arg in node.args)
    return f"{node.name}({args})"


def exact_key(node: Node) -> str:
    return canonical(node).formula()


def positive_net(record) -> bool:
    if not record.get("net_evaluated"):
        return False
    components = record.get("components") or {}
    folds = record.get("folds") or []
    net = [fold.get("net_bp") for fold in folds]
    return (components.get("n") is not None and components["n"] > 0
            and sum(value is not None and value > 0 for value in net) >= 2)


def build_prior(records) -> dict:
    """Build the frozen generation prior from phase-one training records only."""
    grouped = {}
    for record in records:
        if not record.get("net_evaluated"):
            continue
        key = record["consensus"]["signature"]
        grouped.setdefault(key, {}).setdefault(int(record["seed"]), []).append(record)
    prior = {}
    for signature, by_seed in grouped.items():
        if len(by_seed) < 2:
            continue
        positive = sum(any(positive_net(record) for record in items)
                       for items in by_seed.values())
        prior[signature] = {
            "net_evaluated_seed_count": len(by_seed),
            "net_positive_seed_count": positive,
            "bonus": min(.25, .10 * (len(by_seed) - 1) + .05 * positive),
        }
    return prior


class NetConsensusScorer:
    """TemporalReward adapter with exact-net screening and a fixed consensus prior."""

    def __init__(self, temporal, *, prior=None, seed, phase, signature_function=consensus_signature,
                 audit_fraction=0.0):
        self.temporal = temporal
        self.prior = deepcopy(prior or {})
        self.seed = int(seed)
        self.phase = str(phase)
        self.signature_function = signature_function
        if not 0 <= audit_fraction <= 1:
            raise ValueError("audit_fraction must be in [0, 1]")
        self.audit_fraction = float(audit_fraction)
        self.records = []

    def evaluate(self, node, *, full=None, ablations=False):
        fast = self.temporal.evaluate(node, full=False)
        use_net = fast["status"] == "ok" and fast["reward"] > 0
        # Opt-in audit: deterministic per seed/phase/formula, so repeated
        # proposals cannot change a rejected candidate's sampling probability.
        from Reinforcement_Learning.dfq_generalization.rewards import stable_unit
        audit = (not use_net and self.audit_fraction > 0
                 and stable_unit(self.seed, self.phase, exact_key(node)) < self.audit_fraction)
        use_net = use_net or audit
        result = self.temporal.evaluate(node, full=True) if use_net else fast
        result = deepcopy(result)
        signature = self.signature_function(node)
        support = self.prior.get(signature)
        bonus = 0.0 if support is None else float(support["bonus"])
        result["temporal_reward_before_consensus"] = float(result["reward"])
        result["reward"] = float(np.clip(result["reward"] + bonus, -3, 3))
        result["net_evaluated"] = bool(use_net)
        result["fast_audit_sampled"] = bool(audit)
        result["fast_gate_passed"] = bool(fast["status"] == "ok" and fast["reward"] > 0)
        result["consensus"] = {
            "signature": signature, "bonus": bonus,
            "prior_net_evaluated_seed_count": 0 if support is None else support["net_evaluated_seed_count"],
            "prior_net_positive_seed_count": 0 if support is None else support["net_positive_seed_count"],
        }
        record = {**result, "formula": node.formula(), "exact_key": exact_key(node),
                  "seed": self.seed, "phase": self.phase,
                  "final_direction": self.final_direction(node)}
        self.records.append(record)
        return result

    def behavior(self, node):
        return self.temporal.behavior(node)

    def final_direction(self, node):
        return self.temporal.final_direction(node)
