"""Verify A2 weights and the historical residual construction split."""
from copy import copy
import json

import numpy as np

from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.pool import ANCHOR_SCALE, Pool
from Reinforcement_Learning.runner import init_pool, make_pool

from . import protocol as p


def archived():
    source = p.OUT.parent / "dfq_verify_a2_2026_12_13"
    record = {}
    for strategy in ("dfq", "random"):
        for seed in p.SEEDS:
            arm = f"{strategy}_{seed}"
            path = source / arm
            initial = json.loads((path / "pool_000000.json").read_text())["members"]
            original = {member["formula"]: member["weight"] for member in initial}
            scale = ANCHOR_SCALE * np.mean(np.abs(list(original.values())))
            members = list(original)
            accepted = []
            for line in (path / "candidates.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row["reason"] not in {"accepted", "accepted_with_eviction", "candidate_evicted"}:
                    continue
                names = [*members, row["formula"]]
                fitted = row["optimized_weights_before_eviction"]
                weights = dict(zip(names, fitted, strict=True))
                for name, weight in weights.items():
                    if name in original:
                        assert weight == original[name]
                    else:
                        assert abs(weight) == scale
                names = [name for name in names if name != row.get("evicted_formula")]
                members = names
                accepted.append({"step": row["token_step"], "candidate": row["formula"],
                                 "evicted": row.get("evicted_formula"), "weights_before_eviction": weights})
            record[arm] = {"anchor": original, "scale": scale, "steps": accepted}
    smoke = p.OUT.parent / "dfq_residual_fixed_smoke_2026_12_13" / "smoke_analysis.json"
    historical_residual = json.loads(smoke.read_text())
    return {"a2_archive": record, "config_sha256": p.sha256_file(p.CONFIG),
            "archived_residual_construction": historical_residual["construction"],
            "archived_residual_mode": historical_residual["reward_mode"]}


def pools(stage, evaluator):
    scoped = copy(stage)
    scoped.evaluator = evaluator
    config = {**stage.config, "pool": {**stage.config["pool"], "construction": "anchor_zero"}}
    anchor = make_pool(scoped, config)
    level = Pool(evaluator, stage.eligible, stage.labels, stage.sample, config["pool"],
                 config["min_raw_ic_days"])
    legacy = Pool(evaluator, stage.eligible, stage.labels, stage.sample,
                  {**config["pool"], "construction": "refit"}, config["min_raw_ic_days"])
    grammar = Grammar()
    for pool in (anchor, level, legacy):
        init_pool(pool, grammar)
    assert anchor.freeze() == level.freeze() == legacy.freeze()
    return anchor, level, legacy


def clone(pool):
    cloned = copy(pool)
    cloned.single_ic_cache = dict(pool.single_ic_cache)
    return cloned


def replay(stage, evaluator, candidates):
    anchor, level, legacy = pools(stage, evaluator)
    steps = []
    for name, node in candidates.items():
        before = anchor.freeze()
        event = anchor.propose(node)
        if event["reason"] == "residual_unavailable":
            assert before == anchor.freeze()
            steps.append({"candidate": name, "residual_reason": event["reason"],
                          "state_intact": True})
            continue
        left = level.propose(node)
        assert left["reason"] == event["reason"], name
        assert anchor.freeze() == level.freeze(), name
        assert left.get("optimized_weights_before_eviction") == event.get("optimized_weights_before_eviction")
        fitted = event.get("optimized_weights_before_eviction")
        if fitted is not None:
            steps.append({"candidate": name, "reason": event["reason"], "identical": True,
                          "fitted_a2_weights": fitted, "evicted": event.get("evicted_formula"),
                          "post_eviction_members": anchor.freeze()})
    return {"initial": legacy.freeze(), "anchor_scale": anchor.anchor_scale, "steps": steps}
