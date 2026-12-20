"""Registered variant schema for the DFQ v2 ablations.

A variant is a *fully explicit* configuration: every field that can move a
number is present, and :func:`verify` refuses anything the registered design
does not cover. Variants are frozen to disk before a run starts, so a run
directory always states which single variable it changed.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

WEIGHT_MODES = ("refit_all", "anchor_fit", "anchor_scale")
REWARD_MODES = ("level", "delta", "delta_relu")

V1_DEFAULTS = {
    "weight_mode": "refit_all",
    "anchor_scale": None,
    "reward_mode": "level",
    "window_copies": 10,
    "completion_mask": False,
}

EXPERIMENT_KEYS = ("weight_mode", "anchor_scale", "reward_mode", "window_copies", "completion_mask")


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest_of(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def load(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "extends" in data:
        base_path = Path(path).parent / data.pop("extends")
        base = load(base_path)
        for key, value in data.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key] = {**base[key], **value}
            else:
                base[key] = value
        return base
    return data


def knob_summary(variant: dict) -> dict:
    """Which registered knobs differ from the v1 behaviour."""
    changed = {key: variant[key] for key in EXPERIMENT_KEYS if variant.get(key) != V1_DEFAULTS[key]}
    return {"knobs": changed, "changed_count": len(changed),
            "is_control": not changed}


def verify(variant: dict) -> None:
    missing = [key for key in EXPERIMENT_KEYS if key not in variant]
    if missing:
        raise ValueError(f"variant is missing registered keys: {missing}")
    if variant["weight_mode"] not in WEIGHT_MODES:
        raise ValueError(f"unknown weight_mode {variant['weight_mode']!r}")
    if variant["reward_mode"] not in REWARD_MODES:
        raise ValueError(f"unknown reward_mode {variant['reward_mode']!r}")
    if variant["weight_mode"] == "anchor_scale":
        if not isinstance(variant["anchor_scale"], (int, float)) or variant["anchor_scale"] <= 0:
            raise ValueError("anchor_scale requires a positive scale")
    elif variant["anchor_scale"] is not None:
        raise ValueError("anchor_scale must be null unless weight_mode == anchor_scale")
    if type(variant["window_copies"]) is not int or variant["window_copies"] < 1:
        raise ValueError("window_copies must be a positive integer")
    if not isinstance(variant["completion_mask"], bool):
        raise ValueError("completion_mask must be a boolean")
    if variant["label_days"] != variant["rebalance_days"]:
        raise ValueError("label horizon must equal the holding period")
    if variant["label_transform"] not in {"cross_section_zscore", "raw"}:
        raise ValueError("unsupported label transform")
    if variant["steps"] % variant["ppo"]["n_steps"]:
        raise ValueError("token budget must be a whole number of rollouts")
    if variant["validate_every"] % variant["ppo"]["n_steps"] or variant["steps"] % variant["validate_every"]:
        raise ValueError("checkpoints must fall on whole rollouts and divide the budget")
    seeds = variant["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct and nonempty")
    pool = variant["pool"]
    if not 1 <= pool["capacity"] <= 200 or pool["adam_steps"] < 1:
        raise ValueError("pool must have positive capacity up to 200 and positive Adam steps")
    if variant["reward_mode"] != "level" and variant["weight_mode"] == "refit_all":
        # Not an error, but the pairing is registered as a deliberate ablation;
        # a no-op only if the caller meant to isolate the reward alone.
        pass
    folds = variant.get("folds")
    if folds is not None:
        if not folds:
            raise ValueError("folds must be nonempty when registered")
        previous_score_end = None
        for fold in folds:
            fit, score = fold["fit"], fold["score"]
            if len(fit) != 2 or len(score) != 2:
                raise ValueError("each fold needs fit and score date pairs")
            # Sequential and expanding: a fold only ever fits on data that ends
            # before the window it scores, and scores after the previous fold.
            if not fit[0] < fit[1] < score[0] <= score[1]:
                raise ValueError("a fold must fit on an earlier window than it scores")
            if previous_score_end is not None and score[0] <= previous_score_end:
                raise ValueError("fold score windows must be ordered and disjoint")
            previous_score_end = score[1]


def stage_window(variant: dict, name: str) -> tuple[str, str]:
    return tuple(variant["stages"][name])


def with_stages(variant: dict, stages: dict) -> dict:
    """A shallow variant copy carrying an explicit stage calendar."""
    clone = copy.deepcopy(variant)
    clone["stages"] = {name: list(window) for name, window in stages.items()}
    return clone


def grid_labels(variant: dict) -> dict:
    return {key: variant[key] for key in EXPERIMENT_KEYS}
