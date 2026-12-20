"""v3 variant schema: everything v2 verifies, plus the residual block.

Kept separate so the frozen v2 verifier is untouched; a variant that v2 would
accept is accepted here unchanged, and the residual knobs are checked by name so
a typo can never silently fall back to the level reward.
"""
from __future__ import annotations

from ..dfq_v2 import variants

RESIDUAL_KEYS = ("block_days", "min_days", "min_coins", "se_floor", "clip", "min_rank", "keep_ratio")
MAX_REWARD_MODES = ("level", "delta", "delta_relu", "residual")


def verify(variant: dict) -> None:
    probe = dict(variant)
    if probe.get("reward_mode") == "residual":
        # v2 only knows the registered older modes; verify the rest of the schema on it.
        probe["reward_mode"] = "level"
    variants.verify(probe)
    if variant.get("reward_mode") not in MAX_REWARD_MODES:
        raise ValueError(f"unknown reward_mode {variant.get('reward_mode')!r}")
    if variant["reward_mode"] == "residual":
        block = variant.get("residual") or {}
        missing = [key for key in RESIDUAL_KEYS if key not in block]
        if missing:
            raise ValueError(f"residual block is missing: {missing}")
        if not 2 <= block["min_rank"] <= 5:
            raise ValueError("min_rank must be between 2 and the five anchors")
        if not 0.0 < block["keep_ratio"] < 1.0:
            raise ValueError("keep_ratio must be in (0, 1)")
        if block["se_floor"] <= 0 or block["clip"] <= 0:
            raise ValueError("se_floor and clip must be positive")
        penalty = variant.get("residual_penalty")
        if penalty is None or not 0 < float(penalty) <= 10:
            raise ValueError("a residual variant needs residual_penalty in (0, 10]")
    elif variant.get("residual_penalty") is not None:
        raise ValueError("residual_penalty is only meaningful with reward_mode=residual")
    if variant.get("weight_mode") == "anchor_scale" and not variant.get("anchor_scale"):
        raise ValueError("anchor_scale requires a positive scale")


def describe(variant: dict) -> dict:
    return {key: variant.get(key) for key in
            ("name", "weight_mode", "anchor_scale", "reward_mode", "window_copies",
             "completion_mask", "residual", "residual_penalty", "steps", "seeds")}
