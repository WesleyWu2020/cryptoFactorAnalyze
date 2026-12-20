"""Explicit research windows for DFQ v2.

Every window is a ``(start, end)`` UTC pair handed to ``market.Stage``, which
already enforces the frozen rules: PIT Top50 membership, next-open execution,
a label whose exit open must land inside the window, and ``as_of == end`` reads.
Folds are sequential: a fold may only fit on an earlier window than it scores.
"""
from __future__ import annotations

from pathlib import Path

from ..market import Stage
from . import variants


def stage_for(variant: dict, data: Path, name: str, window, *, with_labels=True, cache=64) -> Stage:
    scoped = variants.with_stages(variant, {name: window})
    stage = Stage(Path(data), scoped, name, with_labels=with_labels)
    stage.evaluator.cache_size = cache
    return stage


def fold_windows(variant: dict):
    return [(fold["fit"], fold["score"]) for fold in variant["folds"]]


def describe(variant: dict) -> dict:
    return {"folds": [{"fit": list(fit), "score": list(score)}
                      for fit, score in fold_windows(variant)],
            "full_fit": list(variant["stages"]["train"]),
            "confirmation": list(variant["stages"]["validation"]),
            "test": list(variant["stages"]["test"])}
