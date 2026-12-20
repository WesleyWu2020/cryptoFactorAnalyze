"""Generalization consensus, behavior deduplication and discovery accounting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_robustness.alpha import signed_overlap

DIMENSIONS = ("time", "parameter", "asset")


def _summary(values, minimum):
    values = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    if len(values) < minimum:
        return {"status": "insufficient", "n": len(values), "pass": False}
    positive = float((values > 0).mean())
    median = float(np.median(values))
    return {"status": "ok", "n": len(values), "positive_share": positive,
            "median": median, "q25": float(np.quantile(values, .25)),
            "pass": bool(positive > .5 and median > 0)}


def consensus(record, *, minimum=2):
    """Seed repetition is diagnostic only; three independent axes decide quality."""
    result = {name: _summary(record.get(name, ()), minimum) for name in DIMENSIONS}
    seeds = record.get("seed", ())
    result["seed"] = {"n": len(seeds), "positive_share": float(np.mean(np.asarray(seeds) > 0)) if seeds else None,
                      "role": "diagnostic_only"}
    result["pass"] = all(result[name]["pass"] for name in DIMENSIONS)
    return result


def behavior_clusters(targets, returns=None, *, overlap_limit=.70, corr_limit=.80, min_days=40):
    """Greedily cluster equivalent directed holdings and highly correlated PnL.

    A candidate is compared with existing cluster representatives, preventing
    transitive chaining from merging economically distinct behaviors.
    """
    returns = returns or {}
    clusters, diagnostics = [], []
    for key in sorted(targets):
        assigned = None
        for cluster in clusters:
            representative = cluster[0]
            overlap = signed_overlap(targets[key], targets[representative])
            correlation = None
            comparable_returns = False
            if key in returns and representative in returns:
                pair = pd.concat([returns[key].rename("left"), returns[representative].rename("right")],
                                 axis=1).dropna()
                comparable_returns = len(pair) >= min_days
                if comparable_returns and pair.left.std() > 0 and pair.right.std() > 0:
                    correlation = float(pair.corr().iloc[0, 1])
            duplicate = (overlap is not None and overlap > overlap_limit
                         and (not comparable_returns or correlation is None or abs(correlation) > corr_limit))
            diagnostics.append({"candidate": key, "representative": representative, "overlap": overlap,
                                "net_correlation": correlation, "return_days": len(pair) if key in returns
                                and representative in returns else 0, "duplicate": duplicate})
            if duplicate:
                assigned = cluster
                break
        if assigned is None:
            clusters.append([key])
        else:
            assigned.append(key)
    return clusters, diagnostics


def discovery_rate(independent_families, full_evaluations):
    if full_evaluations <= 0:
        raise ValueError("full_evaluations must be positive")
    return {"independent_families": int(independent_families),
            "full_evaluations": int(full_evaluations),
            "rate": float(independent_families / full_evaluations),
            "per_10000": float(10000 * independent_families / full_evaluations)}


def negative_control_blocks(labels, *, block=20, shift_blocks=1):
    """Circularly shift whole label blocks, preserving each row's cross-section.

    This deliberately destroys the ordinary signal-to-future-return mapping and
    must only be used in a clearly labelled negative-control experiment.
    """
    if block <= 0 or shift_blocks == 0:
        raise ValueError("invalid negative-control block plan")
    labels = labels.sort_index()
    blocks = [block_values for _, block_values in labels.groupby(np.arange(len(labels)) // block)]
    if len(blocks) < 2:
        raise ValueError("negative control needs at least two blocks")
    shift = shift_blocks % len(blocks)
    if shift == 0:
        raise ValueError("shift must move the blocks")
    moved = blocks[-shift:] + blocks[:-shift]
    result = pd.concat(moved).set_axis(labels.index)
    # The result may lose additional observations through block movement, but
    # must never introduce labels into the purged tail or fill missing coins.
    return result.where(labels.notna())
