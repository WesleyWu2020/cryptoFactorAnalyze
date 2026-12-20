"""Registered R0-R6 scores and forward-ranking diagnostics.

The scales are research hyperparameters, not significance estimates. They are
frozen here before looking at forward outcomes and must not be tuned on the same
folds used to compare the rewards.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHODS = ("R0_raw_ic", "R1_residual_ic", "R2_time_median_ic",
           "R3_time_median_net", "R4_parameter_q25_net",
           "R5_regime_q25_net", "R6_robust_composite")
SCALES = {"ic": .01, "net_bp": 2., "mad": .25, "parameter": .25, "complexity": .05}


def _finite(values):
    return np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)


def _median(values):
    values = _finite(values)
    return float(np.median(values)) if len(values) else None


def _q25(values):
    values = _finite(values)
    return float(np.quantile(values, .25)) if len(values) else None


def robust_composite(segment_net, family_net, *, tokens, token_limit, scales=None):
    """Median time net less time MAD, parameter deterioration and complexity.

    ``family_net`` includes the parent and every preregistered neighbour. The
    parameter penalty only charges deterioration relative to the time location;
    it does not reward a family for merely having a large number of members.
    """
    scales = {**SCALES, **(scales or {})}
    values = _finite(segment_net)
    family = _finite(family_net)
    if not len(values) or not len(family):
        return None
    location = float(np.median(values))
    mad = float(np.median(np.abs(values - location)))
    parameter = max(0., location - float(np.quantile(family, .25)))
    score = (location / scales["net_bp"]
             - scales["mad"] * mad / scales["net_bp"]
             - scales["parameter"] * parameter / scales["net_bp"]
             - scales["complexity"] * tokens / token_limit)
    return float(np.clip(score, -3, 3))


def score_candidate(row, *, segment_net, family_net, regime_net, token_limit=20):
    """Build all seven training-only scores for one fixed candidate."""
    complexity = row.get("complexity") or {}
    tokens = int(complexity.get("tokens", token_limit))
    segment_ic = (row.get("stability") or {}).get("segment_ic") or ()
    scores = {
        "R0_raw_ic": row.get("single_ic"),
        "R1_residual_ic": row.get("residual"),
        "R2_time_median_ic": _median(segment_ic),
        "R3_time_median_net": _median(segment_net),
        "R4_parameter_q25_net": _q25(family_net),
        "R5_regime_q25_net": _q25(regime_net),
        "R6_robust_composite": robust_composite(
            segment_net, family_net, tokens=tokens, token_limit=token_limit),
    }
    return scores


def stable_unit(*parts, salt="dfq-fast-audit-v1"):
    """Stable [0, 1) draw; unlike Python hash it is process-independent."""
    payload = "\x1f".join(map(str, (salt, *parts))).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value / 2**64


def stratified_audit(names, rows, *, fraction=.15, seed=0):
    """Select a deterministic sample within status/coverage strata.

    Every stratum contributes at least one candidate when it is nonempty and a
    positive audit fraction is requested. The realized count can therefore be
    slightly above the nominal fraction in small populations.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    groups = {}
    for name in sorted(names):
        row = rows[name]
        coverage = row.get("coverage")
        bucket = "missing" if coverage is None else int(math.floor(4 * float(coverage)))
        groups.setdefault((row.get("status", "unknown"), bucket), []).append(name)
    chosen = []
    for stratum, members in sorted(groups.items()):
        count = int(math.floor(fraction * len(members)))
        if fraction > 0 and count == 0:
            count = 1
        ordered = sorted(members, key=lambda name: stable_unit(seed, stratum, name))
        chosen.extend(ordered[:count])
    return tuple(sorted(chosen))


def ranking_metrics(scores, forward_net, *, top_fraction=.10):
    """Measure whether one training score ranks independent future net returns.

    Returns top-decile diagnostics and an exact random-expectation uplift. Small
    samples remain explicitly exploratory; no p-value is manufactured.
    """
    joined = pd.DataFrame({"score": scores, "forward": forward_net}).dropna()
    result = {"candidates": len(joined), "spearman": None, "top": [],
              "top_forward_net_bp": None, "top_positive_share": None,
              "top_minus_all_bp": None}
    if len(joined) < 2:
        return result
    if joined.score.nunique() > 1 and joined.forward.nunique() > 1:
        result["spearman"] = float(spearmanr(joined.score, joined.forward).statistic)
    size = max(1, int(math.ceil(top_fraction * len(joined))))
    selected = joined.sort_values(["score"], ascending=False, kind="stable").head(size)
    result.update(top=selected.index.tolist(),
                  top_forward_net_bp=float(selected.forward.mean()),
                  top_positive_share=float(selected.forward.gt(0).mean()),
                  top_minus_all_bp=float(selected.forward.mean() - joined.forward.mean()))
    return result


def audit_fold(candidate_scores, forward_net):
    return {method: ranking_metrics({name: values.get(method) for name, values in candidate_scores.items()},
                                    forward_net)
            for method in METHODS}
