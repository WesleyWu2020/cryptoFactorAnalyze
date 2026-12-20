"""Scorer audit: eligibility, denominators, and how much a fold's level explains.

Three things the previous table could not support:

* The random baseline drew from ``realized[np.isfinite(realized)]`` without
  saying how many candidates that was, so "Top-5 versus random" had an
  unstated denominator. It is stated here.
* Nothing checked that a frozen Top-K contained only candidates that were
  eligible (finite score, finite realized value) in that fold.
* Absolute bp/day levels were compared across folds even though the fold-level
  shift moves every candidate at once. This module reports the share of
  variance in absolute means that the fold level explains, which is the part
  no scorer can be credited or blamed for.

Only the four 2024 folds are in play. These are the previous round's folds and
the previous round's scorer; nothing here is an independent replication, and the
report says so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import archives

BP = 1e4


def _realized(fold: int) -> dict:
    base = archives.fold_series("base")[fold]
    out = {}
    for name in archives.CANDIDATE_NAMES:
        series = archives.fold_series(name)[fold]
        both = series.notna() & base.notna()
        out[name] = float((series[both] - base[both]).mean()) * BP if both.any() else None
    return out


def _random_baseline(realized: np.ndarray, k: int, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    means, hits = [], []
    for _ in range(draws):
        choice = rng.choice(len(realized), size=k, replace=False)
        means.append(float(realized[choice].mean()))
        hits.append(float((realized[choice] > 0).mean()))
    return {"means": np.asarray(means), "hits": np.asarray(hits)}


def audit(*, draws: int = 10000, seed: int = archives.SEED) -> dict:
    frozen = archives.frozen_rankings()
    per_fold, per_scorer = [], {}
    for payload in frozen["folds"]:
        fold = payload["fold"]
        realized_map = _realized(fold)
        finite_names = [name for name, value in realized_map.items() if value is not None]
        realized = np.array([realized_map[name] for name in finite_names], dtype=float)
        for scorer in archives.SCORERS:
            scores = np.array([payload["scores"][name][scorer] for name in archives.CANDIDATE_NAMES],
                              dtype=float)
            top = payload["rankings"][scorer]["top_k"]
            top_finite = [name for name in top if realized_map.get(name) is not None]
            ineligible_in_top = [name for name in top if name not in top_finite]
            top_values = np.array([realized_map[name] for name in top_finite], dtype=float)
            top_mean = float(top_values.mean()) if len(top_values) else None
            baseline = _random_baseline(realized, archives.TOP_K, draws, seed + fold)
            random_mean = float(baseline["means"].mean())
            percentile = float((baseline["means"] <= top_mean).mean()) if top_mean is not None else None
            pair = np.isfinite(scores) & np.array([realized_map[name] is not None
                                                   for name in archives.CANDIDATE_NAMES], dtype=bool)
            rho = None
            if pair.sum() >= 3:
                target = np.array([realized_map[name] for name in
                                   np.array(archives.CANDIDATE_NAMES)[pair]], dtype=float)
                rho = float(spearmanr(scores[pair], target).correlation)
            per_fold.append({
                "fold": fold,
                "scorer": scorer,
                "top_k": list(top),
                "top_k_eligible": len(top_finite),
                "ineligible_in_top": ineligible_in_top,
                "eligible_pool": len(finite_names),
                "k": len(top),
                "spearman": rho,
                "top_k_mean_bp": top_mean,
                "random_mean_bp": random_mean,
                "top_minus_random_bp": (top_mean - random_mean) if top_mean is not None else None,
                "random_sd_bp": float(baseline["means"].std(ddof=1)),
                "percentile": percentile,
                "top_k_hit_rate": float((top_values > 0).mean()) if len(top_values) else None,
                "random_hit_rate": float(baseline["hits"].mean()),
            })
    frame = pd.DataFrame(per_fold)
    for scorer in archives.SCORERS:
        block = frame[frame.scorer == scorer]
        per_scorer[scorer] = {
            "mean_spearman": float(block["spearman"].mean()) if block["spearman"].notna().any() else None,
            "mean_top_k_bp": float(block["top_k_mean_bp"].mean()),
            "mean_top_minus_random_bp": float(block["top_minus_random_bp"].mean()),
            "mean_random_bp": float(block["random_mean_bp"].mean()),
            "mean_percentile": float(block["percentile"].mean()) if block["percentile"].notna().any() else None,
            "folds_above_median": int((block["percentile"] > 0.5).sum()),
            "mean_top_k_hit_rate": float(block["top_k_hit_rate"].mean()),
            "mean_random_hit_rate": float(block["random_hit_rate"].mean()),
            "eligible_pool": int(block["eligible_pool"].iloc[0]),
            "ineligible_in_top_total": int(sum(len(v) for v in block["ineligible_in_top"])),
        }
    return {"per_fold": per_fold, "per_scorer": per_scorer,
            "eligible_pool": int(frame["eligible_pool"].iloc[0]),
            "k": int(frame["k"].iloc[0]), "draws": draws,
            "note": ("Previous round's folds and previous round's scorer; not an independent "
                     "replication of any new scorer.")}


def level_shift_decomposition() -> dict:
    """How much of the spread in absolute per-fold means is a common fold level.

    For each candidate with a value in all four folds, subtract the fold's
    across-candidate mean. The residual is what a fold-internal ranking can be
    asked to explain; the removed part is a level no scorer controls.
    """
    matrix = pd.DataFrame({fold: _realized(fold) for fold in range(len(archives.SEGMENTS))})
    matrix = matrix.dropna(how="any")
    fold_level = matrix.mean(axis=0)
    centred = matrix.sub(fold_level, axis=1)
    total = float(np.var(matrix.to_numpy(dtype=float), ddof=0))
    within = float(np.var(centred.to_numpy(dtype=float), ddof=0))
    return {
        "candidates_complete": int(len(matrix)),
        "folds": [int(fold) for fold in matrix.columns],
        "fold_level_bp": {f"fold{fold}": float(value) for fold, value in fold_level.items()},
        "fold_level_range_bp": float(fold_level.max() - fold_level.min()),
        "variance_total": total,
        "variance_within_fold": within,
        "share_of_variance_from_fold_level": float(1.0 - within / total) if total > 0 else None,
        "reading": (
            "Absolute bp/day across folds is dominated by a level that moves every "
            "candidate together. Any cross-fold comparison of absolute means must remove "
            "it first; a fold-internal rank correlation already does."
        ),
    }
