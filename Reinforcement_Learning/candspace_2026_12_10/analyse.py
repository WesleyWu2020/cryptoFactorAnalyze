"""Pooled four-fold inference, scorer capability, random baseline, search correction.

The primary object is the daily paired full-cost difference ``candidate - base``
for every candidate. From it come the interval, SE and MDE each candidate gets on
its own dispersion; the scorer analysis then asks whether the fit-window ranking
of those candidates anticipates the score-window ordering.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from Reinforcement_Learning.dfq_v4 import power
from Reinforcement_Learning.mining.inference import white_reality_check

from . import common, ledger, scorers


def _fold_frame(out: Path, fold: int, name: str, scenario: str = "all_costs") -> pd.Series:
    return ledger._read(out / "ledgers" / f"fold{fold}", name, scenario)


def _pooled_daily(out: Path, name: str, scenario: str = "all_costs") -> pd.Series:
    parts = [_fold_frame(out, fold, name, scenario) for fold in range(4)]
    return pd.concat(parts).sort_index()


def candidate_stats(out: Path) -> dict:
    segments = [tuple(segment) for segment in common.SEGMENTS]
    base = _pooled_daily(out, "base")
    stats = {}
    for name in common.CANDIDATE_NAMES:
        series = _pooled_daily(out, name)
        both = series.notna() & base.notna()
        diff = (series[both] - base[both]).sort_index()
        primary = power.paired(series, base, segments, block=common.BLOCK, seed=common.SEED)
        per_fold = {}
        for index, (start, end) in enumerate(segments):
            mask = (diff.index >= pd.Timestamp(start)) & (diff.index <= pd.Timestamp(end))
            window = diff.loc[mask]
            per_fold[f"fold{index}"] = {
                "days": int(len(window)),
                "mean_bp": float(window.mean()) * 1e4 if len(window) else None,
            }
        positive = sum(1 for row in per_fold.values()
                       if row["mean_bp"] is not None and row["mean_bp"] > 0)
        se = primary.get("se_bp")
        p_value = float(1.0 - norm.cdf(primary["mean_bp"] / se)) if se and se > 0 else None
        stats[name] = {
            "days": int(len(diff)),
            "mean_bp": primary["mean_bp"],
            "block_low_bp": primary["block_low_bp"],
            "block_high_bp": primary["block_high_bp"],
            "se_bp": se,
            "mde_bp": primary["mde"]["mde_bp"],
            "per_fold": per_fold,
            "positive_folds": positive,
            "p_one_sided": p_value,
            "sensitivity": power.sensitivity(series, base, segments, blocks=common.BLOCKS),
        }
    return {"base_days": int(base.notna().sum()), "candidates": stats}


def _random_baseline(realized: np.ndarray, k: int, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(realized)
    means, hits = [], []
    for _ in range(draws):
        choice = rng.choice(n, size=k, replace=False)
        means.append(float(realized[choice].mean()))
        hits.append(float((realized[choice] > 0).mean()))
    return {"mean_distribution": np.asarray(means), "hit_distribution": np.asarray(hits)}


def scorer_analysis(out: Path, frozen: dict, stats: dict) -> dict:
    k = common.TOP_K
    rows = {}
    per_fold_rows = []
    for index, fold_payload in enumerate(frozen["folds"]):
        fold = fold_payload["fold"]
        realized = np.array([stats["candidates"][name]["per_fold"][f"fold{fold}"]["mean_bp"]
                             if stats["candidates"][name]["per_fold"][f"fold{fold}"]["mean_bp"] is not None
                             else np.nan for name in common.CANDIDATE_NAMES], dtype=float)
        for scorer in common.SCORERS:
            scores = np.array([fold_payload["scores"][name][scorer]
                               if np.isfinite(fold_payload["scores"][name][scorer]) else np.nan
                               for name in common.CANDIDATE_NAMES], dtype=float)
            pair = np.isfinite(scores) & np.isfinite(realized)
            rho = float(spearmanr(scores[pair], realized[pair]).correlation) if pair.sum() >= 3 else None
            top = fold_payload["rankings"][scorer]["top_k"]
            top_realized = np.array([stats["candidates"][name]["per_fold"][f"fold{fold}"]["mean_bp"]
                                     for name in top], dtype=float)
            top_mean = float(np.nanmean(top_realized)) if np.isfinite(top_realized).any() else None
            top_hits = float(np.nanmean((top_realized > 0).astype(float))) if np.isfinite(top_realized).any() else None
            baseline = _random_baseline(realized[np.isfinite(realized)], k,
                                        common.RANDOM_DRAWS, common.SEED + fold)
            random_mean = float(baseline["mean_distribution"].mean())
            percentile = float((baseline["mean_distribution"] <= top_mean).mean()) if top_mean is not None else None
            per_fold_rows.append({
                "fold": fold, "scorer": scorer, "spearman": rho,
                "top_k": top, "top_k_mean_bp": top_mean, "top_k_hit_rate": top_hits,
                "random_mean_bp": random_mean, "random_percentile": percentile,
            })
    frame = pd.DataFrame(per_fold_rows)
    for scorer in common.SCORERS:
        block = frame[frame.scorer == scorer]
        rows[scorer] = {
            "mean_spearman": float(block["spearman"].mean()) if block["spearman"].notna().any() else None,
            "mean_top_k_bp": float(block["top_k_mean_bp"].mean()) if block["top_k_mean_bp"].notna().any() else None,
            "mean_top_k_hit_rate": float(block["top_k_hit_rate"].mean()) if block["top_k_hit_rate"].notna().any() else None,
            "mean_random_bp": float(block["random_mean_bp"].mean()),
            "mean_random_percentile": float(block["random_percentile"].mean()) if block["random_percentile"].notna().any() else None,
        }
    frame.to_csv(out / "scorer_folds.csv", index=False)
    return {"per_fold": per_fold_rows, "summary": rows}


def search_correction(out: Path, stats: dict) -> dict:
    frame = pd.DataFrame({name: _pooled_daily(out, name) for name in common.CANDIDATE_NAMES})
    check = white_reality_check(frame, block=common.BLOCK, draws=10000, seed=common.SEED)
    family = len(common.CANDIDATE_NAMES)
    best = max(stats["candidates"].items(), key=lambda kv: kv[1]["mean_bp"] or -1e9)
    bonferroni = 0.05 / family
    return {
        "family_size": family,
        "bonferroni_alpha": bonferroni,
        "reality_check": check,
        "best_candidate": best[0],
        "best_mean_bp": best[1]["mean_bp"],
        "best_p_one_sided": best[1]["p_one_sided"],
        "best_bonferroni_pass": bool(best[1]["p_one_sided"] is not None
                                     and best[1]["p_one_sided"] < bonferroni),
    }


def mechanism_contrast(out: Path, stats: dict) -> dict:
    """Each flip candidate against the best of its three direct controls."""
    segments = [tuple(segment) for segment in common.SEGMENTS]
    controls = ("ctrl_mom_e1", "ctrl_rev_e1", "ctrl_att_qv")
    result = {}
    for name in common.CANDIDATE_NAMES:
        if common.CANDIDATE_BY_NAME[name]["kind"] != "flip":
            continue
        left = _pooled_daily(out, name)
        contrasts = {}
        for control in controls:
            right = _pooled_daily(out, control)
            both = left.notna() & right.notna()
            diff = (left[both] - right[both]).sort_index()
            primary = power.paired(left, right, segments, block=common.BLOCK, seed=common.SEED)
            contrasts[control] = {"mean_bp": primary["mean_bp"],
                                  "block_low_bp": primary["block_low_bp"],
                                  "block_high_bp": primary["block_high_bp"],
                                  "se_bp": primary["se_bp"]}
        # The prereg asks for the contrast against the *strongest* direct control,
        # i.e. the one that performs best on its own. Since each entry is the paired
        # mean of (flip - control), the strongest control is the smallest entry.
        best_control = min(contrasts.items(), key=lambda kv: kv[1]["mean_bp"] or 1e9)
        result[name] = {
            "contrasts": contrasts,
            "best_control": best_control[0],
            "best_contrast_mean_bp": best_control[1]["mean_bp"],
            "best_contrast_low_bp": best_control[1]["block_low_bp"],
            "control_own_mean_bp": stats["candidates"][best_control[0]]["mean_bp"],
            "passes": bool(best_control[1]["block_low_bp"] is not None
                           and best_control[1]["block_low_bp"] > 0),
        }
    return result


def acceptance(out: Path, stats: dict, scorer: dict, correction: dict, contrast: dict) -> dict:
    segments = [tuple(segment) for segment in common.SEGMENTS]
    result = {}
    for name in common.CANDIDATE_NAMES:
        row = stats["candidates"][name]
        checks = {
            "point_ge_2bp": bool(row["mean_bp"] is not None and row["mean_bp"] >= common.BAR_BP_PER_DAY),
            "interval_low_gt_zero": bool(row["block_low_bp"] is not None and row["block_low_bp"] > 0),
            "folds_at_least_3": int(row["positive_folds"]) >= 3,
        }
        if name in contrast:
            checks["mechanism_contrast"] = bool(contrast[name]["passes"])
        else:
            checks["mechanism_contrast"] = None
        checks["search_corrected"] = bool(correction["reality_check"]["p_value"] is not None
                                          and correction["reality_check"]["p_value"] < 0.05
                                          and row["mean_bp"] is not None
                                          and row["mean_bp"] >= common.BAR_BP_PER_DAY
                                          and row["block_low_bp"] is not None
                                          and row["block_low_bp"] > 0)
        passed = all(value is True for value in checks.values() if value is not None)
        result[name] = {"checks": checks, "passes": bool(passed)}
    qualified = [name for name, row in result.items() if row["passes"]]
    return {"per_candidate": result, "qualified": qualified,
            "qualified_for_2025": bool(qualified)}


def execute(out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.RUNS / "fold_ledgers"
    frozen = scorers.load_frozen()
    stats = candidate_stats(out)
    scorer = scorer_analysis(out, frozen, stats)
    correction = search_correction(out, stats)
    contrast = mechanism_contrast(out, stats)
    verdict = acceptance(out, stats, scorer, correction, contrast)
    report = {
        "stats": stats,
        "scorer": scorer,
        "correction": correction,
        "mechanism_contrast": contrast,
        "acceptance": verdict,
        "registered": {
            "weight": common.WEIGHT, "bar_bp_per_day": common.BAR_BP_PER_DAY,
            "block": common.BLOCK, "blocks": list(common.BLOCKS), "top_k": common.TOP_K,
            "registration_digest": common.registration_digest(),
        },
    }
    common.dump(out / "analysis.json", report)
    return report
