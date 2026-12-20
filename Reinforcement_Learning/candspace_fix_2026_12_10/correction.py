"""Fold-aware multiple-comparison correction on the primary paired difference.

The previous round ran ``mining.inference.white_reality_check`` on each
candidate's **account return**, while its primary comparison was
``candidate - base``. Two things followed:

* the reference distribution was centred on account returns, whose common level
  (the base earns roughly -7.4 bp/day on this account) swamped every increment;
* the frame handed to the test was one concatenated series, and the test
  resamples *row positions*, so a block could step from the last day of one fold
  into the first of the next and skip the real gaps between them.

This module reproduces that call exactly, then rebuilds the test on the right
object: the daily paired difference, resampled on each fold's own calendar, with
no block ever crossing a seam.

Two statistics are reported because they answer different questions.

``max_stat`` (White 2000)
    H0: every candidate's expected paired increment is zero.
    Statistic: the largest pooled mean. The null is the distribution of the
    largest *centred* bootstrap mean, so a candidate with a large mean inflates
    its own reference by the same amount and earns no free pass.
    Rejecting it says *the family contains something*, not *which member*.

``max_t`` (studentised maximum)
    The same null, but each candidate is divided by its own bootstrap standard
    error before the maximum, and each candidate's adjusted p is read off that
    one simultaneous distribution. This is the single-step max-t adjustment: it
    controls the family-wise error rate and is the only one of the two that can
    say anything about an individual candidate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from Reinforcement_Learning.mining.inference import white_reality_check

from . import archives

BP = 1e4


def _fold_draw_means(values: np.ndarray, block: int, draws: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap means of one fold on its own calendar.

    ``values`` is ``T x N`` with missing days as ``nan``. Blocks are consecutive
    *calendar* rows of this fold only, so a block can neither leave the fold nor
    close a gap. Returns ``(draws x N means, T)``.
    """
    n = len(values)
    block = min(int(block), n)
    if n < 2 or block < 1:
        return np.full((draws, values.shape[1]), np.nan), values
    per = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, per))
    indexes = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    sampled = values[indexes]                       # (draws, n, N)
    counts = np.isfinite(sampled).sum(axis=1)       # (draws, N)
    totals = np.nansum(sampled, axis=1)
    means = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    return means, values


def fold_pooled_bootstrap(frame: pd.DataFrame, *, block: int = archives.BLOCK,
                          draws: int = 10000, seed: int = archives.SEED) -> dict:
    """Pooled bootstrap draws of every column's mean over the four folds.

    Each fold is resampled on its own calendar; the per-fold draws are combined
    with the fold's finite day count as weight, which is the same weighting the
    pooled point estimate uses. The returned ``draws`` matrix is
    ``(draws, N)`` and preserves cross-candidate dependence, because all columns
    are resampled on the same block indexes.
    """
    parts = archives.fold_slices(frame)
    rng = np.random.default_rng(seed)
    weights, per_fold, point_totals = [], [], []
    for part in parts:
        aligned = archives.calendar_block_values(frame, part).to_numpy(dtype=float)
        finite = np.isfinite(aligned)
        weights.append(finite.sum(axis=0))
        point_totals.append(np.nansum(aligned, axis=0))
        per_fold.append(_fold_draw_means(aligned, block, draws, rng)[0])
    weights = np.vstack(weights).astype(float)          # (folds, N)
    totals = np.vstack(point_totals)                    # (folds, N)
    total_weight = weights.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        observed = np.where(total_weight > 0, totals.sum(axis=0) / total_weight, np.nan)
        stacked = np.stack(per_fold)                    # (folds, draws, N)
        combined = np.nansum(stacked * weights[:, None, :], axis=0) / total_weight[None, :]
    combined = np.where(np.isfinite(combined), combined, np.nan)
    return {
        "observed": observed,                 # bp in return units; caller scales
        "draws": combined,                    # (draws, N)
        "weights": weights,
        "days": int(total_weight.max()) if total_weight.size else 0,
        "blocks": int(sum(0 if len(archives.calendar_block_values(frame, part)) == 0
                          else int(np.ceil(len(archives.calendar_block_values(frame, part)) / block))
                          for part in parts)),
    }


def _statistics(pooled: dict) -> dict:
    draws = pooled["draws"]
    observed = pooled["observed"]
    finite = np.isfinite(draws)
    counts = finite.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.where(counts > 1, np.nanstd(draws, axis=0, ddof=1), np.nan)
    usable = np.isfinite(observed) & np.isfinite(se) & (se > 0)
    centred = draws - np.where(usable, observed, np.nan)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        t_draws = centred / se[None, :]

    max_stat_obs = float(np.nanmax(observed[usable])) if usable.any() else None
    max_stat_null = np.nanmax(np.where(np.isfinite(centred), centred, -np.inf), axis=1)
    max_stat_null = max_stat_null[np.isfinite(max_stat_null)]
    with np.errstate(invalid="ignore", divide="ignore"):
        t_obs = observed[usable] / se[usable]
    max_t_obs = float(np.max(t_obs)) if len(t_obs) else None
    max_t_null = np.nanmax(np.where(np.isfinite(t_draws), t_draws, -np.inf), axis=1)
    max_t_null = max_t_null[np.isfinite(max_t_null)]

    per_candidate = {}
    for index, name in enumerate(pooled["columns"]):
        if not usable[index]:
            per_candidate[name] = {"mean_bp": None, "se_bp": None, "t": None,
                                   "p_raw_one_sided": None, "p_adjusted_max_t": None}
            continue
        value = float(observed[index])
        estimate = float(se[index])
        t_value = value / estimate
        per_candidate[name] = {
            "mean_bp": value * BP,
            "se_bp": estimate * BP,
            "t": float(t_value),
            "p_raw_one_sided": float(1.0 - norm.cdf(t_value)),
            "p_adjusted_max_t": float((np.sum(max_t_null >= t_value) + 1) / (len(max_t_null) + 1)),
        }
    return {
        "max_stat": {
            "statistic_bp": max_stat_obs * BP if max_stat_obs is not None else None,
            "p_value": float((np.sum(max_stat_null >= max_stat_obs) + 1) / (len(max_stat_null) + 1))
            if max_stat_obs is not None and len(max_stat_null) else None,
            "null_mean_bp": float(np.mean(max_stat_null)) * BP if len(max_stat_null) else None,
            "null_quantiles_bp": {f"q{q:g}": float(np.percentile(max_stat_null, q)) * BP
                                  for q in (50, 90, 95, 99)} if len(max_stat_null) else None,
            "draws": int(len(max_stat_null)),
        },
        "max_t": {
            "statistic": max_t_obs,
            "p_value": float((np.sum(max_t_null >= max_t_obs) + 1) / (len(max_t_null) + 1))
            if max_t_obs is not None and len(max_t_null) else None,
            "null_quantiles": {f"q{q:g}": float(np.percentile(max_t_null, q))
                               for q in (50, 90, 95, 99)} if len(max_t_null) else None,
            "draws": int(len(max_t_null)),
        },
        "per_candidate": per_candidate,
        "n_usable": int(usable.sum()),
    }


def corrected(block: int = archives.BLOCK, draws: int = 10000,
              seed: int = archives.SEED) -> dict:
    """The corrected family test on ``candidate - base``, all_costs, long_short."""
    frame = archives.paired_panel()
    pooled = fold_pooled_bootstrap(frame, block=block, draws=draws, seed=seed)
    pooled["columns"] = list(frame.columns)
    stats = _statistics(pooled)

    adjusted = [row["p_adjusted_max_t"] for row in stats["per_candidate"].values()
                if row["p_adjusted_max_t"] is not None]
    family_reject = bool(stats["max_t"]["p_value"] is not None
                         and stats["max_t"]["p_value"] < 0.05)
    survivors = [name for name, row in stats["per_candidate"].items()
                 if row["p_adjusted_max_t"] is not None
                 and row["p_adjusted_max_t"] < 0.05
                 and (row["mean_bp"] or 0.0) >= archives.BAR_BP_PER_DAY]
    return {
        "object": "daily paired difference candidate - base, all_costs, long_short",
        "block": block,
        "block_days": block,
        "draws": draws,
        "seed": seed,
        "family": list(frame.columns),
        "family_size": int(frame.shape[1]),
        "common_dates": int(frame.notna().all(axis=1).sum()),
        "columns_finite_on_every_date": bool(frame.notna().all(axis=1).all()),
        "pooled_weights_days": int(pooled["days"]),
        "effective_blocks": int(pooled["blocks"]),
        "statistics": stats,
        "family_rejects_at_5pct": family_reject,
        "candidates_surviving_adjusted_and_bar": survivors,
        "min_adjusted_p": float(min(adjusted)) if adjusted else None,
        "null_hypothesis": (
            "Every candidate's expected daily paired increment over the base is zero, "
            "on the same dates and in the same cost scenario."
        ),
        "candidate_family": "the 18 pre-registered candidates written to scoring/prereg.json",
        "common_date_rule": (
            "a date enters only if base and every candidate are finite on it; blocks are "
            "drawn inside one fold's own calendar and never cross a segment seam"
        ),
        "confidence": "family-wise 5% one-sided; single-step max-t adjustment",
        "applicability": (
            "Valid for the fixed 18-candidate family as registered. It does not license "
            "claims about formulas searched for after the freeze, and it cannot repair a "
            "family that grew during the previous round's design (see family_scope)."
        ),
    }


def reproduce_old() -> dict:
    """Recreate the previous reality check, byte for byte, and diagnose it."""
    names = archives.CANDIDATE_NAMES
    account = archives.panel(names)
    base = archives.panel(("base",))["base"]
    diff = account.sub(base, axis=0)

    old_account = white_reality_check(account, block=archives.BLOCK, draws=10000,
                                      seed=archives.SEED)
    diff_rowblocks = white_reality_check(diff, block=archives.BLOCK, draws=10000,
                                         seed=archives.SEED)

    seams = [index for index in range(1, len(diff))
             if (diff.index[index] - diff.index[index - 1]).days > 1]
    starts = np.arange(0, len(diff) - archives.BLOCK + 1)
    crossing = int(sum(((starts <= seam - 1) & (starts + archives.BLOCK - 1 >= seam)).sum()
                       for seam in seams))
    return {
        "old_call": "white_reality_check(account_returns, block=5, draws=10000, seed=20261210)",
        "old_account_returns": old_account,
        "diff_with_row_position_blocks": diff_rowblocks,
        "seam_row_positions": [int(seam) for seam in seams],
        "seam_dates": [diff.index[seam].date().isoformat() for seam in seams],
        "gap_days_across_seams": [
            (diff.index[seam] - diff.index[seam - 1]).days for seam in seams],
        "block_starts_crossing_a_seam": crossing,
        "block_start_positions": int(len(starts)),
        "share_of_starts_crossing_a_seam": crossing / max(len(starts), 1),
        "base_mean_bp": float(base.mean()) * BP,
        "diagnosis": (
            "The old statistic is the largest mean *account return* (-5.13 bp/day), while "
            "the base itself earns -7.42 bp/day on this account. Centring removes each "
            "candidate's own mean, so the null asks whether any candidate beats its own "
            "account-return noise - not whether any beats the base. Row-position blocks "
            "also step across the three fold seams and close the 2, 5 and 2 calendar-day "
            "gaps between folds."
        ),
    }
