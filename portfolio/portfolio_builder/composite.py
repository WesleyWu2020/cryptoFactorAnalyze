"""Composite-score (先加权后分组) portfolio construction.

Each factor value matrix is standardized per day (cross-sectional z-score),
multiplied by its factor_direction, then allocation-weighted into a single
composite score. Quintile long/short targets are built on that score.

All operations use same-day cross-sections only; no future data enters.
A day on which a factor's valid values are all identical carries no ranking
signal: that factor abstains (z = 0) instead of poisoning the composite,
mirroring member_targets' handling of no-cross-sectional-spread days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from factor_common.grouping import target_weights


def zscore(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-day cross-sectional z-score; zero-variance days abstain (z = 0)."""
    clean = frame.replace([np.inf, -np.inf], np.nan)
    # Center before calculating moments. Factors with near-constant values can
    # otherwise lose several digits when summing values close to a large offset,
    # making the result depend on provider column order during cutoff replay.
    centered = clean.sub(clean.min(axis=1), axis=0)
    mean = centered.mean(axis=1)
    std = centered.std(axis=1, ddof=0)
    z = centered.sub(mean, axis=0).div(std.where(std > 0.0), axis=0)
    degenerate = (std <= 0.0) & clean.notna().any(axis=1)
    z.loc[degenerate] = clean.loc[degenerate].notna().astype(float) * 0.0
    return z


def composite_score(values: dict[str, pd.DataFrame], directions: dict[str, int],
                    allocations: dict[str, float]) -> pd.DataFrame:
    """Allocation-weighted direction-adjusted scores on the factor intersection."""
    composite = None
    valid_mask = None
    for name, matrix in values.items():
        contribution = zscore(matrix) * int(directions[name]) * float(allocations[name])
        mask = contribution.notna()
        valid_mask = mask if valid_mask is None else (valid_mask & mask)
        filled = contribution.fillna(0.0)
        composite = filled if composite is None else composite.add(filled, fill_value=0.0)
    if composite is None:
        raise ValueError("composite requires at least one factor")
    return composite.where(valid_mask)


def weighted_composite_score(
    standardized: dict[str, pd.DataFrame], weights: pd.DataFrame,
) -> pd.DataFrame:
    """Combine available standardized factors and renormalize their weights.

    For each date and instrument, only present factor scores contribute. Their
    weights are rescaled to sum to one, so one missing factor cannot invalidate
    an otherwise usable composite signal.
    """
    if not standardized:
        raise ValueError("composite requires at least one factor")
    names = list(standardized)
    if list(weights.columns) != names:
        raise ValueError("factor weights must match standardized factor order")
    numerator = denominator = None
    for name, matrix in standardized.items():
        allocation = weights[name].reindex(matrix.index)
        available = matrix.notna()
        contribution = matrix.fillna(0.0).mul(allocation, axis=0)
        factor_weight = available.mul(allocation, axis=0)
        numerator = contribution if numerator is None else numerator.add(contribution, fill_value=0.0)
        denominator = factor_weight if denominator is None else denominator.add(factor_weight, fill_value=0.0)
    return numerator.div(denominator.where(denominator > 0.0))


def composite_targets(score: pd.DataFrame, profile, min_valid: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unit-gross 50/50 long-short targets on the composite score + diagnostics."""
    count = score.notna().sum(axis=1)
    spread = score.max(axis=1) - score.min(axis=1)
    valid = (count >= min_valid) & (spread > 0.0)
    weights = target_weights(score, profile)["long_short"]
    weights.loc[~valid, :] = 0.0
    weights = weights.fillna(0.0)
    diagnostics = pd.DataFrame(
        {
            "valid_count": count,
            "valid_signal": valid,
            "reason": np.where(
                count < min_valid,
                "insufficient_values",
                np.where(spread > 0, "valid", "no_cross_section_spread"),
            ),
        },
        index=score.index,
    )
    return weights, diagnostics


__all__ = ["zscore", "composite_score", "composite_targets"]
