"""Date-block inference that respects real UTC dates and fold boundaries.

The v3 estimator (``mining.inference.interval``) reindexes a series onto every
calendar day and resamples contiguous blocks uniformly over the whole span. That
is correct for one continuous window. It is wrong for a pooled out-of-fold series
built from four disjoint segments: a block drawn across a fold seam mixes two
different pools and two different label regimes, and the missing days between
segments are treated as if they were part of the same continuation.

``fold_bootstrap`` resamples each segment on its own calendar, never bridging a
seam, and stitches the per-segment draws into one pooled mean. Blocks are drawn
from *calendar positions* (so a 5-day block is five consecutive UTC dates), and
missing days inside a segment stay missing (``nan``-aware mean), which is what
keeps a gap a gap instead of shrinking the block.

Power is reported on the same object the interval is computed on, so "the MDE"
and "the interval we got" are answers to questions about one estimator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

BP = 1e4


def _aligned(series: pd.Series, start, end) -> np.ndarray:
    """One element per UTC calendar day between the segment's first and last
    observation, missing days as ``nan``.

    The span is the *observed* span inside the segment, not the segment's nominal
    bounds: padding a window with leading/trailing ``nan`` would move every block
    start and change the bootstrap distribution without adding information. No day
    is ever bridged across a segment seam, because each segment is aligned here
    on its own.
    """
    window = series[(series.index >= pd.Timestamp(start)) & (series.index <= pd.Timestamp(end))]
    window = window[window.notna()]
    if window.empty:
        return np.array([], dtype=float)
    calendar = pd.date_range(window.index.min(), window.index.max(), freq="D")
    return window.reindex(calendar).to_numpy(dtype=float)


def _segment_draws(values: np.ndarray, block: int, draws: int, rng) -> np.ndarray:
    n = len(values)
    block = min(int(block), n)
    if n < 2 or block < 1:
        return np.full(draws, np.nan)
    per = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, per))
    indexes = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    sampled = values[indexes]
    count = np.isfinite(sampled).sum(axis=1)
    out = np.full(draws, np.nan)
    keep = count > 0
    out[keep] = np.nansum(sampled[keep], axis=1) / count[keep]
    return out


def fold_bootstrap(parts: list[pd.Series], segments: list[tuple], *, block: int = 5,
                   draws: int = 10000, seed: int = 20261209) -> dict:
    """One-sided percentile interval of a pooled mean over disjoint segments.

    ``parts`` are daily series; ``segments`` are the ``(start, end)`` windows they
    belong to, in the same order. Each segment is resampled separately and the
    draws are averaged with the segment's **own day count as weight**, so a fold
    with 57 scored days contributes 57 and one with 61 contributes 61 — the same
    weighting the pooled point estimate uses.
    """
    rng = np.random.default_rng(seed)
    weights, draws_by_seg, totals = [], [], []
    for series, (start, end) in zip(parts, segments, strict=True):
        values = _aligned(series, start, end)
        n_valid = int(np.isfinite(values).sum())
        weights.append(n_valid)
        draws_by_seg.append(_segment_draws(values, block, draws, rng))
        totals.append(float(np.nansum(values)))
    weights = np.asarray(weights, dtype=float)
    if weights.sum() == 0:
        return {"mean_bp": None, "low_bp": None, "high_bp": None, "days": 0, "blocks": 0}
    matrix = np.vstack(draws_by_seg)                      # (segments, draws)
    keep = np.isfinite(matrix).all(axis=0)
    combined = (matrix[:, keep] * weights[:, None]).sum(axis=0) / weights.sum()
    point = float(np.sum(totals) / weights.sum())
    blocks = int(sum(max(1, np.isfinite(_aligned(s, a, b)).sum() // block)
                     for s, (a, b) in zip(parts, segments, strict=True)))
    return {"mean_bp": point * BP,
            "low_bp": float(np.percentile(combined, 5.0)) * BP if len(combined) else None,
            "high_bp": float(np.percentile(combined, 95.0)) * BP if len(combined) else None,
            "days": int(weights.sum()), "blocks": blocks,
            "draws_used": int(keep.sum())}


def block_se(parts: list[pd.Series], segments: list[tuple], *, block: int = 5) -> dict:
    """Standard error of the pooled mean from per-segment block means.

    Non-overlapping blocks *inside* each segment, block means over the days that
    exist, then the pooled variance of a weighted mean of segment means. This is
    the plug-in SE that the MDE is computed from; ``fold_bootstrap`` is the
    distribution-free check on the same quantity.
    """
    seg_means, seg_n, block_means = [], [], []
    for series, (start, end) in zip(parts, segments, strict=True):
        values = _aligned(series, start, end)
        finite = np.isfinite(values)
        seg_n.append(int(finite.sum()))
        seg_means.append(float(np.nansum(values)) / max(int(finite.sum()), 1))
        idx = np.flatnonzero(finite)
        for k in range(0, len(values), block):
            window = values[k:k + block]
            if np.isfinite(window).any():
                block_means.append(float(np.nanmean(window)))
    block_means = np.asarray(block_means, dtype=float)
    if len(block_means) < 2 or sum(seg_n) == 0:
        return {"se_bp": None, "blocks": len(block_means), "days": int(sum(seg_n))}
    # Block-mean dispersion scaled by the number of blocks: the usual
    # "sd of block means / sqrt(#blocks)" when every block has the same length.
    se_blocks = float(block_means.std(ddof=1) / np.sqrt(len(block_means)))
    return {"se_bp": se_blocks * BP, "blocks": len(block_means), "days": int(sum(seg_n)),
            "block_sd_bp": float(block_means.std(ddof=1)) * BP}


def mde(se_bp: float, *, alpha: float = 0.05, power: float = 0.8, sided: str = "one") -> dict:
    """Minimum detectable effect at the given size and power, in bp/day."""
    if se_bp is None or not np.isfinite(se_bp) or se_bp <= 0:
        return {"mde_bp": None, "z_alpha": None, "z_power": None}
    z_a = norm.ppf(1 - alpha) if sided == "one" else norm.ppf(1 - alpha / 2)
    z_p = norm.ppf(power)
    return {"mde_bp": float((z_a + z_p) * se_bp), "z_alpha": float(z_a), "z_power": float(z_p),
            "alpha": alpha, "power": power, "sided": sided}


def power_for(effect_bp: float, se_bp: float, *, alpha: float = 0.05,
              floor_bp: float = 0.0) -> dict:
    """Two different questions, answered separately.

    ``detect_vs_zero``  probability that a true effect of ``effect_bp`` produces a
                        one-sided 5% significant result against H0: effect = 0.
                        ``Phi(effect/SE - z_alpha)``.
    ``prove_at_least``  probability that the same data puts the one-sided lower
                        bound **above** ``floor_bp`` — i.e. that we can claim the
                        increment is *at least* that large, not merely non-zero.
                        ``Phi((effect - floor)/SE - z_alpha)``. Note the identity:
                        when the true effect equals the floor this is exactly
                        alpha, so a study cannot prove a floor it was sized to
                        detect at 5%; it needs a true effect above the floor by
                        ``(z_alpha + z_power) * SE``.
    """
    if se_bp is None or not np.isfinite(se_bp) or se_bp <= 0:
        return {"detect_vs_zero": None, "prove_at_least": None, "mde_above_floor_bp": None}
    z_a = norm.ppf(1 - alpha)
    return {"detect_vs_zero": float(norm.cdf(effect_bp / se_bp - z_a)),
            "prove_at_least": float(norm.cdf((effect_bp - floor_bp) / se_bp - z_a)),
            "mde_above_floor_bp": float(floor_bp + (z_a + norm.ppf(0.8)) * se_bp)}


def paired(left: pd.Series, right: pd.Series, segments: list[tuple], *, block: int = 5,
           draws: int = 10000, seed: int = 20261209) -> dict:
    """Paired daily difference over disjoint segments, in bp/day."""
    both = left.notna() & right.notna()
    diff = (left[both] - right[both]).sort_index()
    parts = [diff[(diff.index >= pd.Timestamp(a)) & (diff.index <= pd.Timestamp(b))]
             for a, b in segments]
    boot = fold_bootstrap(parts, segments, block=block, draws=draws, seed=seed)
    se = block_se(parts, segments, block=block)
    out = {"days": int(both.sum()), "mean_bp": boot["mean_bp"], "block_low_bp": boot["low_bp"],
           "block_high_bp": boot["high_bp"], "block_days": block, **se}
    out["mde"] = mde(se["se_bp"]) if se["se_bp"] else {"mde_bp": None}
    return out


def sensitivity(left: pd.Series, right: pd.Series, segments: list[tuple], blocks=(5, 10, 20)) -> dict:
    """The registered sensitivity: the same paired effect under longer blocks."""
    return {str(b): paired(left, right, segments, block=b) for b in blocks}
