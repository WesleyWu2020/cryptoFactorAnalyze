"""Date-block bootstrap inference shared by every DFQ mining score.

The block bootstrap here is the *same* estimator as
``research/holding_period_pair_2025/prediction.py::interval``: 10 calendar-day
UTC blocks, 10,000 draws, seed 20261202, no bridging of missing days. It is
re-implemented (not imported) so that this package does not depend on the
frozen study's module graph; ``tests/test_dfq_mining_upgrade.py`` asserts the
two implementations return bit-identical bounds on synthetic series.

``white_reality_check`` reuses the same block scheme for the maximum-statistic
null distribution required by the multiple-comparison correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BLOCK = 10
DRAWS = 10_000
BOOT_SEED = 20261202


def block_draw_means(values, block: int = BLOCK, draws: int = DRAWS, seed: int = BOOT_SEED) -> np.ndarray:
    """Bootstrap means over non-circular UTC calendar blocks (``nan``-aware).

    ``values`` must already be aligned to a complete daily calendar (one
    element per calendar day, missing days as ``nan``); blocks are drawn
    uniformly from all valid start positions and never wrap around the ends.
    """
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return np.empty(0)
    block = min(int(block), len(x))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x) - block + 1, size=(draws, int(np.ceil(len(x) / block))))
    indexes = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :len(x)]
    sampled = x[indexes]
    n = np.isfinite(sampled).sum(axis=1)
    keep = n > 0
    means = np.full(draws, np.nan)
    means[keep] = np.nansum(sampled[keep], axis=1) / n[keep]
    return means


def interval(series, block: int = BLOCK, draws: int = DRAWS, seed: int = BOOT_SEED):
    """Two-sided 95% bootstrap interval of the mean of a daily series.

    The series is reindexed onto every calendar day between its first and last
    observation before resampling, exactly like the frozen implementation.
    """
    series = pd.Series(series).dropna()
    if len(series) < 2:
        return np.nan, np.nan
    calendar = pd.date_range(series.index.min(), series.index.max())
    means = block_draw_means(series.reindex(calendar).to_numpy(dtype=float),
                             block=block, draws=draws, seed=seed)
    means = means[np.isfinite(means)]
    if not len(means):
        return np.nan, np.nan
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def white_reality_check(daily: pd.DataFrame, block: int = BLOCK, draws: int = DRAWS,
                        seed: int = BOOT_SEED, chunk: int = 200) -> dict:
    """White (2000) reality check for the best of ``N`` candidate series.

    ``daily`` is ``T x N`` of per-day statistics (here: marginal IC). The null
    distribution is the *maximum over candidates* of the block-bootstrap mean
    of each candidate **centred on its own sample mean**, so the null says "no
    candidate has an expected effect" rather than "every candidate keeps the
    effect it was selected for". The observed statistic is the maximum
    in-sample mean. Rows are resampled jointly (all candidates on the same
    resampled days keep their cross-sectional dependence), which is what makes
    the max statistic's null valid.

    Centring is the whole point of the test: without it the bootstrap
    distribution is centred on the observed maximum and the p value collapses
    towards 0.5 no matter how strong the effect is (see
    ``tests/test_dfq_v2.py::test_reality_check_centres_under_the_null``).

    Draws are generated in chunks so the peak allocation stays near
    ``chunk * block * T/blocks * N`` instead of ``draws * T * N``.
    """
    values = daily.to_numpy(dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("daily must be a T x N matrix with T >= 2 and N >= 1")
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    observed = np.divide(np.nansum(values, axis=0), counts,
                         out=np.full(values.shape[1], -np.inf), where=counts > 0)
    statistic = float(np.max(observed))
    centred = np.where(finite, values - np.where(counts > 0, observed, 0.0), np.nan)

    n_days = values.shape[0]
    block = min(int(block), n_days)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_days - block + 1, size=(draws, int(np.ceil(n_days / block))))
    indexes = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n_days]
    null = np.empty(draws)
    for start in range(0, draws, chunk):
        block_indexes = indexes[start:start + chunk]
        sampled = centred[block_indexes]                # (chunk, n_days, N)
        counts_draw = np.isfinite(sampled).sum(axis=1)  # (chunk, N)
        totals = np.nansum(sampled, axis=1)
        means = np.divide(totals, counts_draw, out=np.full_like(totals, -np.inf),
                          where=counts_draw > 0)
        null[start:start + chunk] = means.max(axis=1)
    null = null[np.isfinite(null)]
    if not len(null):
        raise ValueError("bootstrap produced no finite draws")
    p_value = float((np.sum(null >= statistic) + 1) / (len(null) + 1))
    return {"statistic": statistic, "p_value": p_value, "draws": int(len(null)),
            "null_quantiles": {f"q{q:g}": float(np.percentile(null, q)) for q in (50, 90, 95, 99)},
            "null_mean": float(np.mean(null)), "centred": True,
            "block": block, "seed": seed, "n_candidates": int(values.shape[1])}
