"""Paired inference on the same date blocks the decision uses.

The estimators are imported, not re-implemented: ``mining.inference.interval``
and ``mining.inference.white_reality_check`` already carry the centred null that
the v2 round fixed (the uncentred version put the null at the observed maximum).
This module only adds the unit conversion the report quotes and the paired
summary the gate reads.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..mining.inference import interval, white_reality_check

BP = 1e4


def bp_per_day(value) -> float:
    """Daily return → basis points per day."""
    return float("nan") if value is None else float(value) * BP


def paired_summary(left: pd.Series, right: pd.Series, *, block: int = 5, draws: int = 10000,
                   seed: int = 20261209, lag: int = 3) -> dict:
    """Paired daily difference with HAC and block-bootstrap intervals, in bp/day."""
    left, right = left.astype(float), right.astype(float)
    both = left.notna() & right.notna()
    diff = (left[both] - right[both])
    if len(diff) < 3:
        return {"days": int(len(diff)), "mean_bp": None, "block_low_bp": None,
                "block_high_bp": None, "hac_low_bp": None, "hac_high_bp": None}
    low, high = interval(diff, block=block, draws=draws, seed=seed)
    mean, hac_low, hac_high = hac_interval(diff, lag=lag)
    return {"days": int(len(diff)), "mean_bp": bp_per_day(mean),
            "block_low_bp": bp_per_day(low), "block_high_bp": bp_per_day(high),
            "hac_low_bp": bp_per_day(hac_low), "hac_high_bp": bp_per_day(hac_high),
            "cumulative": float((1 + diff).prod() - 1),
            "positive_share": float((diff > 0).mean())}


def hac_interval(series: pd.Series, *, lag: int = 3) -> tuple[float, float, float]:
    values = series.dropna().to_numpy()
    n = len(values)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    centred = values - mean
    variance = float(centred @ centred) / n
    for k in range(1, min(lag, n - 1) + 1):
        gamma = float(centred[k:] @ centred[:-k]) / n
        variance += 2 * (1 - k / (lag + 1)) * gamma
    se = float(np.sqrt(max(variance, 0.0) / n))
    return mean, mean - 1.96 * se, mean + 1.96 * se


def reality_check(daily: pd.DataFrame, *, block: int = 5, draws: int = 10000,
                  seed: int = 20261209) -> dict:
    """Centred White reality check over the candidate arms read in 2025."""
    return white_reality_check(daily, block=block, draws=draws, seed=seed)
