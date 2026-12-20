"""Premium volatility: 10-day rolling median of daily premium dispersion (GP 01a5dd358cd4).

Formula:
    factor = rolling_median_available(premium_std_1d, 10)
    factor_direction = -1

Source: Genetic_Algorithm P4 candidate
``01a5dd358cd4c4c0fbbb8f645596bb2f4847e45456464f569be4dd2ea441fe0f``
(``GP_01a5dd358cd4``). Training score 4.5997 (rank-IC t 4.618, mean IC 0.0617);
2025 independent validation net Sharpe 1.068 / cumulative +20.53% but rejected
solely for ``candidate too similar to fixed reference``. Direction -1.
The external panel ``premium_std_1d`` is the intraday standard deviation of the
Binance perpetual premium over the UTC day.

``rolling_median_available`` keeps the calendar window: the rolling median is
defined only when at least 90% of the 10 calendar slots (>= 9) hold finite
observations, the current value is observed, and there are no two adjacent
missing days. Missing cells are never filled or compressed.
All inputs are same-day-or-earlier daily closes; no look-ahead.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_premium_volatility_10d",
    "author": "genetic_algorithm",
    "level": "daily",
    "category": "derivatives_positioning",
    "description": "10-day rolling median of daily premium std (GP 01a5dd358cd4, direction -1)",
}

SETTING = {
    "data_needed": ["premium_std_1d"],
    "universe": "historical_top50",
    "warmup_bars": 9,
    "preprocessing": "none",
    "params": {"window": 10},
    "factor_direction": -1,
    "context_eligible": True,
    "group_tie_policy": "symmetric_fractional",
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return ``rolling_median_available(premium_std_1d, window)``."""
    window = SETTING["params"]["window"]
    source = data_ctx["premium_std_1d"].astype("float64")
    finite = source.replace([np.inf, -np.inf], np.nan)
    missing = finite.isna()
    # Full calendar window must be warmed up; >= 90% finite observations.
    count = finite.notna().rolling(window, min_periods=window).sum()
    consecutive = (missing & missing.shift(1, fill_value=False)).rolling(
        max(1, window - 1), min_periods=1).max().fillna(True).astype(bool)
    minimum = max(2, math.ceil(0.9 * window))
    result = finite.rolling(window, min_periods=minimum, center=False).median()
    return result.where((count >= minimum) & ~consecutive & finite.notna())
