"""Top-trader long-short ratio: 10-day rolling volatility (GP 92b279b947834812).

Formula:
    factor = rolling_std_available(top_sum_lsr_mean_1d, 10)
    factor_direction = -1

Source: Genetic_Algorithm P4 frozen candidate
``92b279b947834812ee6e0ad38588b1e368a66eacc98afabe2326a8e1617eb76e``
(``GP_92b279b947834812``), 2025 validation accepted, direction -1.
The external panel ``top_sum_lsr_mean_1d`` is the intraday mean of the Binance
top-trader sum long-short ratio over the UTC day.

``rolling_std_available`` keeps the calendar window: the rolling standard
deviation (ddof=1) is defined only when at least 90% of the 10 calendar slots
(>= 9) hold finite observations, the current value is observed, and there are
no two adjacent missing days. Missing cells are never filled or compressed.
All inputs are same-day-or-earlier daily closes; no look-ahead.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_top_sum_lsr_volatility_10d",
    "author": "genetic_algorithm",
    "level": "daily",
    "category": "derivatives_positioning",
    "description": "10-day rolling std of top-trader long-short ratio mean (GP 92b279b947834812, direction -1)",
}

SETTING = {
    "data_needed": ["top_sum_lsr_mean_1d"],
    "universe": "historical_top50",
    "warmup_bars": 9,
    "preprocessing": "none",
    "params": {"window": 10},
    "factor_direction": -1,
    "context_eligible": True,
    "group_tie_policy": "symmetric_fractional",
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return ``rolling_std_available(top_sum_lsr_mean_1d, window)``."""
    window = SETTING["params"]["window"]
    source = data_ctx["top_sum_lsr_mean_1d"].astype("float64")
    finite = source.replace([np.inf, -np.inf], np.nan)
    missing = finite.isna()
    # Full calendar window must be warmed up; >= 90% finite observations.
    count = finite.notna().rolling(window, min_periods=window).sum()
    consecutive = (missing & missing.shift(1, fill_value=False)).rolling(
        max(1, window - 1), min_periods=1).max().fillna(True).astype(bool)
    minimum = max(2, math.ceil(0.9 * window))
    result = finite.rolling(window, min_periods=minimum, center=False).std()
    return result.where((count >= minimum) & ~consecutive & finite.notna())
