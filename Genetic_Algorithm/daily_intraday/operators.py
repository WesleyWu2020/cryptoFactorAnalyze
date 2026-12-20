"""Explicit available-observation operators; historical strict operators remain.

Windows are calendar days: at least 90% finite observations, a fully warmed
calendar window, no two adjacent missing days, and an observed current value.
There is no imputation and no compression of the calendar.
"""
import math

import numpy as np
import pandas as pd

from .. import operators as strict
from ..operators import *


def _available(a, window, method):
    strict._validate_window(window)
    finite = a.replace([np.inf, -np.inf], np.nan)
    missing = finite.isna()
    count = finite.notna().rolling(window, min_periods=window).sum()
    consecutive = (missing & missing.shift(1, fill_value=False)).rolling(
        max(1, window - 1), min_periods=1).max().fillna(True).astype(bool)
    minimum = max(3 if method == "skew" else 2, math.ceil(.9 * window))
    result = getattr(finite.rolling(window, min_periods=minimum, center=False), method)()
    return result.where((count >= minimum) & ~consecutive & finite.notna())


def rolling_mean_available(a, window):
    return _available(a, window, "mean")


def rolling_std_available(a, window):
    return _available(a, window, "std")


def rolling_median_available(a, window):
    return _available(a, window, "median")


def rolling_min_available(a, window):
    return _available(a, window, "min")


def rolling_max_available(a, window):
    return _available(a, window, "max")


def rolling_skew_available(a, window):
    return _available(a, window, "skew")


AVAILABLE_OPERATORS = {
    name: globals()[name] for name in (
        "rolling_mean_available", "rolling_std_available", "rolling_median_available",
        "rolling_min_available", "rolling_max_available", "rolling_skew_available")
}

def _context_ranks(a, eligible):
    finite = a.replace([np.inf, -np.inf], np.nan).where(eligible.fillna(False).astype(bool))
    count = finite.notna().sum(axis=1)
    return finite.rank(axis=1, method="average"), count.where(count > 1)


def centered_rank(a, eligible):
    ranks, n = _context_ranks(a, eligible)
    return ranks.mul(2).sub(n + 1, axis=0).div(n, axis=0)


def context_rank(a, eligible):
    ranks, n = _context_ranks(a, eligible)
    return ranks.mul(2).div(n + 1, axis=0)


def xs_demean(a, eligible):
    """Cross-sectional demean over the eligible names of each date."""
    mask = eligible.fillna(False).astype(bool)
    finite = a.replace([np.inf, -np.inf], np.nan).where(mask)
    values = finite.to_numpy(dtype=float)
    means = np.array([row[np.isfinite(row)].mean() if np.isfinite(row).any() else np.nan
                      for row in values], dtype=float)
    count = finite.notna().sum(axis=1)
    return finite.sub(pd.Series(means, index=a.index, dtype=float), axis=0).where(count.gt(1))


def xs_beta_neutral(a, b, eligible):
    """Cross-sectional OLS residual of ``a`` on ``b`` (intercept absorbed)."""
    mask = eligible.fillna(False).astype(bool)
    left = a.replace([np.inf, -np.inf], np.nan).where(mask).to_numpy(dtype=float)
    right = b.replace([np.inf, -np.inf], np.nan).where(mask).to_numpy(dtype=float)
    result = np.full_like(left, np.nan, dtype=float)
    for index in range(left.shape[0]):
        valid = np.isfinite(left[index]) & np.isfinite(right[index])
        if int(valid.sum()) < 3:
            continue
        x = right[index][valid]
        y = left[index][valid]
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denominator = float(np.dot(x_centered, x_centered))
        if not np.isfinite(denominator) or denominator <= 1e-12:
            continue
        beta = float(np.dot(x_centered, y_centered) / denominator)
        result[index, valid] = y_centered - beta * x_centered
    return pd.DataFrame(result, index=a.index, columns=a.columns)


def xs_market_mean(a, eligible):
    """Equal-weight return of the contemporaneous universe, broadcast before rolling."""
    masked = a.replace([np.inf, -np.inf], np.nan).where(eligible.fillna(False))
    mean = masked.mean(axis=1).where(masked.count(axis=1) >= 2)
    return pd.DataFrame(np.broadcast_to(mean.to_numpy()[:, None], a.shape),
                        index=a.index, columns=a.columns)


CS_OPERATORS = {"xs_market_mean": xs_market_mean, "centered_rank": centered_rank, "context_rank": context_rank,
                "xs_demean": xs_demean, "xs_beta_neutral": xs_beta_neutral}
CS_OPERATOR_ARITY = {"xs_market_mean": 1, "centered_rank": 1, "context_rank": 1, "xs_demean": 1, "xs_beta_neutral": 2}
EXTENDED_OPERATORS = {**AVAILABLE_OPERATORS, **CS_OPERATORS}
OPERATORS = {**strict.OPERATORS, **EXTENDED_OPERATORS}
OPERATOR_ARITY = {**strict.OPERATOR_ARITY, **{name: 1 for name in AVAILABLE_OPERATORS}, **CS_OPERATOR_ARITY}
WINDOW_OPERATORS = strict.WINDOW_OPERATORS | AVAILABLE_OPERATORS.keys()
ROLLING_OPERATORS = strict.ROLLING_OPERATORS | AVAILABLE_OPERATORS.keys()
MIN_OPERATOR_WINDOW = {**strict.MIN_OPERATOR_WINDOW, **{name: 10 for name in AVAILABLE_OPERATORS}}
PRESERVE_DIMENSION_OPERATORS = strict.PRESERVE_DIMENSION_OPERATORS | {
    name for name in AVAILABLE_OPERATORS if name != "rolling_skew_available"
} | {"xs_market_mean", "xs_demean", "xs_beta_neutral"}
RATIO_DIMENSION_OPERATORS = strict.RATIO_DIMENSION_OPERATORS | {
    "rolling_skew_available", "centered_rank", "context_rank"}


def search_operators(config):
    enabled = config.get("intraday_tolerant_operators", False) if isinstance(config, dict) else getattr(config, "intraday_tolerant_operators", False)
    mechanism = config.get("mechanism_context_templates", False) if isinstance(config, dict) else getattr(config, "mechanism_context_templates", False)
    external_state = config.get("external_state_templates", False) if isinstance(config, dict) else getattr(config, "external_state_templates", False)
    base = OPERATOR_ARITY if enabled else strict.OPERATOR_ARITY
    if mechanism or external_state:
        choices = {**base, **CS_OPERATOR_ARITY}
        economic = config.get("economic_templates", False) if isinstance(config, dict) else getattr(config, "economic_templates", False)
        if not economic:
            choices.pop("xs_market_mean")
        return choices
    return {k: v for k, v in base.items() if k not in CS_OPERATORS}
