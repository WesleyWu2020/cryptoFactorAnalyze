"""Pure inference for the final DFQ condition audit."""

from math import ceil, isfinite, sqrt

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import beta


def _exact_bounds(n, confidence):
    k = np.arange(n + 1)
    tail = (1 - confidence) / 2
    lower = np.r_[0., beta.ppf(tail, k[1:], n - k[1:] + 1)]
    upper = np.r_[beta.ppf(1 - tail, k[:-1] + 1, n - k[:-1]), 1.]
    return lower, upper


def monotonicity(counts, n):
    counts = np.asarray(counts)
    if (counts.ndim != 1 or len(counts) < 2 or n < 1
            or counts.dtype.kind not in "iu" or np.any((counts < 0) | (counts > n))):
        raise ValueError("invalid binomial counts")
    lower, upper = _exact_bounds(n, .90)
    lows, highs = lower[counts], upper[counts]
    violations = np.flatnonzero(lows[:-1] > highs[1:]).tolist()
    return {"counts": counts.tolist(), "realizations_per_point": n,
            "intervals90": np.column_stack((lows, highs)).tolist(),
            "raw_reversals": np.flatnonzero(counts[:-1] > counts[1:]).tolist(),
            "violations": violations, "compatible": not violations}


def simulation(grid, *, slope, intercept, se, spread, cutoff, seed, draws, n,
               add_within_error=True):
    grid = np.asarray(grid, dtype=float)
    scale = np.hypot(spread, se) if add_within_error else spread
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0) or slope <= 0 or scale <= 0 or draws < 1 or n < 1):
        raise ValueError("simulation requires an increasing, identifiable grid")
    probabilities = ndtr((intercept + slope * grid - cutoff) / scale)
    counts = np.random.default_rng(seed).binomial(n, probabilities, size=(draws, len(grid)))
    raw = int(np.any(counts[:, :-1] > counts[:, 1:], axis=1).sum())
    low, high = _exact_bounds(n, .90)
    interval = int(np.any(low[counts[:, :-1]] > high[counts[:, 1:]], axis=1).sum())
    mc_low, mc_high = _exact_bounds(draws, .95)
    return {"grid_ic": grid.tolist(), "true_pass_probabilities": probabilities.tolist(),
            "total_sd_bp": float(scale), "draws": draws, "realizations_per_point": n,
            "raw_stops": raw, "raw_rate": raw / draws,
            "raw_mc_interval95": [float(mc_low[raw]), float(mc_high[raw])],
            "interval_stops": interval, "interval_rate": interval / draws,
            "interval_mc_interval95": [float(mc_low[interval]), float(mc_high[interval])]}


def precision(days, sigma, uncapped_se, s_floor, z):
    if days < 2 or any(not isfinite(x) or x <= 0 for x in (sigma, uncapped_se, s_floor, z)):
        raise ValueError("invalid precision inputs")
    iid = sigma / sqrt(days)
    se = max(iid, uncapped_se)
    years = (sigma / se) ** 2 / 365
    certified = z / sqrt(years)
    return {"days": days, "calendar_years": days / 365, "effective_years": years,
            "reference_iid_se_bp": iid, "used_se_bp": se, "s_cert": certified,
            "s_floor": s_floor, "status": "自洽" if s_floor >= certified else "不自洽"}


def window_values(series, first, last):
    dates = pd.date_range(first, last, freq="D")
    values = series.reindex(dates).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("full-window gap or invalid return")
    return values


def _moving_block_se(values, block, seed, draws):
    n = len(values)
    if n // block < 6 or draws < 2:
        raise ValueError("insufficient complete blocks or draws")
    per = ceil(n / block)
    starts = np.random.default_rng(seed).integers(n - block + 1, size=(draws, per))
    prefix = np.r_[0., np.cumsum(values)]
    lengths = np.full(per, block, dtype=int)
    lengths[-1] = n - block * (per - 1)
    means = (prefix[starts + lengths] - prefix[starts]).sum(axis=1) / n
    return float(means.std(ddof=1))


def full_window_precision(net, holding_days, sigma, s_floor, z, seed, draws):
    net = np.asarray(net, dtype=float)
    if (net.ndim != 1 or len(net) < 2 or not np.isfinite(net).all()
            or holding_days < 1 or np.ptp(net) <= 1e-12):
        raise ValueError("missing or degenerate full-window returns")
    n = len(net)
    own_iid = float(net.std(ddof=1) / sqrt(n))
    output = {}
    for key, block in (("primary", max(5, holding_days)), ("sensitivity", holding_days)):
        raw = _moving_block_se(net, block, seed, draws)
        normalized = (sigma / sqrt(n)) * raw / own_iid
        output[key] = {"block_days": block, "proxy_iid_se_bp": own_iid,
                       "proxy_raw_block_se_bp": raw, "proxy_inflation": raw / own_iid,
                       "reference_normalized_uncapped_se_bp": normalized,
                       **precision(n, sigma, normalized, s_floor, z)}
    return output
