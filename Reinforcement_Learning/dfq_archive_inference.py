"""Offline inference correction for saved DFQ daily returns."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import norm

from Reinforcement_Learning.dfq_v6.inference import _draw_means, _plan, _pool, _segment_windows


def _windows(frame, segments):
    dates = frame.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None or dates.hasnans
            or dates.has_duplicates or not dates.is_monotonic_increasing or not dates.equals(dates.normalize())):
        raise ValueError("Expected unique, ordered, UTC-midnight keys")
    if not frame.columns.is_unique or frame.shape[1] == 0:
        raise ValueError("Expected unique comparison columns")
    bounds = tuple((pd.Timestamp(start), pd.Timestamp(end)) for start, end in segments)
    if (not bounds or any(start > end for start, end in bounds)
            or any(left[1] >= right[0] for left, right in zip(bounds, bounds[1:]))):
        raise ValueError("Expected ordered non-overlapping segments")
    common = frame.where(np.isfinite(frame)).dropna(how="any")
    windows = _segment_windows(common, bounds)
    if any(window["degenerate"] for window in windows):
        raise ValueError("A requested segment has no jointly observed days")
    if sum(np.isfinite(next(iter(window["values"].values()))).sum() for window in windows) != len(common):
        raise ValueError("Observed days fall outside the registered segments")
    return common, windows


def synchronized_band(frame, segments, *, block=5, draws=10000, seed=20261210, alpha=.10):
    """Apply one calendar index matrix per segment to all comparisons, in input units."""
    if block < 1 or draws < 2 or not 0 < alpha < .5:
        raise ValueError("Invalid block, draws or alpha")
    common, windows = _windows(frame, segments)
    plans = _plan(windows, block, draws, np.random.default_rng(seed))
    if len(plans) != len(windows):
        raise ValueError("A segment has fewer than two calendar block starts")
    weights, receipt = [], []
    for window, indexes in plans:
        calendar = window["calendar"]
        days = int(calendar.isin(common.index).sum())
        weights.append(days)
        receipt.append({
            "first": str(calendar[0].date()), "last": str(calendar[-1].date()),
            "calendar_days": len(calendar), "weight_days": days,
            "index_sha256": hashlib.sha256(indexes.astype("<i8", copy=False).tobytes()).hexdigest(),
        })
    matrix = np.column_stack([
        _pool([_draw_means(window["values"][name], indexes) for window, indexes in plans], weights)
        for name in common.columns
    ])
    if len(matrix) < 2:
        raise ValueError("Fewer than two bootstrap draws have data in every segment")
    observed = common.mean().to_numpy()
    se = matrix.std(axis=0, ddof=1)
    roundoff = 8 * np.finfo(float).eps * np.max(np.abs(matrix), axis=0)
    if np.any(~np.isfinite(se) | (se <= 0) | (np.ptp(matrix, axis=0) <= roundoff)):
        raise ValueError("Degenerate bootstrap column")
    max_t = ((matrix - observed) / se).max(axis=1)
    critical = float(np.quantile(max_t, 1 - alpha))
    return {
        "dates_sha256": hashlib.sha256("\n".join(common.index.strftime("%Y-%m-%d")).encode()).hexdigest(),
        "days": len(common), "draws_used": len(matrix), "segments": receipt, "critical_t": critical,
        "by_control": {name: {"mean": float(point), "bootstrap_se": float(std),
                              "ordinary_low": float(point - norm.ppf(1 - alpha) * std),
                              "simultaneous_low": float(point - critical * std)}
                       for name, point, std in zip(common.columns, observed, se, strict=True)},
    }


def _length_adjusted_variance(values, block):
    finite = np.isfinite(values)
    mean = float(values[finite].mean())
    starts = np.arange(0, len(values), block)
    counts = np.add.reduceat(finite.astype(int), starts)
    sums = np.add.reduceat(np.where(finite, values - mean, 0), starts)
    days = int(counts.sum())
    # IID finite-sample correction for the observed block lengths after fold centering.
    denom = days - np.dot(counts, counts) / days
    if denom <= 0:
        raise ValueError("A requested segment has fewer than two observed blocks")
    return float(np.dot(sums, sums) * days / denom), counts


def length_adjusted_block_se(series, segments, *, block=5):
    """Estimate SE of the day-weighted mean using segment-centered block sums."""
    if block < 1:
        raise ValueError("Invalid block length")
    common, windows = _windows(series.to_frame("difference"), segments)
    numerator, observed_lengths = 0., []
    for window in windows:
        variance, counts = _length_adjusted_variance(window["values"]["difference"], block)
        numerator += variance
        observed_lengths.append(counts.tolist())
    return {
        "point": float(common.iloc[:, 0].mean()), "se": float(np.sqrt(numerator) / len(common)),
        "days": len(common), "block_observed_lengths_by_segment": observed_lengths,
    }
