"""Stable matched-null acceptance for DFQ score panels.

The estimator compares every arm with nulls built from *its own* score panel.
It deliberately has no dated-run or confirmation-window dependency: callers must
provide the execution profile and decision rule. Historical packages can forward
their frozen settings without making new research inherit those settings.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from factor_common.backtest import run_backtest
from Reinforcement_Learning.pool import normalize

Z_ONE_SIDED_95 = 1.6448536269514722
Z_POWER_80 = 0.8416212335729143
DEFAULT_RULE = {
    "z_min": Z_ONE_SIDED_95,
    "empirical_beat_fraction": 0.875,
    "requires_both_halves": True,
}


def null_panel(panel: pd.DataFrame, eligible: pd.DataFrame, shift: int) -> pd.DataFrame:
    """Move scores between lifetime-matched coins while preserving eligibility.

    A plain column permutation is invalid because NaN encodes ineligibility. The
    receiver retains its own prices, eligibility and trading calendar; only the
    signal-to-coin mapping is destroyed.
    """
    if type(shift) is not int or shift < 1:
        raise ValueError("shift must be a positive integer")
    if not panel.index.equals(eligible.index) or not panel.columns.equals(eligible.columns):
        raise ValueError("panel and eligible must have identical axes")
    if len(panel.columns) < 2:
        raise ValueError("matched-null construction requires at least two coins")

    columns = list(panel.columns)
    first = eligible.idxmax(axis=0)
    any_eligible = eligible.any(axis=0)
    coverage = eligible.sum(axis=0)
    far = pd.Timestamp.max
    order = sorted(
        range(len(columns)),
        key=lambda position: (
            far if not any_eligible.iloc[position] else pd.Timestamp(first.iloc[position]),
            int(coverage.iloc[position]),
            columns[position],
        ),
    )
    donors = np.empty(len(columns), dtype=int)
    for rank, position in enumerate(order):
        donors[position] = order[(rank + shift) % len(order)]

    mask = eligible.to_numpy(dtype=bool)
    values = panel.to_numpy(dtype=float)[:, donors]
    values = np.where(mask, values, np.nan)
    values = np.where(mask & np.isfinite(values), values, 0.0)
    values = np.where(mask, values, np.nan)
    return pd.DataFrame(normalize(values, mask, fill=True), index=panel.index, columns=panel.columns)


def account(stage, panel: pd.DataFrame, window, *, profile, strict_execution_prices: bool = False) -> pd.Series:
    """Return the all-cost daily ledger return for one score panel."""
    maturity = pd.Timestamp(window[1])
    end = maturity - pd.Timedelta(days=1 + profile.rebalance_days)
    opens = stage.open.loc[stage.start:maturity]
    aligned = panel.reindex(index=opens.index, columns=opens.columns)
    result = run_backtest(
        aligned,
        opens,
        stage.events(),
        stage.quality,
        profile,
        signal_start=stage.start,
        signal_end=end,
        strict_execution_prices=strict_execution_prices,
    )
    if result["status"] != "complete":
        raise RuntimeError(f"account halted: {result['diagnostics'].get('halt_reason')}")
    ledger = result["scenarios"]["all_costs"]["ledger"]
    return ledger["return"].astype(float)


def required_beats(rule: dict, k: int) -> int:
    """Translate the frozen empirical fraction into an integer beat requirement."""
    if type(k) is not int or k < 2:
        raise ValueError("k must be an integer >= 2")
    fraction = float(rule["empirical_beat_fraction"])
    if not 0.0 < fraction <= 1.0:
        raise ValueError("empirical_beat_fraction must be in (0, 1]")
    return int(round(fraction * k))


def decide(z: float | None, beats: int, halves_above: bool, *, k: int, rule: dict) -> dict:
    """Apply all registered clauses; no single clause can accept an arm alone."""
    minimum_beats = required_beats(rule, k)
    checks = {
        "z": bool(z is not None and z >= float(rule["z_min"])),
        "beats": bool(beats >= minimum_beats),
        "halves": bool(halves_above) if rule.get("requires_both_halves", True) else True,
    }
    return {"checks": checks, "accepted": all(checks.values()), "required_beats": minimum_beats}


def _block_draw_means(values: np.ndarray, block: int, draws: int, seed: int, chunk: int = 500) -> np.ndarray:
    """Non-overlapping block bootstrap means, retaining NaN gaps inside blocks."""
    length = len(values)
    n_blocks = length // block
    if n_blocks < 2:
        return np.empty(0)
    usable = values[: n_blocks * block]
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    offsets = np.arange(block)
    filled = 0
    while filled < draws:
        size = min(chunk, draws - filled)
        starts = rng.integers(0, n_blocks, size=(size, n_blocks))
        rows = (starts[:, :, None] * block + offsets[None, None, :]).reshape(size, -1)
        means[filled:filled + size] = np.nanmean(usable[rows], axis=1)
        filled += size
    return means[np.isfinite(means)]


def block_se(series: pd.Series, *, block: int, draws: int, seed: int) -> float:
    values = series.dropna().to_numpy(dtype=float)
    if len(values) < block * 2:
        return float("nan")
    means = _block_draw_means(values, block, draws, seed)
    return float(means.std(ddof=1)) if len(means) > 1 else float("nan")


def mean_precision(mean: float, se: float) -> dict:
    """Resolution of the arm's mean against zero, not the matched-null rule's power."""
    if not np.isfinite(se) or se <= 0:
        return {"mde_bp_per_day": None, "power_at_plus_2": None}
    mde = (Z_ONE_SIDED_95 + Z_POWER_80) * se
    power = 0.5 * (1 - math.erf((Z_ONE_SIDED_95 - 2.0 / se) / math.sqrt(2)))
    return {"mde_bp_per_day": float(mde), "power_at_plus_2": float(power)}


def halves(series: pd.Series, window) -> dict:
    """Split a window into two calendar halves without dropping missing days silently."""
    start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    middle = start + (end - start) / 2
    out = {}
    for label, left, right in (("first", start, middle), ("second", middle + pd.Timedelta(days=1), end)):
        block = series.loc[left:right].dropna()
        out[label] = {
            "window": [left.date().isoformat(), right.date().isoformat()],
            "days": int(len(block)),
            "mean_bp_per_day": float(block.mean() * 1e4) if len(block) else None,
        }
    return out


def evaluate(
    stage,
    panels: dict,
    window,
    *,
    profile,
    horizon_days: int,
    k: int = 8,
    nulls: dict | None = None,
    rule: dict | None = None,
    block_days: int = 5,
    bootstrap: int = 10_000,
    seed: int = 20261213,
    strict_execution_prices: bool = False,
) -> dict:
    """Evaluate each arm against its own matched-null band on one frozen window."""
    started = time.perf_counter()
    rule = dict(DEFAULT_RULE if rule is None else rule)
    required_beats(rule, k)
    eligible = stage.eligible
    report = {}
    for name, panel in panels.items():
        panel_eligible = eligible.reindex(index=panel.index, columns=panel.columns)
        if panel_eligible.isna().any().any():
            raise ValueError(f"eligible mask for {name!r} does not cover the panel axes")
        band = nulls.get(name) if nulls else None
        if band is None:
            band = {shift: null_panel(panel, panel_eligible, shift) for shift in range(1, k + 1)}
        if set(band) != set(range(1, k + 1)):
            raise ValueError(f"nulls for {name!r} must contain exactly shifts 1..{k}")

        arm_returns = account(stage, panel, window, profile=profile,
                              strict_execution_prices=strict_execution_prices)
        band_returns = {
            shift: account(stage, value, window, profile=profile,
                           strict_execution_prices=strict_execution_prices)
            for shift, value in band.items()
        }

        index = arm_returns.index
        for value in band_returns.values():
            index = index.intersection(value.index)
        arm = arm_returns.reindex(index) * 1e4
        frame = pd.DataFrame({shift: value.reindex(index) * 1e4 for shift, value in band_returns.items()})
        band_means = frame.mean()
        band_sd = float(band_means.std(ddof=1))
        net = float(arm.mean())
        z = (net - float(band_means.mean())) / band_sd if band_sd > 0 else None
        beats = int((band_means < net).sum())

        arm_half = halves(arm_returns, window)
        band_half = {shift: halves(value, window) for shift, value in band_returns.items()}
        per_half = {}
        for label in arm_half:
            medians = [row[label]["mean_bp_per_day"] for row in band_half.values()]
            valid = [value for value in medians if value is not None]
            median = float(np.median(valid)) if valid else None
            arm_level = arm_half[label]["mean_bp_per_day"]
            per_half[label] = {
                "arm": arm_half[label],
                "band_median": median,
                "arm_above_band_median": bool(arm_level is not None and median is not None and arm_level > median),
            }

        se = block_se(arm, block=block_days, draws=bootstrap, seed=seed)
        verdict = decide(
            z,
            beats,
            all(row["arm_above_band_median"] for row in per_half.values()),
            k=k,
            rule=rule,
        )
        report[name] = {
            "net_bp_per_day": net,
            "block_se_bp_per_day": se,
            **mean_precision(net, se),
            "precision_estimand": "single-arm mean against zero, not the power of the matched-null decision rule",
            "band": {
                "k": k,
                "mean_bp_per_day": float(band_means.mean()),
                "sd_bp_per_day": band_sd,
                "min_bp_per_day": float(band_means.min()),
                "max_bp_per_day": float(band_means.max()),
                "means": {int(shift): float(value) for shift, value in band_means.items()},
            },
            "z": z,
            "beats_of_k": [beats, k],
            "required_beats": verdict["required_beats"],
            "empirical_fraction": beats / k,
            "by_half": per_half,
            "checks": verdict["checks"],
            "accepted": verdict["accepted"],
            "days": int(len(arm)),
        }
    return {
        "labels_read": 0,
        "window": list(window),
        "horizon_days": int(horizon_days),
        "nulls_per_arm": k,
        "rule": rule,
        "arms": report,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
