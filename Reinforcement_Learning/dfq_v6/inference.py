"""Paired inference for the v6 ledger: real dates, fold seams respected, arms
resampled together.

The v6 ledger used ``dfq_v4.power.paired`` per comparison, which resamples each
comparison on its own draws and reports a single interval. Three things are wrong
for this design and are fixed here:

* **synchronised controls** — one set of block positions is drawn per segment and
  reused for every arm, so the candidate is compared with all direct controls on
  the same resampled days and a simultaneous lower bound across them is meaningful;
* **no degenerate pass** — a segment that offers fewer than two block starts cannot
  vary under resampling, and an interval whose draws are all equal is not evidence.
  Either case returns ``insufficient`` instead of a zero-width interval that would
  read as a pass;
* **power stated on its own object** — daily-difference volatility, the pilot
  sample-mean SE and the planned-endpoint SE are reported separately, and a
  planning sample size is only ever quoted with the assumption it rests on.

Calendar days are the only resampling unit: a missing day stays a missing day
inside its segment, and no block is ever drawn across a fold seam.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v4.power import block_se, mde, power_for

BP = 1e4
MIN_BLOCK_STARTS = 2


def utc_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Canonical UTC date keys, with one row per booking day."""
    dates = pd.to_datetime(frame.index, utc=True, errors="raise").normalize().tz_localize(None)
    if dates.has_duplicates or dates.hasnans:
        raise ValueError("expected one row per valid UTC booking date")
    return frame.set_axis(dates).sort_index()


def segment_parts(data, segments):
    return [data.loc[pd.Timestamp(start):pd.Timestamp(end)] for start, end in segments]


def _segment_windows(frame: pd.DataFrame, segments) -> list[dict]:
    out = []
    for (start, end), window in zip(segments, segment_parts(frame, segments), strict=True):
        window = window[window.notna().any(axis=1)]
        if window.empty:
            out.append({"segment": [str(start), str(end)], "calendar": pd.DatetimeIndex([]),
                        "values": {}, "degenerate": True})
            continue
        calendar = pd.date_range(window.index.min(), window.index.max(), freq="D")
        out.append({
            "segment": [str(start), str(end)],
            "calendar": calendar,
            "values": {column: window[column].reindex(calendar).to_numpy(dtype=float)
                       for column in frame.columns},
            "degenerate": False,
        })
    return out


def _plan(windows: list[dict], block: int, draws: int, rng) -> list[tuple[dict, np.ndarray]]:
    plans = []
    for window in windows:
        n = len(window["calendar"])
        if window["degenerate"] or n - block + 1 < MIN_BLOCK_STARTS:
            window["degenerate"] = True
            continue
        per = int(np.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=(draws, per))
        index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
        plans.append((window, index))
    return plans


def _draw_means(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    sampled = values[index]
    count = np.isfinite(sampled).sum(axis=1)
    out = np.full(index.shape[0], np.nan)
    keep = count > 0
    out[keep] = np.nansum(sampled[keep], axis=1) / count[keep]
    return out


def _pool(draws: list[np.ndarray], paired_days: list[int]) -> np.ndarray:
    """Weight each segment by its own observed paired-day count."""
    matrix = np.vstack(draws)
    keep = np.isfinite(matrix).all(axis=0)
    weights = np.asarray(paired_days, dtype=float)
    return (matrix[:, keep] * weights[:, None]).sum(axis=0) / weights.sum()


def fold_points(diff: pd.Series, segments) -> dict:
    return {
        f"fold{position}": {"days": len(part.dropna()),
                            "mean_bp": float(part.mean()) * BP if part.notna().any() else None}
        for position, part in enumerate(segment_parts(diff, segments))
    }


def paired_controls(frame: pd.DataFrame, *, candidate: str, direct: list[str],
                    placebos: list[str], segments, block: int = 5,
                    draws: int = 10000, seed: int = 20261210, alpha: float = 0.05,
                    target_bp: float = 2.0, planned_days: int | None = None) -> dict:
    """Use the same UTC block positions for each comparison's finite paired days."""
    segments = sorted(tuple(pd.to_datetime(day, utc=True).date().isoformat() for day in segment)
                      for segment in segments)
    if (not segments or any(a > b for a, b in segments)
            or any(left[1] >= right[0] for left, right in zip(segments, segments[1:]))):
        raise ValueError("expected non-overlapping, non-empty date segments")
    if block < 1 or draws < 2 or not 0 < alpha < 0.5 or target_bp <= 0:
        raise ValueError("invalid block, draws, alpha or planning target")
    if planned_days is not None and planned_days <= 0:
        raise ValueError("planned_days must be positive")

    direct = list(dict.fromkeys(direct))
    names = list(dict.fromkeys(name for name in direct + placebos
                              if name in frame and name != candidate))
    frame = pd.concat(segment_parts(utc_frame(frame), segments))
    diff = pd.DataFrame(index=frame.index)
    if candidate in frame:
        diff = frame[names].rsub(frame[candidate], axis=0).replace([np.inf, -np.inf], np.nan)
    windows = _segment_windows(diff, segments)
    plans = _plan(windows, block, draws, np.random.default_rng(seed))
    family = len(direct)
    comparisons = {}

    for name in diff.columns if plans else ():
        series = diff[name]
        finite = series.dropna()
        n = len(finite)
        parts = segment_parts(series, segments)
        paired_days = [int(part.count()) for part in parts]
        # Never estimate an interval from a subset that omits a requested segment.
        pooled = np.array([])
        if len(plans) == len(windows) and min(paired_days) >= 2:
            resampled = [_draw_means(window["values"][name], index) for window, index in plans]
            pooled = _pool(resampled, paired_days)
        plug = block_se(parts, segments, block=block)
        se_block = plug.get("se_bp")
        se_boot = float(pooled.std(ddof=1)) * BP if len(pooled) > 1 else None
        degenerate = len(pooled) < 2 or bool(np.allclose(pooled, pooled[0]))
        sufficient = n >= 2 * block and not degenerate and bool(se_block)
        endpoint_days = planned_days if planned_days is not None else n
        se_endpoint = se_block * float(np.sqrt(n / endpoint_days)) if sufficient else None
        se_main = se_block if sufficient else None
        current_mde = mde(se_main, alpha=alpha)["mde_bp"]
        test_alpha = alpha / family if name in direct else alpha
        dates = finite.index.strftime("%Y-%m-%d")
        entry = {
            "status": "evaluated" if sufficient else "insufficient",
            "valid_days": n, "days": n, "blocks": plug["blocks"],
            "bootstrap_paired_days": sum(paired_days) if len(pooled) else 0,
            "paired_dates_sha256": hashlib.sha256("\n".join(dates).encode()).hexdigest(),
            "first_date": dates[0] if n else None, "last_date": dates[-1] if n else None,
            "point_bp": float(finite.mean()) * BP if n else None,
            "low_bp": float(np.percentile(pooled, 100 * alpha)) * BP if sufficient else None,
            "high_bp": float(np.percentile(pooled, 100 * (1 - alpha))) * BP if sufficient else None,
            "se_boot_bp": se_boot, "se_block_bp": se_block,
            "block_sd_bp": plug.get("block_sd_bp"),
            "draws_used": len(pooled), "folds": fold_points(series, segments),
            "degenerate_resampling": degenerate,
            "sigma_daily_bp": float(finite.std(ddof=1)) * BP if n > 1 else None,
            "se_pilot_bp": se_main, "planning_se_estimator": "non_overlapping_block",
            "planned_days": endpoint_days, "se_endpoint_bp": se_endpoint,
            "mde_bp": current_mde, "mde_endpoint_bp": mde(se_endpoint, alpha=alpha)["mde_bp"],
            "mde_gate_endpoint_bp": mde(se_endpoint, alpha=test_alpha)["mde_bp"],
            "n_needed": n * (current_mde / target_bp) ** 2 if current_mde is not None else None,
            "n_needed_note": ("planning estimate only: matched N x (MDE/target)^2, "
                              "assuming unchanged daily volatility and dependence"),
        }
        if name in direct:
            entry["simultaneous_low_bp"] = (
                float(np.percentile(pooled, 100 * test_alpha)) * BP if sufficient else None)
            entry["simultaneous_family"] = family
        if sufficient:
            power = power_for(target_bp, se_endpoint, alpha=alpha)
            gate_power = power_for(target_bp, se_endpoint, alpha=test_alpha)
            floor_power = power_for(target_bp, se_endpoint, alpha=test_alpha, floor_bp=target_bp)
            entry["power"] = {
                "target_bp": target_bp,
                "detect_zero_at_target": power["detect_vs_zero"],
                "advance_probability_return_gate_only": gate_power["detect_vs_zero"],
                "prove_floor_at_target": floor_power["prove_at_least"],
                "effect_for_80pct_above_floor_bp": floor_power["mde_above_floor_bp"],
                "note": ("Normal planning approximation at the endpoint. The return gate "
                         "uses the family-adjusted alpha for direct controls. Probabilities "
                         "do not include selection or the three-of-four condition."),
            }
        comparisons[name] = entry

    missing = [name for name in direct if name not in diff.columns]
    degraded = [name for name in direct if name in comparisons
                and comparisons[name]["status"] != "evaluated"]
    reason = None
    if not direct or missing:
        reason = f"missing registered direct controls or candidate: {missing}"
    elif not plans:
        reason = "no segment offers two block starts; a single block resamples to itself"
    elif degraded:
        reason = f"degenerate or insufficient paired resampling for: {', '.join(degraded)}"
    return {
        "status": "evaluated" if reason is None else "insufficient",
        "reason": reason, "block_days": block,
        "segments": [w["segment"] for w in windows],
        "degenerate_segments": [w["segment"] for w in windows if w["degenerate"]],
        "comparisons": comparisons, "direct": direct,
        "placebo": {name: comparisons[name] for name in placebos if name in comparisons},
        "placebo_evidence": {name: comparisons.get(name, {}).get("status", "insufficient")
                             for name in placebos},
        "synchronised": True,
        "tolerance": {"percentile": "numpy 'linear'", "draws": int(draws), "seed": int(seed)},
        "simultaneous": {"method": "bonferroni", "family": family, "one_sided_alpha": alpha},
        "notes": [
            "Point estimates, SE and intervals share the finite paired UTC dates. "
            "Blocks do not cross registered segment boundaries; missing days stay missing.",
            "Main MDE and endpoint planning use the non-overlapping block SE. "
            "The percentile interval uses the moving-block draws; their SD is diagnostic.",
        ],
    }
