"""Label-free gates. Nothing here touches ``stage.labels``.

The point of running these before the ledger is that a coverage, warmup, PIT or
look-ahead failure should be able to stop the round without spending its single
label look. Every function takes a label-free stage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import panels as prior_panels
from Reinforcement_Learning.candspace_2026_12_10 import verify as prior_verify
from Reinforcement_Learning.dfq_v2 import variants, windows

from . import common

TOLERANCE = 1e-10


def stage_for(*, with_labels: bool, cutoff: str | None = None, cache: int = 8):
    scoped = variants.with_stages(
        common.load(common.V3 / "residual_anchor" / "variant.json"),
        {common.STAGE: list(common.WINDOW)})
    if cutoff is not None:
        scoped["stages"][common.STAGE] = [common.WINDOW[0], cutoff]
    return windows.stage_for(scoped, common.DATA, common.STAGE, tuple(scoped["stages"][common.STAGE]),
                             with_labels=with_labels, cache=cache)


def coverage(stage) -> dict:
    """PIT coverage, warmup and cross-section support for every candidate."""
    dates = common.score_dates(stage.open.index)
    if not len(dates):
        raise RuntimeError("no scorable date in the window")
    eligible = stage.eligible.loc[dates]
    built = prior_panels.build(stage)
    rows = {}
    for name in common.CANDIDATE_NAMES:
        values = built[name].reindex(index=dates, columns=stage.open.columns)
        finite = np.isfinite(values.to_numpy(dtype=float)) & eligible.to_numpy(dtype=bool)
        first = values.index[np.isfinite(values.to_numpy(dtype=float)).any(axis=1)]
        cross = (np.isfinite(values.to_numpy(dtype=float)) & eligible.to_numpy(dtype=bool)).sum(axis=1)
        rows[name] = {
            "raw_coverage": float(finite.sum() / max(eligible.to_numpy(dtype=bool).sum(), 1)),
            "finite_coin_days": int(finite.sum()),
            "eligible_coin_days": int(eligible.to_numpy(dtype=bool).sum()),
            "first_finite_date": first[0].date().isoformat() if len(first) else None,
            "days_below_min_cross_section": int((cross < common.MIN_CROSS_SECTION).sum()),
            "median_cross_section": float(np.median(cross)),
        }
    return {"window": list(common.WINDOW), "scorable_dates": int(len(dates)),
            "first_scorable": dates[0].date().isoformat(),
            "last_scorable": dates[-1].date().isoformat(),
            "columns": int(stage.open.shape[1]),
            "eligible_coin_days": int(eligible.to_numpy(dtype=bool).sum()),
            "candidates": rows}


def cutoffs() -> dict:
    """Full-versus-cutoff recomputation on the pooled window, without labels."""
    full_stage = stage_for(with_labels=False, cache=16)
    full = prior_panels.build(full_stage)
    report = []
    for cutoff in ("2024-12-31", "2025-06-30"):
        cut_stage = stage_for(with_labels=False, cutoff=cutoff, cache=16)
        cut = prior_panels.build(cut_stage)
        boundary = pd.Timestamp(cutoff)
        keep = full_stage.open.index <= boundary
        shared = [column for column in full_stage.open.columns if column in set(cut_stage.open.columns)]
        excluded = [column for column in full_stage.open.columns if column not in set(shared)]
        rows = {}
        for name in common.CANDIDATE_NAMES:
            left = full[name].loc[keep].to_numpy(dtype=float)
            right = cut[name].reindex(index=full_stage.open.index[keep],
                                      columns=full_stage.open.columns).to_numpy(dtype=float)
            difference = np.abs(left - right)
            finite = np.isfinite(difference)
            rows[name] = {
                "max_abs_difference": float(np.nanmax(difference)) if finite.any() else 0.0,
                "nan_mask_mismatch": int((np.isfinite(left) != np.isfinite(right)).sum()),
            }
        report.append({"cutoff": cutoff, "dates_compared": int(keep.sum()),
                       "columns_compared": len(shared), "columns_excluded": excluded,
                       "candidates": rows})
    clean = all(row["max_abs_difference"] <= TOLERANCE and row["nan_mask_mismatch"] == 0
                for entry in report for row in entry["candidates"].values())
    return {"cutoffs": report, "clean": bool(clean), "tolerance": TOLERANCE}


def static() -> dict:
    scans = {package: prior_verify.static_scan(package=Path(package)) for package in (
        "Reinforcement_Learning/candspace_2026_12_10",
        "Reinforcement_Learning/candspace_fix_2026_12_10",
        "Reinforcement_Learning/candspace_sample_2026_12_10",
    )}
    return {"packages": scans, "clean": all(item["clean"] for item in scans.values()),
            "hits": [hit for item in scans.values() for hit in item["hits"]]}


def execute() -> dict:
    stage = stage_for(with_labels=False, cache=16)
    report = {"coverage": coverage(stage), "cutoffs": cutoffs(), "static": static()}
    report["passed"] = bool(
        report["static"]["clean"]
        and report["cutoffs"]["clean"]
        and all(row["raw_coverage"] >= common.REGISTRATION["min_coverage"]
                for row in report["coverage"]["candidates"].values()))
    common.dump(common.AUDITS / "gates.json", report)
    return report
