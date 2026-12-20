"""Look-ahead checks: a static scan and a full-versus-cutoff recomputation.

The static scan lists every forbidden construction in this package. The dynamic
check rebuilds every candidate panel from a store truncated at a cutoff and
compares it to the full-history build on the dates at or before the cutoff. A
panel that peeked would move; one that does not cannot.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v2 import windows

from . import common, panels

FORBIDDEN = (
    (r"shift\(\s*-\s*\d", "negative shift"),
    (r"center\s*=\s*True", "centred rolling window"),
    (r"\.bfill\(|fillna\([^)]*method\s*=\s*['\"]bfill", "backward fill"),
    (r"direction\s*=\s*['\"]forward", "forward merge_asof"),
    (r"searchsorted\([^)]*side\s*=\s*['\"]left['\"]\s*\)\s*\+", "look-ahead index bump"),
)

# A truncated build has fewer columns, so pandas runs its rolling kernels over
# frames of a different width and the last bits can differ. The panels are
# return-scale (~1e-2); a leak would move them by orders of magnitude more than
# this tolerance, which sits four decades above the observed noise and eight
# below anything economically meaningful. Exact NaN-mask agreement is still
# required, and that is the structural check: a peeking panel changes which
# cells are finite, not just their low-order bits.
TOLERANCE = 1e-10


def static_scan(package: Path | None = None) -> dict:
    root = Path(package) if package is not None else Path(__file__).resolve().parent
    hits = []
    for path in sorted(root.glob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            for pattern, label in FORBIDDEN:
                if re.search(pattern, line):
                    hits.append({"file": path.name, "line": number, "pattern": label,
                                 "text": line.strip()})
    return {"files_scanned": sorted(path.name for path in root.glob("*.py")),
            "hits": hits, "clean": not hits}


def cutoff_recompute(variant: dict, cutoff: str) -> dict:
    full_stage = windows.stage_for(variant, common.DATA, "train",
                                   ("2024-01-01", "2024-12-31"), cache=16)
    cut_stage = windows.stage_for(variant, common.DATA, "train",
                                  ("2024-01-01", cutoff), cache=16)
    full = panels.build(full_stage)
    cut = panels.build(cut_stage)
    boundary = pd.Timestamp(cutoff)
    keep = full_stage.open.index <= boundary
    shared = [column for column in full_stage.open.columns if column in set(cut_stage.open.columns)]
    excluded = [column for column in full_stage.open.columns if column not in set(shared)]

    report = {}
    for name in common.CANDIDATE_NAMES:
        left = full[name].loc[keep].to_numpy(dtype=float)
        right = cut[name].reindex(index=full_stage.open.index[keep],
                                  columns=full_stage.open.columns).to_numpy(dtype=float)
        difference = np.abs(left - right)
        finite = np.isfinite(difference)
        report[name] = {
            "cells": int(left.size),
            "compared": int(finite.sum()),
            "max_abs_difference": float(np.nanmax(difference)) if finite.any() else 0.0,
            "nan_mask_mismatch": int((np.isfinite(left) != np.isfinite(right)).sum()),
        }
    return {"cutoff": boundary.isoformat(), "dates_compared": int(keep.sum()),
            "columns_compared": len(shared), "columns_excluded": excluded,
            "candidates": report}


def execute(out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.AUDITS / "lookahead"
    out.mkdir(parents=True, exist_ok=True)
    variant = common.load(common.V3 / "residual_anchor" / "variant.json")
    report = {
        "static": static_scan(),
        "dynamic": [cutoff_recompute(variant, "2024-06-30"),
                    cutoff_recompute(variant, "2024-09-30")],
    }
    report["clean"] = bool(report["static"]["clean"]) and all(
        entry["candidates"][name]["max_abs_difference"] <= TOLERANCE
        and entry["candidates"][name]["nan_mask_mismatch"] == 0
        for entry in report["dynamic"] for name in common.CANDIDATE_NAMES)
    report["tolerance"] = TOLERANCE
    common.dump(out / "lookahead.json", report)
    return report
