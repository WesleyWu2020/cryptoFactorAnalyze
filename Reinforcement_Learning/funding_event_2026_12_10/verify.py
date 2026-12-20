"""Look-ahead checks: static scan, and a full-versus-cutoff recomputation.

The static scan lists every forbidden construction in this package. The dynamic
check rebuilds the factor from a store truncated at ``cutoff`` and compares it to
the full-history computation on every date at or before the cutoff. A signal that
peeks would move; a signal that does not cannot.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, signal

FORBIDDEN = (
    (r"shift\(\s*-\s*\d", "negative shift"),
    (r"center\s*=\s*True", "centred rolling window"),
    (r"\.bfill\(|fillna\([^)]*method\s*=\s*['\"]bfill", "backward fill"),
    (r"direction\s*=\s*['\"]forward", "forward merge_asof"),
    (r"searchsorted\([^)]*side\s*=\s*['\"]left['\"]\s*\)\s*\+", "look-ahead index bump"),
)


def static_scan(package: Path | None = None) -> dict:
    root = Path(package) if package is not None else Path(__file__).resolve().parent
    hits = []
    for path in sorted(root.glob("*.py")):
        text = path.read_text()
        for number, line in enumerate(text.splitlines(), start=1):
            for pattern, label in FORBIDDEN:
                if re.search(pattern, line):
                    hits.append({"file": path.name, "line": number, "pattern": label,
                                 "text": line.strip()})
    return {"files_scanned": sorted(path.name for path in root.glob("*.py")),
            "hits": hits, "clean": not hits}


def cutoff_recompute(prepared: pd.DataFrame, dates, symbols, cutoff: str) -> dict:
    """Compare a full-history build with a build that only sees events <= cutoff."""
    boundary = pd.Timestamp(cutoff).tz_localize("UTC") if pd.Timestamp(cutoff).tzinfo is None else pd.Timestamp(cutoff)
    truncated = prepared[prepared["funding_time"] <= boundary].copy()
    # Recompute the interval on the truncated stream as a live system would.
    truncated = signal.prepare(truncated)

    full = signal.window_matrices(prepared, dates, symbols)
    cut = signal.window_matrices(truncated, dates, symbols)
    calendar = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    # Compare integer nanoseconds: pandas 3 keeps ``us`` precision on some frames.
    keep = calendar.as_unit("ns").asi8 <= boundary.normalize().as_unit("ns").as_unit("ns").value

    report = {}
    for key in ("score", "daily_mean", "count", "gate"):
        left = full[key].loc[keep]
        right = cut[key].loc[keep]
        if key == "gate":
            mismatch = int((left.to_numpy(dtype=bool) != right.to_numpy(dtype=bool)).sum())
            report[key] = {"cells": int(left.size), "mismatch": mismatch}
        else:
            difference = np.abs(left.to_numpy(dtype=float) - right.to_numpy(dtype=float))
            finite = np.isfinite(difference)
            report[key] = {
                "cells": int(left.size),
                "compared": int(finite.sum()),
                "max_abs_difference": float(np.nanmax(difference)) if finite.any() else 0.0,
                "nan_mismatch": int((np.isfinite(left.to_numpy(dtype=float))
                                     != np.isfinite(right.to_numpy(dtype=float))).sum()),
            }
    return {"cutoff": boundary.isoformat(), "dates_compared": int(keep.sum()), "metrics": report}


def execute(out_dir: Path | None = None) -> dict:
    out = Path(out_dir) if out_dir is not None else common.AUDITS / "lookahead"
    out.mkdir(parents=True, exist_ok=True)
    events = signal.load_events()
    prepared = signal.prepare(events)
    symbols = sorted(events["instrument"].unique())
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")

    report = {
        "static": static_scan(),
        "dynamic": [
            cutoff_recompute(prepared, dates, symbols, "2024-06-30 23:50:00"),
            cutoff_recompute(prepared, dates, symbols, "2024-09-30 23:50:00"),
        ],
    }
    report["clean"] = bool(report["static"]["clean"]) and all(
        entry["metrics"]["score"]["max_abs_difference"] == 0.0
        and entry["metrics"]["score"]["nan_mismatch"] == 0
        and entry["metrics"]["gate"]["mismatch"] == 0
        for entry in report["dynamic"])
    common.dump(out / "lookahead.json", report)
    return report
