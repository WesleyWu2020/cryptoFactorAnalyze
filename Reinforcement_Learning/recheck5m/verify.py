"""Static look-ahead scan and dynamic cutoff on the 5m signal itself.

The static scan looks for the four prohibited patterns in every file this
recheck touches. The dynamic check rebuilds the panel with the input truncated
at a cutoff and compares the factor value, the blend and the missing mask on
dates on or before the cutoff. A UTC day's mechanism value uses only that day's
bars, so the expected difference is exactly zero.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, windows
from . import common, data5m, signal

FORBIDDEN = {
    "negative_shift": re.compile(r"\bshift\s*\(\s*-\s*\d"),
    "centered_rolling": re.compile(r"center\s*=\s*True"),
    "back_fill": re.compile(r"\bbfill\s*\("),
    "forward_asof": re.compile(r"direction\s*=\s*[\"']forward[\"']"),
}
SCAN_GLOBS = ("Reinforcement_Learning/recheck5m/*.py", "Reinforcement_Learning/dfq_v4/mech5m.py")


def static_scan() -> dict:
    findings = []
    scanned = []
    for pattern in SCAN_GLOBS:
        for path in sorted(common.ROOT.glob(pattern)):
            scanned.append(str(path.relative_to(common.ROOT)))
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for name, regex in FORBIDDEN.items():
                    if regex.search(line):
                        findings.append({"file": str(path.relative_to(common.ROOT)),
                                         "line": number, "pattern": name, "text": line.strip()})
    return {"scanned": scanned, "forbidden": sorted(FORBIDDEN), "findings": findings,
            "passed": not findings}


def _compare(full: pd.DataFrame, cut: pd.DataFrame, cutoff: pd.Timestamp,
             columns: tuple[str, ...]) -> dict:
    left = full[full["date"] <= cutoff].set_index(["date", "symbol"])
    right = cut[cut["date"] <= cutoff].set_index(["date", "symbol"])
    shared = left.index.intersection(right.index)
    out = {"compared_cells": int(len(shared)), "columns": {}, "missing_mask_equal": None}
    worst = 0.0
    for column in columns:
        if column not in left.columns or column not in right.columns:
            continue
        a = left.loc[shared, column].to_numpy(dtype=float)
        b = right.loc[shared, column].to_numpy(dtype=float)
        finite = np.isfinite(a) | np.isfinite(b)
        diff = np.abs(a[finite] - b[finite])
        maximum = float(diff.max()) if len(diff) else 0.0
        worst = max(worst, maximum)
        out["columns"][column] = {"max_abs_diff": maximum,
                                  "nan_a": int(np.isnan(a).sum()),
                                  "nan_b": int(np.isnan(b).sum())}
    missing_equal = bool((np.isnan(left.loc[shared, "recovery_t"].to_numpy(dtype=float)).sum()
                          == np.isnan(right.loc[shared, "recovery_t"].to_numpy(dtype=float)).sum()))
    out["missing_mask_equal"] = missing_equal
    out["max_abs_diff"] = worst
    return out


def reproduce_v4_panel(panel: pd.DataFrame) -> dict:
    """Assert the rebuilt panel equals the stored v4 panel on the registered columns."""
    if not common.PANEL_2024.is_file():
        return {"available": False}
    stored = pd.read_parquet(common.PANEL_2024)
    left = panel.set_index(["date", "symbol"])[list(data5m.CORE_COLUMNS[2:])]
    right = stored.set_index(["date", "symbol"])[list(data5m.CORE_COLUMNS[2:])]
    shared = left.index.intersection(right.index)
    out = {"available": True, "compared_cells": int(len(shared)),
           "only_in_rebuilt": int(len(left.index) - len(shared)),
           "only_in_stored": int(len(right.index) - len(shared)), "columns": {}}
    worst = 0.0
    for column in left.columns:
        a = left.loc[shared, column].to_numpy(dtype=float)
        b = right.loc[shared, column].to_numpy(dtype=float)
        finite = np.isfinite(a) | np.isfinite(b)
        diff = np.abs(a[finite] - b[finite])
        maximum = float(diff.max()) if len(diff) else 0.0
        worst = max(worst, maximum)
        out["columns"][column] = {"max_abs_diff": maximum}
    out["max_abs_diff"] = worst
    return out


def dynamic_cutoff(panel_full: pd.DataFrame, *, cutoff: str = "2024-09-30",
                   fold: int = 2) -> dict:
    """Rebuild the panel truncated at ``cutoff`` and compare on dates <= cutoff."""
    cutoff_ts = pd.Timestamp(cutoff)
    names = sorted(panel_full["symbol"].unique())
    panel_cut = data5m.build_panel(start=common.WINDOW_2024[0], end=cutoff,
                                   symbols_subset=names)
    panel_cmp = _compare(panel_full, panel_cut, cutoff_ts, data5m.CORE_COLUMNS[2:] + data5m.AUDIT_COLUMNS)

    variant = json.loads((common.V3 / "residual_anchor" / "variant.json").read_text())
    grammar = grammar2.make_grammar(variant)
    fit, score = windows.fold_windows(variant)[fold]
    stage = windows.stage_for(variant, common.DATA, "score", score, cache=32)
    eligible = stage.eligible
    members = json.loads((common.V3 / "residual_anchor" / "folds" / f"fold{fold}" /
                          "search" / "initial_pool.json").read_text())["members"]
    base = stage.values([members], grammar)

    masks_full, cand_full = signal.classify(panel_full, eligible)
    masks_cut, cand_cut = signal.classify(panel_cut, eligible)
    blend_full = signal.blend(base, cand_full, masks_full, eligible)
    blend_cut = signal.blend(base, cand_cut, masks_cut, eligible)

    sample = stage.sample
    sample = sample[eligible.index[sample] <= cutoff_ts]
    a = blend_full.to_numpy(dtype=float)[sample]
    b = blend_cut.to_numpy(dtype=float)[sample]
    finite = np.isfinite(a) | np.isfinite(b)
    blend_diff = float(np.abs(a[finite] - b[finite]).max()) if finite.any() else 0.0
    ca = cand_full.to_numpy(dtype=float)[sample]
    cb = cand_cut.to_numpy(dtype=float)[sample]
    finite = np.isfinite(ca) | np.isfinite(cb)
    cand_diff = float(np.abs(ca[finite] - cb[finite]).max()) if finite.any() else 0.0
    missing_equal = bool((masks_full.missing[sample] == masks_cut.missing[sample]).all())
    triggered_equal = bool((masks_full.triggered[sample] == masks_cut.triggered[sample]).all())
    return {
        "cutoff": cutoff, "fold": fold, "score_window": list(score),
        "compared_days": int(len(sample)), "panel": panel_cmp,
        "blend_max_abs_diff": blend_diff, "candidate_max_abs_diff": cand_diff,
        "missing_mask_equal": missing_equal, "triggered_mask_equal": triggered_equal,
        "pit_consistency": ("eligible/universe/quality masks come from the daily stage and do "
                            "not read the 5m store, so truncation cannot change them."),
    }


def execute(panel_path: Path | None = None, out: Path | None = None) -> dict:
    import sys

    sys.setrecursionlimit(10000)
    out = Path(out) if out is not None else common.AUDITS / "verify"
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(panel_path) if panel_path else data5m.build_panel()
    payload = {
        "static": static_scan(),
        "reproduce_v4_panel": reproduce_v4_panel(panel),
        "dynamic_2024_09_30": dynamic_cutoff(panel, cutoff="2024-09-30", fold=2),
        "test_window_constructed": False,
    }
    common.dump(out / "verify.json", common.seal({"verify": payload}))
    return payload
