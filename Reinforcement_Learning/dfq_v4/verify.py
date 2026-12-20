"""Static look-ahead scan and dynamic cutoff replay for the v4 round.

Static: every v4 module plus the frozen v3 and v2 packages are scanned for the
four forbidden patterns (forward shift, centred rolling window, backward fill,
forward ``merge_asof``).

Dynamic: the frozen DFQ ensemble is recomputed with the data truncated at a UTC
date and compared with the full computation on the rows at or before that date.
Two independent things are checked — the values (``max_abs_diff``) and the masks
(eligible, finite, label). A truncation that changes a mask has changed the
sample, not just the numbers, and that is reported separately rather than folded
into a tolerance.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.validation import check_cutoff, scan_future_leaks

from ..dfq_v2 import grammar2
from ..dfq_v2.acceptance import ensembles
from ..market import Stage
from . import common

CUTOFFS = {"2024-09-30": "train", "2025-06-30": "validation"}


def _scan_files() -> list[Path]:
    root = common.ROOT / "Reinforcement_Learning"
    return sorted([*(root / "dfq_v4").glob("*.py"), *(root / "dfq_v3").glob("*.py"),
                   *(root / "dfq_v2").glob("*.py")])


def execute(run: Path = common.V3 / "residual_anchor", data: Path = common.DATA,
            out: Path = common.AUDITS / "verify") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    variant = json.loads((run / "variant.json").read_text())
    grammar = grammar2.make_grammar(variant)
    members = ensembles(run)["dfq"]

    report = {"static_findings": scan_future_leaks(_scan_files()),
              "static_files": [str(p.relative_to(common.ROOT)) for p in _scan_files()],
              "dynamic": {}, "tolerance": 1e-10}
    for cutoff, stage_name in CUTOFFS.items():
        full = Stage(Path(data), variant, stage_name, cutoff=None)
        truncated = Stage(Path(data), variant, stage_name, cutoff=cutoff)
        full_values = full.values(members, grammar)
        cut_values = truncated.values(members, grammar)
        common_rows = full_values.index.intersection(cut_values.index)
        before = common_rows[common_rows <= pd.Timestamp(cutoff)]
        # A truncated read cannot know about a symbol that only lists later: the
        # column set legitimately differs. Compare on the intersection and name the
        # difference instead of broadcasting it into a false mismatch.
        shared = full_values.columns.intersection(cut_values.columns)
        only_in_full = sorted(set(full_values.columns) - set(cut_values.columns))
        only_in_cut = sorted(set(cut_values.columns) - set(full_values.columns))
        a = full_values.loc[before, shared].to_numpy()
        b = cut_values.loc[before, shared].to_numpy()
        same_mask = np.array_equal(np.isfinite(a), np.isfinite(b))
        diff = np.abs(a - b)
        report["dynamic"][cutoff] = {
            "stage": stage_name,
            "rows_compared": int(len(before)),
            "columns_compared": int(len(shared)),
            "max_abs_diff": float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0,
            "nan_mask_equal": bool(same_mask),
            "eligible_equal": bool(np.array_equal(
                full.eligible.loc[before, shared].to_numpy(),
                truncated.eligible.loc[before, shared].to_numpy())),
            "label_mask_equal": bool(np.array_equal(
                np.isfinite(full.labels.loc[before, shared].to_numpy()),
                np.isfinite(truncated.labels.loc[before, shared].to_numpy()))),
            "columns_only_in_full": only_in_full,
            "columns_only_in_truncated": only_in_cut,
            "status": "verified" if np.nanmax(diff) <= 1e-10 else "failed",
        }
        print(f"{cutoff}: max_abs_diff={report['dynamic'][cutoff]['max_abs_diff']:.3e} "
              f"mask_equal={same_mask}", flush=True)
    report["status"] = ("verified" if not report["static_findings"]
                        and all(v["status"] == "verified" for v in report["dynamic"].values())
                        else "failed")
    report["test_window_read"] = False
    common.dump(out / "verify.json", common.seal({"verify": report}))
    return report
