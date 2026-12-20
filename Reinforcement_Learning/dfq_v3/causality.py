"""Look-ahead checks for a v3 ensemble: static scan plus cutoff replay.

Same two halves as the v2 check, with the scanned file list extended to the v3
package. The dynamic half recomputes the frozen signal with the data truncated
at several UTC dates inside the confirmation window and requires the earlier
part of the panel to be unchanged — so the numbers the report quotes are the
numbers the same code would have produced on those days.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from factor_common.validation import check_cutoff, scan_future_leaks
from ..market import Stage
from ..runner import SOURCE, dump
from ..dfq_v2 import grammar2
from ..dfq_v2.acceptance import ensembles

CUTOFFS = ("2025-03-31", "2025-06-30", "2025-09-30", "2025-11-15")


def _scan_files() -> list[Path]:
    root = Path(SOURCE)
    return sorted([*(root / "dfq_v2").glob("*.py"), *(root / "dfq_v3").glob("*.py")])


def verify(run: Path, data: Path, out: Path) -> dict:
    run = Path(run)
    variant = json.loads((run / "variant.json").read_text())
    grammar = grammar2.make_grammar(variant)
    members = ensembles(run)["dfq"]

    def compute(cutoff):
        stage = Stage(Path(data), variant, "validation", cutoff=cutoff, with_labels=False)
        return stage.values(members, grammar)

    full = compute(None)
    truncated = {pd.Timestamp(day): compute(day) for day in CUTOFFS}
    report = check_cutoff(lambda day: full if day is None else truncated[day], truncated.keys(),
                          atol=1e-10)
    scanned = [str(p) for p in _scan_files()]
    payload = {"static_findings": scan_future_leaks([Path(p) for p in scanned]),
               "dynamic": report, "cutoffs": list(CUTOFFS), "scanned_files": scanned,
               "windows": {"full": variant["stages"]["validation"]},
               "test_window_read": False}
    dump(Path(out), payload)
    return payload
