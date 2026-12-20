"""Look-ahead checks for the frozen v2 ensemble: static scan plus cutoff replay.

The dynamic half recomputes the frozen signal with the data truncated at several
UTC dates inside the *validation* window and requires the earlier part of the
panel to be unchanged. The 2026 window is never touched: the run stays sealed,
so there is no reason to read it for a causality check either.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from factor_common.validation import check_cutoff, scan_future_leaks
from ..market import Stage
from ..runner import SOURCE, dump
from . import grammar2
from .acceptance import ensembles

CUTOFFS = ("2025-03-31", "2025-06-30", "2025-09-30", "2025-11-15")
SCAN = sorted(str(p) for p in (SOURCE / "dfq_v2").glob("*.py"))


def verify(run: Path, data: Path, out: Path) -> dict:
    run = Path(run)
    variant = json.loads((run / "variant.json").read_text())
    grammar = grammar2.make_grammar(variant)
    bundle = ensembles(run)
    members = bundle["dfq"]

    def compute(cutoff):
        stage = Stage(Path(data), variant, "validation", cutoff=cutoff, with_labels=False)
        return stage.values(members, grammar)

    full = compute(None)
    truncated = {pd.Timestamp(day): compute(day) for day in CUTOFFS}
    report = check_cutoff(lambda day: full if day is None else truncated[day], truncated.keys(),
                          atol=1e-10)
    findings = scan_future_leaks([Path(name) for name in SCAN])
    payload = {"static_findings": findings, "dynamic": report,
               "cutoffs": list(CUTOFFS), "scanned_files": SCAN,
               "windows": {"full": variant["stages"]["validation"]},
               "test_window_read": False}
    dump(Path(out), payload)
    return payload
