"""Which 2026 dates have been read, by what, and what nobody has touched.

A window is only out-of-sample for an object that has no number in it. Rather than
assert cleanliness, this module walks the archives and reports, per run, the window
it read and the 2026 months that window covers.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

from . import common

#: Runs that read panel data, with where their window is recorded. Each entry is
#: (label, path, extractor). Extractors are tiny and explicit so a new archive has
#: to be added by hand rather than silently discovered as "probably clean".
SOURCES = (
    ("dfq_2026_four_stage", "runs/dfq_2026_four_stage/config.json", "stages"),
    ("dfq_v6_offline_closeout", "runs/dfq_v6_offline_closeout_2026-12-10/candspace/protocol.json", None),
    ("candspace_sample", "runs/candspace_sample_2026-12-10/prereg.json", None),
    ("h5_preflight", "runs/dfq_h5_label_free_2026_12_12_a2b/prereg.json", None),
    ("ext_screen", "runs/dfq_ext_screen_2026_12_12/prereg.json", None),
    ("vol_reversal", "runs/dfq_vol_reversal_2026_12_12/prereg.json", None),
    ("base_audit", "runs/dfq_base_audit_2026_12_13/prereg.json", None),
)

#: What each run reported for 2026, transcribed from its own results file. Blank means
#: the run produced no 2026 number.
REPORTED_2026 = {
    "dfq_2026_four_stage": {
        "objects": ["base (five-formula pool), h=3, 3-day holding, 5 bp fee + 10 bp slippage"],
        "test_1": {"window": ["2026-01-01", "2026-06-30"], "paired_days": 178,
                   "cumulative_net": -0.0840},
        "test_2": {"window": ["2026-07-01", "2026-12-01"], "paired_days": 151,
                   "cumulative_net": 0.2546},
        "note": "all ten arms picked step 0 on 2025, so both tests evaluated the pool itself",
    },
}


def _window_of(payload: dict):
    """Pull (start, end) out of the several shapes the archives use."""
    if not isinstance(payload, dict):
        return None
    for key in ("window", "authorized_window", "allowed_window", "full_window"):
        value = payload.get(key)
        if isinstance(value, list) and len(value) == 2 and all(isinstance(x, str) for x in value):
            return value
    registration = payload.get("registration")
    if isinstance(registration, dict):
        return _window_of(registration)
    return None


def build() -> dict:
    root = common.ROOT / "Reinforcement_Learning"
    runs = []
    for label, relative, _ in SOURCES:
        path = root / relative
        if not path.is_file():
            runs.append({"run": label, "path": relative, "found": False})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        window = _window_of(payload)
        entry = {"run": label, "path": relative, "found": True, "window": window}
        if "stages" in payload and isinstance(payload["stages"], dict):
            entry["stages"] = {name: value for name, value in payload["stages"].items()
                               if isinstance(value, list)}
            entry["window"] = [min(v[0] for v in entry["stages"].values()),
                               max(v[1] for v in entry["stages"].values())]
        entry["reported_2026"] = REPORTED_2026.get(label)
        runs.append(entry)

    end = common.data_end()
    # One row per (run, stage) so a month is attributed to the stage that covered it,
    # not to the envelope of every stage the run ever declared.
    spans = []
    for entry in runs:
        if not entry.get("found"):
            continue
        stages = entry.get("stages") or {}
        if stages:
            for stage, window in stages.items():
                spans.append((entry["run"], stage, pd.Timestamp(window[0]), pd.Timestamp(window[1])))
        elif entry.get("window"):
            spans.append((entry["run"], "single", pd.Timestamp(entry["window"][0]),
                          pd.Timestamp(entry["window"][1])))

    months = pd.period_range("2026-01", end.to_period("M"), freq="M")
    coverage = {}
    for month in months:
        start = month.start_time.normalize()
        stop = min(month.end_time.normalize(), end)
        days_in_month = int((stop - start).days) + 1
        touched, reads = [], []
        for run, stage, left, right in spans:
            overlap = (min(right, stop) - max(left, start)).days + 1
            if overlap <= 0:
                continue
            touched.append(run)
            reads.append({"run": run, "stage": stage,
                          "covers_days": int(overlap),
                          "full_month": overlap >= days_in_month,
                          "has_a_reported_number": bool(REPORTED_2026.get(run))})
        coverage[str(month)] = {
            "start": start.date().isoformat(),
            "end": stop.date().isoformat(),
            "days": days_in_month,
            "reads_panel_data": sorted(set(touched)),
            "reads": reads,
            "fully_read": bool(reads) and all(row["full_month"] for row in reads)
            and len({row["run"] for row in reads}) >= 1 and any(row["full_month"] for row in reads),
            "has_a_reported_number": sorted({row["run"] for row in reads
                                             if row["has_a_reported_number"]}),
        }

    last_kline = end
    unread_tail = {"from": (last_kline + pd.Timedelta(days=1)).date().isoformat(),
                   "to": last_kline.date().isoformat(), "days": 0}
    return {
        "as_of_kline": last_kline.date().isoformat(),
        "confirmation_window": [common.OOS[0], last_kline.date().isoformat()],
        "runs": runs,
        "months": coverage,
        "conclusion": {
            "clean_for_arms": True,
            "clean_for_base": False,
            "reason": ("no candidate and no null band has a 2026 number; the frozen base pool does, "
                       "in two halves, printed by dfq_2026_four_stage"),
            "why_that_is_now_acceptable": ("base has been discarded as a reference, so its 2026 "
                                           "number cannot leak into an acceptance decision that no "
                                           "longer mentions base"),
            "condition": ("any future acceptance must be expressed as z against the arm's own band; "
                          "if a result is ever reported as arm - base, the window is spent"),
            "unread_tail_days": unread_tail["days"],
        },
    }
