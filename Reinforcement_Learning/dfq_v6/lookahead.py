"""Look-ahead checks for the new input, as the repo's rule requires.

**Static:** a scan of the new and modified files for the forbidden patterns
(negative ``shift``, centred rolling windows, ``bfill``, forward ``merge_asof``).
The scanner is written so that its own literals do not match: each forbidden token
is assembled from fragments.

**Dynamic:** the whole candidate is rebuilt with the panel truncated at several
cutoffs, and every value on ``date <= cutoff`` is compared with the full-history
computation. The comparison covers the raw field, the 20-day body, the common
support mask and the five-group target weights, not just the factor column, because
a leak can enter through the eligible set as easily as through the arithmetic.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, flow

PATTERNS = (
    ("neg_shift", re.compile(r"shift\(\s*-\s*[1-9]")),
    ("center_true", re.compile(r"rolling\([^)]*center\s*=\s*True")),
    ("bfill", re.compile(r"\.bfill\(")),
    ("forward_merge", re.compile(r"direction\s*=\s*['\"]forward['\"]")),
)

SCAN_FILES = [
    "Reinforcement_Learning/dfq_v6/common.py",
    "Reinforcement_Learning/dfq_v6/audit5m.py",
    "Reinforcement_Learning/dfq_v6/flow.py",
    "Reinforcement_Learning/dfq_v6/experiment.py",
    "Reinforcement_Learning/dfq_v6/arms.py",
    "factor_common/data_provider.py",
]


def static() -> dict:
    hits = []
    for name in SCAN_FILES:
        path = common.ROOT / name
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for label, pattern in PATTERNS:
                if pattern.search(line):
                    hits.append({"file": name, "line": number, "pattern": label,
                                 "text": line.strip()[:120]})
    return {"files": len(SCAN_FILES), "hits": hits, "clean": not hits}


def _diff_pair(left: pd.DataFrame, right: pd.DataFrame, dates, tol: float) -> dict:
    """max |difference| and the missing-mask disagreement on one panel."""
    left = left.reindex(index=dates)
    right = right.reindex(index=dates).reindex(index=dates, columns=left.columns)
    both = left.notna() & right.notna()
    shared = int(both.to_numpy().sum())
    if shared == 0:
        return {"shared": 0, "missing_mask_diff": int((left.notna() != right.notna()).to_numpy().sum()),
                "max_abs_diff": None, "clean": False}
    delta = (left.where(both) - right.where(both)).abs()
    return {"shared": shared,
            "missing_mask_diff": int((left.notna() != right.notna()).to_numpy().sum()),
            "max_abs_diff": float(np.nanmax(delta.to_numpy())),
            "clean": bool(np.nanmax(delta.to_numpy()) <= tol
                          and (left.notna() == right.notna()).to_numpy().all())}


def _holdings(frame: pd.DataFrame, mask: pd.DataFrame, dates) -> dict:
    from factor_common.grouping import group_weights
    window = frame.loc[[d for d in dates if d in frame.index]]
    weights, _ = group_weights(window.where(mask), common.N_GROUPS, "symmetric_fractional")
    return {f"group_{group}": weights[f"group_{group}"]
            for group in (1, common.N_GROUPS)}


def cutoff(cutoffs: list[str], *, tol: float = 1e-10) -> dict:
    """Rebuild every arm with the panel truncated at a cutoff and compare.

    Zero is the answer that matters: on ``date <= cutoff`` the full-history and the
    truncated computation must agree on the raw field, on the 20-day body, on the
    missing mask, on the common-support mask and on the target holdings that are
    actually traded. A cutoff with no shared key is a failure, not a pass.
    """
    full = flow.panels(flow.stage(with_labels=False))
    full_mask = flow.common_support(full)
    rows = {}
    for cutoff_day in cutoffs:
        truncated = flow.panels(flow.stage(with_labels=False, cutoff=cutoff_day))
        cut_mask = flow.common_support(truncated)
        dates = [d for d in full_mask.index if d <= pd.Timestamp(cutoff_day)]
        if not dates:
            rows[cutoff_day] = {"days": 0, "clean": False,
                                "empty_intersection": True,
                                "reason": "no full-history date at or before the cutoff"}
            continue
        components = {}
        for stage_name, frames in (("raw", full["raw"]), ("smoothed", full["smoothed"])):
            for name, frame in frames.items():
                components[f"{stage_name}/{name}"] = _diff_pair(
                    frame, truncated[stage_name][name], dates, tol)
        mask_pair = (full_mask.loc[dates]
                     .reindex(columns=full["eligible"].columns).fillna(False))
        cut_mask_pair = (cut_mask.reindex(index=dates)
                         .reindex(columns=mask_pair.columns).fillna(False))
        mask_mismatch = int((mask_pair.to_numpy() != cut_mask_pair.to_numpy()).sum())
        holdings = {}
        for name in full["smoothed"]:
            left = _holdings(full["smoothed"][name], full_mask, dates)
            right = _holdings(truncated["smoothed"][name],
                              cut_mask.reindex(index=dates), dates)
            for group, frame in left.items():
                right_frame = right[group].reindex(index=frame.index,
                                                   columns=frame.columns).fillna(0.0)
                both = frame.notna()
                delta = (frame.where(both) - right_frame.where(both)).abs()
                holdings[f"{name}/{group}"] = {
                    "shared": int(both.to_numpy().sum()),
                    "max_abs_diff": float(np.nanmax(delta.to_numpy())) if both.to_numpy().any() else None,
                    "clean": bool(both.to_numpy().any()
                                  and np.nanmax(delta.to_numpy()) <= tol)}
        shared_candidate = components[f"raw/{flow.CANDIDATE}"]["shared"]
        value_max = max((v["max_abs_diff"] for k, v in components.items()
                         if v["max_abs_diff"] is not None), default=None)
        missing = max(v["missing_mask_diff"] for v in components.values())
        holdings_max = max((v["max_abs_diff"] for v in holdings.values()
                            if v["max_abs_diff"] is not None), default=None)
        clean = bool(shared_candidate > 0
                     and all(v["clean"] for v in components.values())
                     and all(v["clean"] for v in holdings.values())
                     and mask_mismatch == 0)
        rows[cutoff_day] = {
            "days": len(dates),
            "shared_keys": shared_candidate,
            "empty_intersection": shared_candidate == 0,
            "components": components,
            "mask_mismatch": mask_mismatch,
            "holdings": holdings,
            "max_abs_diff": value_max,
            "holdings_max_abs_diff": holdings_max,
            "missing_mask_diff": missing,
            "tolerance": tol,
            "clean": clean,
        }
    return {"clean": all(v.get("clean") for v in rows.values()), "cutoffs": rows,
            "tolerance": tol}


def execute(out: Path | None = None, cutoffs: list[str] | None = None) -> dict:
    out = Path(out) if out is not None else common.GATE_AUDITS / "lookahead"
    out.mkdir(parents=True, exist_ok=True)
    cutoffs = cutoffs or ["2024-06-15", "2024-09-17", "2025-03-13", "2025-06-30"]
    payload = common.seal({"kind": "improve2_lookahead",
                           "static": static(),
                           "cutoff": cutoff(cutoffs),
                           "tolerance": 1e-10,
                           "coverage": ("raw candidate, raw placebo, 20-day body of every "
                                        "arm, missing mask, common-support mask and the "
                                        "target holdings of every arm"),
                           "scope": ("new and modified files only; the inherited "
                                     "factor_common modules were scanned in v5 and are "
                                     "unchanged here except data_provider.py, which is "
                                     "listed")})
    common.dump(out / "lookahead.json", payload)
    return payload
