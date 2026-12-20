"""Unlabelled audit: availability, warmup, coverage, PIT pool, and dedup.

This reads no forward return. It builds the candidate panels on the 2024 grid and
answers: is every formula computable, how fast does it warm up, what share of the
PIT pool does it cover, and which candidates are the same object in disguise.

Deduplication is threefold, as registered: identical parameter signature,
identical daily cross-sectional ordering, and identical five-group assignment.
Duplicate formulas are dropped from the library (the first registered name wins)
and the collapse is recorded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from Reinforcement_Learning.dfq_v2 import grammar2, windows

from . import common, panels


def _signature(item: dict) -> str:
    keys = sorted(k for k in item if k not in ("name", "formula", "role"))
    return "|".join(f"{k}={item[k]}" for k in keys)


def _daily_ordering_equal(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    """Share of days whose cross-sectional ordering and NaN mask agree exactly."""
    a = left.to_numpy(dtype=float)
    b = right.to_numpy(dtype=float)
    same_mask = np.isfinite(a) == np.isfinite(b)
    days = 0
    equal = 0
    for row in range(a.shape[0]):
        mask = np.isfinite(a[row]) & np.isfinite(b[row])
        if mask.sum() < 3:
            continue
        days += 1
        if not same_mask[row].all():
            continue
        ra = rankdata(a[row][mask], method="average")
        rb = rankdata(b[row][mask], method="average")
        if np.array_equal(ra, rb):
            equal += 1
    return {"days": days, "equal_days": equal,
            "share": equal / days if days else None}


def _group_equal(left: pd.DataFrame, right: pd.DataFrame, eligible: pd.DataFrame,
                 groups: int = 5) -> dict:
    a = left.to_numpy(dtype=float)
    b = right.to_numpy(dtype=float)
    mask = eligible.to_numpy(dtype=bool)
    days = 0
    equal = 0
    for row in range(a.shape[0]):
        usable = mask[row] & np.isfinite(a[row]) & np.isfinite(b[row])
        if usable.sum() < groups * 2:
            continue
        days += 1
        ga = _groups(a[row], usable, groups)
        gb = _groups(b[row], usable, groups)
        if np.array_equal(ga, gb):
            equal += 1
    return {"days": days, "equal_days": equal,
            "share": equal / days if days else None}


def _groups(values: np.ndarray, usable: np.ndarray, groups: int) -> np.ndarray:
    out = np.full(values.shape, -1, dtype=int)
    index = np.flatnonzero(usable)
    order = index[np.argsort(-values[index], kind="stable")]
    size = max(1, len(order) // groups)
    for group in range(groups):
        lo = group * size
        hi = len(order) if group == groups - 1 else (group + 1) * size
        out[order[lo:hi]] = group
    return out


def deduplicate(built: dict[str, pd.DataFrame], eligible: pd.DataFrame) -> dict:
    names = list(built)
    signature = {name: _signature(common.CANDIDATE_BY_NAME[name]) for name in names}
    by_signature: dict[str, list[str]] = {}
    for name in names:
        by_signature.setdefault(signature[name], []).append(name)
    signature_duplicates = {key: value for key, value in by_signature.items() if len(value) > 1}

    pairs = {}
    dropped = {}
    keep = []
    for index, name in enumerate(names):
        duplicate_of = None
        for earlier in keep:
            ordering = _daily_ordering_equal(built[earlier], built[name])
            grouping = _group_equal(built[earlier], built[name], eligible)
            same_ordering = ordering["share"] is not None and ordering["share"] >= 0.999
            same_grouping = grouping["share"] is not None and grouping["share"] >= 0.999
            if same_ordering or same_grouping:
                duplicate_of = earlier
                pairs[f"{name}~{earlier}"] = {"ordering": ordering, "grouping": grouping,
                                              "reason": "same_daily_ordering" if same_ordering
                                              else "same_five_group_target"}
                break
        if duplicate_of is None:
            keep.append(name)
        else:
            dropped[name] = duplicate_of
    return {"signature": signature, "signature_duplicates": signature_duplicates,
            "duplicate_pairs": pairs, "dropped": dropped, "kept": keep}


def execute(out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.AUDITS / "data"
    out.mkdir(parents=True, exist_ok=True)
    variant = common.load(common.V3 / "residual_anchor" / "variant.json")
    stage = windows.stage_for(variant, common.DATA, "train",
                              ("2024-01-01", "2024-12-31"), cache=32)
    eligible = stage.eligible
    built = panels.build(stage)

    per_candidate = {}
    for name in common.CANDIDATE_NAMES:
        panel = built[name]
        values = panel.to_numpy(dtype=float)
        mask = eligible.to_numpy(dtype=bool)
        finite = np.isfinite(values) & mask
        first = None
        rows = np.flatnonzero(finite.any(axis=1))
        if len(rows):
            first = stage.open.index[rows[0]].date().isoformat()
        monthly = {}
        for period, group in panel.groupby(panel.index.to_period("M")):
            group_mask = eligible.loc[group.index].to_numpy(dtype=bool)
            monthly[str(period)] = float((np.isfinite(group.to_numpy(dtype=float)) & group_mask).sum()
                                         / max(group_mask.sum(), 1))
        per_candidate[name] = {
            "raw_coverage": float(finite.sum() / max(mask.sum(), 1)),
            "finite_coin_days": int(finite.sum()),
            "eligible_coin_days": int(mask.sum()),
            "first_finite_date": first,
            "monthly_coverage": monthly,
            "role": common.CANDIDATE_BY_NAME[name]["role"],
        }
    trigger = {}
    for name in common.CANDIDATE_NAMES:
        item = common.CANDIDATE_BY_NAME[name]
        if item["kind"] == "flip" and item.get("mode") == "tercile":
            values = built[name].to_numpy(dtype=float)
            mask = eligible.to_numpy(dtype=bool)
            nonzero = (np.isfinite(values) & (values != 0.0) & mask).sum()
            trigger[name] = float(nonzero / max((np.isfinite(values) & mask).sum(), 1))
        else:
            trigger[name] = None

    dedup = deduplicate(built, eligible)
    report = {
        "stage": {"window": ["2024-01-01", "2024-12-31"], "dates": int(len(stage.open)),
                  "columns": int(stage.open.shape[1]),
                  "eligible_coin_days": int(eligible.to_numpy().sum()),
                  "first": stage.open.index[0].date().isoformat(),
                  "last": stage.open.index[-1].date().isoformat()},
        "candidates": per_candidate,
        "conditional_trigger_rate": trigger,
        "dedup": dedup,
        "fingerprints": {"data": common.data_fingerprint(), "code": common.digests()},
        "coverage_gate": common.REGISTRATION["min_coverage"],
    }
    per_candidate_frame = pd.DataFrame(per_candidate).T
    per_candidate_frame.to_csv(out / "coverage.csv")
    common.dump(out / "summary.json", report)
    return report
