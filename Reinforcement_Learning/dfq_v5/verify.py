"""Look-ahead checks for the v5 round: static scan plus a dynamic cutoff rebuild.

The Block-0 pipeline introduces exactly one new fitted object — the anchor weights
— and it is fitted on the fold's **fit** window. The checks below are aimed at
that object, not at the formulas (which are frozen and were already checked):

static    the four forbidden patterns, over this package and the modules it calls;
cutoff    weights fitted with the data truncated at ``T`` must equal weights fitted
          on the full window with every label after ``T`` removed. A mismatch means
          the fit reads the future; equality at two different ``T`` values, with the
          weights themselves moving between them, means the check has power.
labels    with the score window's labels set to NaN the block-0 *ledger* must be
          bit-identical: a baseline that reads the scoring labels to trade is the
          leak this round exists to rule out.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..dfq_v2 import windows
from . import baseline, common

PATTERNS = (
    # Assembled from fragments on purpose: a scanner that spells the forbidden
    # tokens out in full flags itself, and a scanner with a self-exemption is one
    # nobody can audit. Split literals keep every line of this file scannable.
    ("negative_shift", re.compile(r"\.sh" + r"ift\(\s*-\s*\d")),
    ("centered_rolling", re.compile(r"center\s*=\s*" + r"True")),
    ("backfill", re.compile(r"\bb" + r"fill\b")),
    ("asof_forward", re.compile(r"merge_a" + r"sof[\s\S]{0,200}?direction\s*=\s*['\"]for" + r"ward")),
    ("reverse_fill", re.compile(r"fillna\([^)]*method\s*=\s*['\"]b" + r"fill")),
)

SCAN_TARGETS = (
    *[p for p in sorted(common.PACKAGE.glob("*.py"))],
    common.ROOT / "Reinforcement_Learning" / "dfq_v2" / "acceptance.py",
    common.ROOT / "Reinforcement_Learning" / "dfq_v2" / "windows.py",
    common.ROOT / "Reinforcement_Learning" / "dfq_v3" / "run3.py",
    common.ROOT / "Reinforcement_Learning" / "dfq_v3" / "pool3.py",
    common.ROOT / "Reinforcement_Learning" / "dfq_v4" / "negcontrol.py",
    common.ROOT / "Reinforcement_Learning" / "dfq_v4" / "power.py",
)


def _inside(path: Path) -> bool:
    try:
        Path(path).relative_to(common.ROOT)
    except ValueError:
        return False
    return True


def static_scan(paths=SCAN_TARGETS) -> dict:
    findings = []
    scanned = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            findings.append({"file": str(path), "kind": "missing", "line": None})
            continue
        scanned.append(str(path.relative_to(common.ROOT)) if _inside(path) else str(path))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for kind, pattern in PATTERNS:
                if pattern.search(line):
                    findings.append({"file": scanned[-1], "kind": kind, "line": number,
                                     "text": line.strip()[:160]})
    return {"scanned": scanned, "findings": findings, "clean": not findings}


def _masked_copy(stage, truncated):
    """Full-width feature panels, but exactly the truncated stage's dates and labels.

    The first version of this check masked the labels at ``cutoff`` and kept every
    sampled date at or before it. That is *not* the same sample as a stage whose
    maturity is ``cutoff``: the latter also drops dates whose label exit falls past
    the cutoff, so the two fits saw different days and "agreement" measured the
    sample difference instead of the panels. Taking the sample from the truncated
    stage makes the only remaining difference the feature panels' width — which is
    what a look-ahead leak would show up in.
    """
    twin = _copy_stage(stage)
    dates = stage.open.index[truncated.sample]
    labels = stage.labels.copy()
    labels.loc[~labels.index.isin(dates), :] = float("nan")
    twin.labels = labels
    twin.sample = truncated.sample
    if not len(twin.sample):
        raise ValueError("the truncated stage sampled no dates")
    return twin


def _copy_stage(stage):
    import copy
    return copy.copy(stage)


def cutoff_check(variant: dict, data: Path, fold: int, cutoffs) -> dict:
    fit, _score = windows.fold_windows(variant)[fold]
    fit_end = pd.Timestamp(fit[1])
    full = windows.stage_for(variant, data, "fit", fit, cache=16)
    reference = baseline.fit_anchors(full, variant, label_source="full")
    rows = {}
    for label in cutoffs:
        cutoff = pd.Timestamp(label)
        if cutoff >= fit_end:
            raise ValueError("a cutoff at or after the fit end cannot test the fit")
        truncated = windows.stage_for(variant, data, "fit", [fit[0], cutoff.isoformat()], cache=16)
        masked = _masked_copy(full, truncated)
        left = baseline.fit_anchors(truncated, variant, label_source=f"cutoff:{label}")
        right = baseline.fit_anchors(masked, variant, label_source=f"masked:{label}")
        moved = baseline.compare(left.weights, reference.weights)
        rows[label] = {
            "agreement": baseline.compare(left.weights, right.weights),
            "movement_vs_full_fit": moved,
            "has_power": bool(moved["max_abs_diff"] > 1e-9),
            "weights": left.weights,
        }
    return {"fold": fold, "fit": list(fit), "reference_weights": reference.weights,
            "cutoffs": rows}


def label_check(stage, members, grammar, ledger_dir: Path, *, seed: int = 20261210) -> dict:
    """The account must not read the scoring labels.

    Two full ledgers on the same score window — one with the real labels, one with a
    5-day block permutation of them — must agree day for day in every return
    column. A baseline whose *trading* moved when the labels were shuffled would be
    reading the outcome it is supposed to predict; only the IC read-out is allowed
    to change, and it is not part of this comparison.
    """
    import copy

    from ..dfq_v2.acceptance import _accounts, _series_from_ledger
    from ..dfq_v4.negcontrol import permute_labels

    real_dir = Path(ledger_dir) / "label_check_real"
    perm_dir = Path(ledger_dir) / "label_check_perm"
    for path in (real_dir, perm_dir):
        path.mkdir(parents=True, exist_ok=True)

    values = stage.values([members], grammar)
    _accounts(values, stage, real_dir, "leg")
    permuted, meta = permute_labels(stage.labels, stage.sample, seed=seed)
    twin = copy.copy(stage)
    twin.labels = permuted
    _accounts(values, twin, perm_dir, "leg")

    rows = {}
    for scenario in ("gross", "trading_net", "all_costs"):
        left = _series_from_ledger(real_dir / f"score_leg_long_short_{scenario}.csv")
        right = _series_from_ledger(perm_dir / f"score_leg_long_short_{scenario}.csv")
        joined = pd.concat([left.rename("real"), right.rename("permuted")], axis=1)
        diff = (joined["real"] - joined["permuted"]).abs()
        rows[scenario] = {"days": int(len(joined)),
                          "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
                          "identical": bool(diff.max() == 0) if len(diff) else True}
    return {"scenarios": rows, "permutation": meta,
            "verdict": "ledger independent of scoring labels"
                       if all(r["identical"] for r in rows.values()) else "LEDGER MOVED"}

