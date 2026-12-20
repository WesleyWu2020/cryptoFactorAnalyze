"""Round 3: execute the frozen forward-sampling plan on the pooled IS window.

The plan in ``runs/candspace_fix_2026-12-10/FORWARD_PLAN.md`` said: freeze the
family, the base, the window and the decision rule; run the label-free gates;
then read the score-window returns once. This package does exactly that.

Two things are fixed here that the previous rounds left per-fold, and the choice
is declared before any return is read:

**One window.** ``2024-01-22 .. 2025-12-31``, contiguous, 710 scorable dates.
The archived round used four disjoint 58-day score windows; a contiguous window
is the only way to reach the paired-day count the power budget asked for.

**One base.** The five members of the first fold's initial pool with that fold's
fitted weights, held fixed for the whole window. The four archived folds each
carried their own weights, and those weights change sign across folds (see
``BASE_INSTABILITY``), so there is no single "frozen base" to inherit. Picking
one and freezing it is a choice; it is recorded with its reason and is not
revisited after the returns are read.

2025 is an **exposed** sample: earlier studies use it as validation. It is used
here only as disclosed development data, and nothing in this package may call it
a holdout. 2026 stays sealed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import common as prior

ROOT = prior.ROOT
DATA = prior.DATA
V3 = prior.V3
RUNS = ROOT / "Reinforcement_Learning" / "runs" / "candspace_sample_2026-12-10"
AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "candspace_sample_2026-12-10"

WINDOW = ("2024-01-22", "2025-12-31")
STAGE = "pooled_is"
HORIZON = prior.HORIZON
WEIGHT = prior.WEIGHT
BLOCK = 5
BLOCKS = (5, 10, 20)
BAR_BP_PER_DAY = prior.BAR_BP_PER_DAY
SEED = prior.SEED
MIN_CROSS_SECTION = prior.MIN_CROSS_SECTION
TOP_K = prior.TOP_K

CANDIDATES = prior.CANDIDATES
CANDIDATE_NAMES = prior.CANDIDATE_NAMES
CANDIDATE_BY_NAME = prior.CANDIDATE_BY_NAME

_ASTM = ("name", "formula", "ast", "rpn", "weight")


def _pool(fold: int) -> list:
    path = V3 / "residual_anchor" / "folds" / f"fold{fold}" / "search" / "initial_pool.json"
    return json.loads(path.read_text())["members"]


def base_members() -> list:
    """The fold-0 initial pool, weights included, as the single fixed base."""
    return [{key: member[key] for key in _ASTM if key in member} for member in _pool(0)]


def base_weights() -> dict:
    return {member["name"]: float(member["weight"]) for member in base_members()}


def base_instability() -> dict:
    """How much the archived per-fold base weights disagree — the reason for fixing one."""
    table = {f"fold{fold}": {m["name"]: float(m["weight"]) for m in _pool(fold)} for fold in range(4)}
    names = sorted(table["fold0"])
    rows = {}
    for name in names:
        values = [table[f"fold{fold}"][name] for fold in range(4)]
        rows[name] = {"per_fold": values, "min": min(values), "max": max(values),
                      "sign_changes": len({value > 0 for value in values}) > 1}
    return {"per_fold": table, "members": rows,
            "sign_unstable_members": [name for name, row in rows.items() if row["sign_changes"]]}


REGISTRATION = {
    "round": "candspace_sample_2026-12-10",
    "purpose": (
        "Execute the frozen forward-sampling plan: enlarge the paired-day sample so the "
        "+2 bp/day bar becomes decidable for candidates whose dispersion allows it, with "
        "the candidate family fixed in advance."
    ),
    "mechanism": "attention_conditioned_idiosyncratic_shock (unchanged from round 1)",
    "window": list(WINDOW),
    "stage": STAGE,
    "base": {"members": base_members(), "source": "dfq_v3 residual_anchor fold0 initial pool",
             "fixed_for_whole_window": True},
    "candidates": [dict(item) for item in CANDIDATES],
    "candidate_count": len(CANDIDATES),
    "weight": WEIGHT,
    "horizon_days": HORIZON,
    "block_days": BLOCK,
    "sensitivity_blocks": list(BLOCKS),
    "economic_target_bp_per_day": BAR_BP_PER_DAY,
    "alpha_one_sided": 0.05,
    "target_power": 0.80,
    "min_coverage": prior.REGISTRATION["min_coverage"],
    "min_cross_section": MIN_CROSS_SECTION,
    "accounting": prior.REGISTRATION["accounting"],
    "decision_rule": [
        "point estimate >= +2 bp/day",
        "90% block interval lower bound > 0",
        "at least 3 of 4 calendar quarters positive",
        "mechanism contrast: simultaneous 90% lower bound vs the strongest direct control > 0",
        "family-wise 5% rejection over the fixed 18-candidate family (single-step max-t)",
    ],
    "max_label_looks": 1,
    "exposure": {
        "2025": "exposed IS; earlier studies use 2025 as validation, so it is disclosed "
                "development data here and may never be called a holdout",
        "2024": "unexposed IS for this family",
        "2026": "sealed, not read",
    },
    "inference": (
        "Daily paired difference candidate - base, all_costs, long_short. One contiguous "
        "segment, 5-day blocks drawn on the real calendar with missing days kept missing. "
        "Family test is the single-step max-t over the fixed 18."
    ),
    "stop_rules": [
        "stop before any return read if a candidate's PIT coverage falls below 0.60 on the window",
        "stop if the zero-weight overlay does not reproduce the base ledger exactly",
        "record, never re-tune, a failing candidate",
        "do not read 2026 under any outcome",
    ],
}


def registration_digest() -> str:
    return hashlib.sha256(json.dumps(REGISTRATION, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def dump(path: Path, payload) -> Path:
    return prior.dump(path, payload)


def load(path: Path):
    return json.loads(Path(path).read_text())


def data_fingerprint() -> dict:
    return prior.data_fingerprint()


def score_dates(stage_like) -> pd.DatetimeIndex:
    """Dates whose label exits inside the window, computed without reading a label.

    A label at ``t`` settles at ``open[t + 1 + horizon]``, so the last usable
    signal date is ``horizon + 1`` positions before the last date in the window.
    The window's own start is a hard lower bound: the 2023 history is warmup and
    must never enter a coverage denominator, exactly as ``Stage.label_panel``
    selects on ``index >= start``.
    """
    index = stage_like
    start, maturity = pd.Timestamp(WINDOW[0]), pd.Timestamp(WINDOW[1])
    usable = index[(index >= start) & (index <= maturity)]
    if len(usable) <= HORIZON + 1:
        return pd.DatetimeIndex([])
    return usable[: len(usable) - (HORIZON + 1)]
