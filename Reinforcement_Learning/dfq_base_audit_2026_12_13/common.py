"""Direction 3, stage A: is ``base`` a reference at all?

Stage C left one number in the way of every future comparison: the frozen base
composite scores RankIC **-0.0066** and **-0.18 bp/day** net on the only window
where it can be measured. Every DFQ acceptance test is written as ``arm - base``.
If ``base`` is a zero-information portfolio, that difference is not an increment;
it is the arm's absolute net return wearing the word "increment", and its sign
depends on a reference whose own sign changes.

This stage does not look for a candidate. It audits the reference.

What is measured
----------------
1. **Anatomy.** The five frozen members carry weights ``0.0310 / 0.0047 / -0.0034
   / 0.0016 / 0.0003``. After the per-day renormalisation in ``aggregate_values``
   the first member is ~76% of the composite. ``base`` may be one factor, not five.
2. **Member-level information.** Each member alone, and ``base`` with each member
   removed (leave-one-out renormalises the rest), scored by RankIC and by net
   return in the same 139-event grid.
3. **Year stability.** 2024 and 2025 separately. A reference whose sign flips
   between years cannot support a pooled ``+2 bp/day`` acceptance test.
4. **A cost-matched null.** The base score with a fixed permutation of coin names:
   identical positions, identical turnover, identical persistence, no information.
   This is the quantity that ``base`` has to beat before it can serve as a
   reference, and it is the natural replacement reference if it cannot.

Budget
------
One label batch (RankIC only). One ledger batch of fourteen accounts (base, five
members, five leave-one-out, equal weight, two permutation nulls). No candidate,
no PPO, no 2026. The window is the exposed 2024-02-01 .. 2025-12-31; nothing here
is out-of-sample evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import common as cand
from Reinforcement_Learning.dfq_h5_preflight_2026_12_12 import common as pre

ROOT = cand.ROOT
OUT = ROOT / "Reinforcement_Learning" / "runs" / "dfq_base_audit_2026_12_13"

WINDOW = ("2024-02-01", "2025-12-31")
HORIZON = 5
BLOCK = 5
SEED = 20261213
BOOTSTRAP = 10_000
STRICT_EXECUTION_PRICES = False

#: Shifts for the matched-donor null. Each coin inherits the score history of the coin
#: ``shift`` places away in first-eligible-date order, so lifetimes and turnover match
#: and only the signal-to-return mapping is destroyed. A plain column permutation was
#: tried first and halted every account on the first rebalance: the panel encodes
#: eligibility as NaN, so a permuted score lands on coins that cannot be traded.
NULL_SEEDS = (1, 2)

#: A reference has to clear this on both years, or it is replaced by the null.
REFERENCE_MIN_ABS_BP = 1.0

HALVES = (("2024", "2024-02-01", "2024-12-31"),
          ("2025", "2025-01-01", "2025-12-31"))

MEMBERS = ("lnamihud_20d", "lnto_20d", "vol_20d", "ret_20d", "ppreversal")


def stage(*, with_labels: bool = False, cache: int = 8):
    """The pooled window at ``h = 5``, optionally carrying the forward label."""
    from Reinforcement_Learning.dfq_ext_screen_2026_12_12 import common as screen_common
    return screen_common.stage_for(HORIZON, with_labels=with_labels, cache=cache)


def grammar():
    return pre.grammar_for()


def profile():
    return pre.profile_for(HORIZON)


def base_members() -> list:
    return pre.base_members()


def member(members: list, name: str) -> dict:
    for entry in members:
        if entry["name"] == name:
            return entry
    raise KeyError(name)


def without(members: list, name: str) -> list:
    kept = [entry for entry in members if entry["name"] != name]
    if len(kept) == len(members):
        raise KeyError(name)
    return kept


def equal_weight(members: list) -> list:
    return [{**entry, "weight": 1.0} for entry in members]


def permuted(members: list, columns: pd.Index, seed: int) -> np.ndarray:
    """A fixed name permutation, as a column index array."""
    rng = np.random.default_rng(seed)
    return rng.permutation(len(columns))


def effective_weights(members: list) -> dict:
    total = sum(abs(entry["weight"]) for entry in members)
    return {entry["name"]: {"weight": entry["weight"],
                            "share_of_gross": abs(entry["weight"]) / total,
                            "share_of_net": entry["weight"] / sum(e["weight"] for e in members)}
            for entry in members}


REGISTRATION = {
    "stage": "direction 3, stage A - audit of the frozen base as a reference",
    "window": list(WINDOW),
    "horizon_days": HORIZON,
    "block_days": BLOCK,
    "halves": [list(row) for row in HALVES],
    "members": list(MEMBERS),
    "arms": {
        "base": "the frozen five-member composite",
        "member_*": "one member alone, no reweighting",
        "loo_*": "base with that member removed; the rest renormalise",
        "equal": "the same five members at equal weight",
        "null_1": ("base score handed to the neighbour coin along the first-eligible-date "
                   "order, shift 1; eligibility respected, positions kept"),
        "null_2": "the same with shift 2",
    },
    "questions": [
        "how much of the composite is its dominant member?",
        "does any member carry information on its own?",
        "does the composite's sign survive the year boundary?",
        "does the composite beat a turnover-matched, information-free permutation?",
    ],
    "decision_rule": {
        "BASE_IS_A_REFERENCE": ("base net clears +-1 bp/day in both years with the same sign "
                                "and beats both nulls by more than the block SE"),
        "BASE_IS_NOT_A_REFERENCE": ("any of: |net| < 1 bp/day in a year, sign differs between "
                                    "years, or base does not beat the null mean"),
        "PRECISION_INSUFFICIENT": "the block SE exceeds the quantity the rule has to separate",
    },
    "replacement_if_not_a_reference": {
        "estimator": "arm - null, where null is the same score under a fixed name permutation",
        "why": "it removes the market, the group construction, the turnover and the costs, and "
               "leaves only the cross-sectional assignment",
        "acceptance": "the difference must be positive in both years, not only pooled",
    },
    "budget": {"labels_read": 1, "accounts": 14, "candidates": 0, "ppo": 0, "data_2026": 0},
    "policy": {"strict_execution_prices": STRICT_EXECUTION_PRICES,
               "accounting": "all_costs from the delivered ledger"},
}


AMENDMENT_A1 = {
    "version": "a1",
    "change": "the matched-donor null band goes from two draws to eight (shift 1..8)",
    "was": "two nulls, declared in the freeze as 14 accounts",
    "now": "eight nulls, 20 accounts",
    "evidence": ("run of the frozen 14 accounts returned null_1 = -2.15 and null_2 = -7.13 bp/day "
                 "on identical scores, identical eligibility and identical turnover (0.143 / "
                 "0.144 vs base 0.148). A 4.98 bp/day gap between two draws is the quantity the "
                 "whole audit turns on, and two draws cannot say whether it is a band or an "
                 "accident."),
    "direction_of_change": ("more nulls can only widen what is reported, never narrow it. No arm, "
                            "no weight and no window changes, so the arm side of every comparison "
                            "is untouched."),
    "written_before": ("no label has been read in this stage: build is label-free and the ic stage "
                       "has not run. The amendment therefore cannot be a response to a forward "
                       "return."),
    "cost": "six extra label-free accounts, one ledger batch, no extra label",
    "note": ("the 14-account build.json and this 20-account build_extended.json are both kept; "
             "the registered verdict is quoted from build.json and the band from the extension"),
}


def registration_digest() -> str:
    return hashlib.sha256(json.dumps(REGISTRATION, sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def dump(path: Path, payload) -> Path:
    return pre.dump(path, payload)


def sha256_file(path: Path) -> str:
    return pre.sha256_file(path)


def data_fingerprint() -> dict:
    data = ROOT / "data" / "crypto_quant.h5"
    ext = OUT.parent / "dfq_ext_screen_2026_12_12" / "ext_features.h5"
    return {"crypto_quant.h5": {"sha256": sha256_file(data), "bytes": int(data.stat().st_size)},
            "ext_features.h5": (sha256_file(ext) if ext.is_file() else None),
            "note": ("the snapshot is re-fingerprinted here because it changed on 2026-12-12 "
                     "08:12 and now carries rows to 2026-12-11; the window is truncated at "
                     "2025-12-31, but archives built on the earlier snapshot are not comparable")}
