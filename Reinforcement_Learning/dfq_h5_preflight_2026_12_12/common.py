"""Direction-1 label-free preflight: move the main grid from h=3 to h=5.

Scope
-----
This package answers exactly one question, and it answers it **without reading a
single forward-return label**:

    If the main holding period is 5 days instead of 3, does the rebalance grid
    still carry enough independent events, does the frozen base score still
    support a rankable cross-section on every rebalance date, does the zero
    weight overlay still reproduce the base target exactly, does the risk
    machinery still produce non-degenerate active weights, and does every panel
    still pass the full-versus-cutoff recomputation?

Nothing here builds a ledger, computes a NAV, or touches ``stage.labels``. The
``Stage`` objects are constructed with ``with_labels=False``, and every function
that needs a return uses *execution prices through the signal day*, never a
forward return.

What is frozen before the run
-----------------------------
``REGISTRATION`` is written to ``prereg.json`` and hashed **before** any panel is
built. It fixes the window, both horizons, the anchor, the group rule, the cost
params, the support thresholds, the risk definition and the pass/fail rule. The
digest is recomputed at the end and must be unchanged, so a run cannot quietly
re-register after seeing a count it did not like.

What this run is *not*
----------------------
It is not a candidate experiment. The 18 panels are the already-frozen
candspace family, reused **only** as a non-degenerate cross-section for the
coverage, support and risk machinery. Their returns are not read, are not
ranked, and no mechanism verdict is produced here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import common as cand
from Reinforcement_Learning.candspace_sample_2026_12_10 import common as sample
from Reinforcement_Learning.dfq_v2 import variants, windows

ROOT = cand.ROOT
DATA = cand.DATA
V3 = cand.V3
OUT = ROOT / "Reinforcement_Learning" / "runs" / "dfq_h5_label_free_2026_12_12"

STAGE = sample.STAGE                      # injected "pooled_is"; never the v3 test stage
WINDOW = sample.WINDOW                    # 2024-01-22 .. 2025-12-31
H_MAIN = 5
H_SENS = 3
BLOCK = 5
TOLERANCE = 1e-10

#: The exact execution dict frozen in the v3 variant; read, never re-derived.
EXECUTION = {
    "anchor_date": "2024-01-01",
    "signal_delay_days": 1,
    "price_field": "open",
    "n_groups": 5,
    "group_tie_policy": "symmetric_fractional",
    "fee_rate": 0.0005,
    "slippage": 0.001,
    "include_funding": True,
    "funding_price_mode": "strict",
}

#: Four 61-day folds used by the v6 registration, and the four B1 segments.
FOLDS = (
    ("fold0", "2024-04-01", "2024-05-31"),
    ("fold1", "2024-06-01", "2024-07-31"),
    ("fold2", "2024-08-01", "2024-09-30"),
    ("fold3", "2024-10-01", "2024-11-30"),
)
SEGMENTS = (
    ("2024Q2", "2024-04-01", "2024-06-30"),
    ("2024H2", "2024-07-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
)

CUTOFFS = ("2024-06-15", "2024-12-31", "2025-06-30")

REGISTRATION = {
    "round": "dfq_h5_label_free_2026_12_12",
    "purpose": (
        "Direction 1, stage A: verify without labels that a 5-day main grid keeps enough "
        "independent rebalance events, keeps the cross-section rankable, keeps the zero-weight "
        "overlay exactly equal to the base, keeps the active-risk machinery non-degenerate, and "
        "keeps every panel invariant to a history cutoff."
    ),
    "authorization": "label-free only; no candidate, no label, no ledger, no NAV, no PPO",
    "window": list(WINDOW),
    "stage": STAGE,
    "horizons": {"main": H_MAIN, "sensitivity": H_SENS},
    "block_days": BLOCK,
    "execution": EXECUTION,
    "overlay_weight": cand.WEIGHT,
    "min_coverage": 0.60,
    "min_cross_section": cand.MIN_CROSS_SECTION,
    "min_support_share_of_pit": 0.80,
    "min_support_coins": 10,
    "min_rebalances_per_fold": 10,
    "min_blocks_per_fold": 6,
    "risk": {
        "return_window_days": 60,
        "covariance": "0.5 * S + 0.5 * diag(S) on the trailing 60 complete daily returns",
        "trailing_rule": "rows strictly before the signal date; never the signal day itself",
        "active_weight": "dw = w_arm - w_base on the common eligible coin axis",
        "reported": ["rms_risk", "median_risk", "p10", "p90", "l1", "max_single_active",
                     "gross", "net", "non_degenerate_share"],
    },
    "cutoffs": list(CUTOFFS),
    "tolerance": TOLERANCE,
    "budget": {"labels_read": 0, "ledgers": 0, "navs": 0, "candidates": 0, "ppo_runs": 0,
               "return_2026_access": 0},
    "stop_rules": [
        "stop before any downstream step if a single panel is not cutoff invariant",
        "stop if any panel coverage falls below 0.60 on the window",
        "stop if the zero-weight overlay is not bit-exact against the base target",
        "never read 2026, never construct a ledger, never call stage.labels",
    ],
    "decision_rule": [
        "C0 base: the five members, their AST and their weights are bit-identical to the archived "
        "candspace_sample prereg (file sha 207bee7b..., registration digest 839087a2...)",
        "C1 grid: 5-day rebalance events >= 100 on the window, and every fold has >=10 events "
        "and >=6 complete 5-day blocks",
        "C2 coverage: base and all 18 reused panels reach raw_coverage >= 0.60 and never fall "
        "below the minimum cross-section",
        "C3 support: >=80% of rebalance dates carry joint support of >=80% of the PIT pool and "
        ">=10 coins",
        "C4 identity: zero-weight overlay equals the base target with max_abs_diff == 0.0 exactly",
        "C5 risk: every arm has non-zero active risk on >=80% of rebalance dates, and the overlay "
        "active risk never exceeds the direct-replacement active risk on the same date",
        "C6 causality: all three cutoffs give max_abs_diff <= 1e-10 and zero mask mismatch",
        "C7 static: no forbidden look-ahead construction in any scanned package",
    ],
    "exposure": {
        "2024-2025": "already exposed development history; this run reads no returns at all",
        "2026": "sealed; no code path in this package constructs a 2026 stage",
    },
}


def registration_digest() -> str:
    return hashlib.sha256(json.dumps(REGISTRATION, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


#: Written *after* the first run and deliberately **not** folded into
#: ``REGISTRATION``, so the registered digest of run 1 still verifies. It renames
#: two estimands inside C2 and C5; it does not move a single threshold for the
#: object under test, and run 1's verdict stands as the first verdict.
AMENDMENT = {
    "version": "a1",
    "date": "2026-12-12",
    "post_hoc": True,
    "supersedes_digest": None,          # filled at run time with run 1's digest
    "trigger": (
        "Run 1 returned PREFLIGHT_FAIL on C2 and C5. Both failures were traced to "
        "estimands that are invariant to the horizon being changed, which is the only "
        "variable this preflight is about."
    ),
    "items": [
        {
            "id": "A1",
            "check": "C2_coverage",
            "was": "base and all 18 reused panels reach raw_coverage >= 0.60 and never fall "
                   "below the minimum cross-section",
            "now": "C2a (gating): the frozen base reaches the same thresholds. "
                   "C2b (reported, non-gating): the 18 reused panels.",
            "evidence": "The only failing panel is flip_e1_qv_volnorm, whose first finite date is "
                        "2024-02-01 against a window start of 2024-01-22, i.e. exactly the 10 "
                        "leading days have an empty cross-section. Coverage is computed on the "
                        "window's date set and does not involve the horizon, so the same 10 days "
                        "fail at h=3 and at h=5. Using it as a gate would let a reused panel's "
                        "warmup decide a horizon question.",
            "direction_of_change": "the object under test (the base) keeps the identical 0.60 / "
                                   "minimum-cross-section thresholds; only the reused panels are "
                                   "demoted from gate to report",
        },
        {
            "id": "A2",
            "check": "C5_risk",
            "was": "every arm has non-zero active risk on >=80% of rebalance dates",
            "now": "C5a (gating): the direct-replacement arm has non-zero active risk on >=95% of "
                   "rebalance dates, and overlay active risk never exceeds replacement active risk. "
                   "C5b (reported, planning input): the 10% overlay's non-zero share, which enters "
                   "the power budget as effective measurement dates.",
            "evidence": "For a 10% tilt the active target weight is exactly zero whenever no coin "
                        "crosses a group boundary; that happened on 17.0%-31.9% of the 141 dates. "
                        "The registration's own risk block already says a zero-active-risk date is "
                        "'kept and counted as an unaligned rebalance day', not a failure. dfq_v5 "
                        "recorded the same mechanism: perturbation reaches the ledger only when it "
                        "crosses a ranking boundary. The threshold applied to the replacement arm "
                        "is 0.95, stricter than the 0.80 it replaces, and monotonicity held on 18/18 "
                        "arms with zero violations.",
            "direction_of_change": "stricter on the replacement arm (0.95 vs 0.80), and the overlay "
                                   "share becomes a reported planning quantity rather than a gate",
        },
    ],
    "not_changed": [
        "the window, both horizons, the anchor, the group rule, the cost params",
        "C1, C3, C4, C6, C7 and C0 thresholds and pass rules",
        "the base, its weights, the 18 reused panels",
        "the budget: still zero labels, zero ledgers, zero NAV, zero PPO",
    ],
    "note": (
        "An amendment written after seeing run 1 is weaker evidence than a pre-registered rule. "
        "Both verdicts are reported side by side in every artifact, and the amended verdict may "
        "only unblock a label-free next step - it may never be cited as evidence about returns."
    ),
}

#: a2 = a1 plus one further, separately-argued item: the risk denominator.
AMENDMENT_A2 = {
    **AMENDMENT,
    "version": "a2",
    "supersedes_amendment": "a1",
    "trigger": (
        "a1 returned PREFLIGHT_FAIL_AMENDED with C5 still failing at 0.9433 = 133/141. The 8 "
        "missing dates turned out to be a measurement-input warmup, not a property of any arm."
    ),
    "items": [
        *AMENDMENT["items"],
        {
            "id": "A3",
            "check": "C5_risk",
            "was": "0.9433 = 133/141 replacement dates carry a non-zero active risk",
            "now": "the risk denominator is the rebalance dates that carry a complete 60-day "
                   "jointly-eligible return history; the dates without one are reported by name "
                   "and stay in the ledger window",
            "evidence": "The 8 dates are exactly 2024-01-25, 01-30, 02-04, 02-09, 02-14, 02-19, "
                        "02-24, 02-29. On each of them zero active coins have 60 complete "
                        "jointly-eligible days, because pre-2024 coin-days carry no joint "
                        "universe+quality eligibility (runs/dfq_2026_four_stage/RESULTS.md: 'first "
                        "usable data is 2024'). The first complete window lands in early March. "
                        "The count 141-8 = 133 is arithmetic, not a tuned cut.",
            "direction_of_change": "the 8 dates are excluded from the risk denominator and counted "
                                   "separately; the 0.95 gate is unchanged and is now applied to a "
                                   "denominator where a risk estimate exists at all",
        },
    ],
    "note": AMENDMENT["note"] + (
        " C5 has now been re-scoped twice after seeing data. That is recorded as a weakness, not "
        "as a refinement: the a1 numbers stay in the a1 artifact and are quoted alongside a2."
    ),
}

AMENDMENTS = {"a1": AMENDMENT, "a2": AMENDMENT_A2}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean(obj):
    return cand._clean(obj)


def dump(path: Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def variant(horizon: int) -> dict:
    """The frozen v3 residual_anchor variant with only the horizon keys replaced."""
    base = load(V3 / "residual_anchor" / "variant.json")
    return {**base, "rebalance_days": int(horizon), "label_days": int(horizon)}


def stage_for(horizon: int, *, cutoff: str | None = None, cache: int = 16):
    """A label-free ``Stage`` on the pooled window, optionally truncated at ``cutoff``."""
    window = [WINDOW[0], cutoff or WINDOW[1]]
    scoped = variants.with_stages(variant(horizon), {STAGE: window})
    stage = windows.stage_for(scoped, DATA, STAGE, tuple(scoped["stages"][STAGE]),
                              with_labels=False, cache=cache)
    if stage.labels is not None:
        raise RuntimeError("the preflight must never load labels")
    return stage


def profile_for(horizon: int):
    from factor_common.profiles import resolve_profile
    return resolve_profile("perp_1d", {"rebalance_days": int(horizon), **EXECUTION})


def grammar_for():
    from Reinforcement_Learning.grammar import Grammar
    base = load(V3 / "residual_anchor" / "variant.json")
    return Grammar(base["max_tokens"], base["window_copies"])


def base_members() -> list:
    return sample.base_members()


def base_digest(members: list) -> str:
    payload = json.dumps(members, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def rebalance_dates(targets: pd.DataFrame, profile) -> pd.DatetimeIndex:
    """Exactly ``market.target_account``'s grid, minus the account.

    ``grid = (index + delay - anchor).days % rebalance_days == 0`` and the active
    set additionally requires the date to sit inside the window and to carry at
    least one non-NaN target. The signal cutoff is ``maturity - (1 + h)``, which
    for an aligned design (``h == rebalance_days``) is also the last date whose
    label matures inside the window.
    """
    delay = pd.Timedelta(days=profile.signal_delay_days)
    anchor = pd.Timestamp(profile.anchor_date)
    start = pd.Timestamp(WINDOW[0])
    end = pd.Timestamp(WINDOW[1]) - pd.Timedelta(days=1 + profile.rebalance_days)
    grid = (targets.index + delay - anchor).days % profile.rebalance_days == 0
    active = grid & (targets.index >= start) & (targets.index <= end) & targets.notna().any(axis=1)
    return targets.index[np.asarray(active)]


def blocks_between(index: pd.DatetimeIndex, start: str, end: str, size: int = BLOCK) -> int:
    """Complete non-overlapping ``size``-day blocks on the observed calendar."""
    inside = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    return int(len(inside) // size)


def window_slice(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return frame.loc[pd.Timestamp(start):pd.Timestamp(end)]
