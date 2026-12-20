"""The confirmation window is 2026, and the acceptance formula is z plus a percentile.

Two decisions taken together, because each is only defensible with the other.

**Why 2026 and not 2027.** The earlier recommendation was to wait for 2027-01-01
because 2026 had been read. It has been read, but only for one object: the frozen
five-formula pool, whose two 2026 halves are printed in
``runs/dfq_2026_four_stage/RESULTS.md`` (H1 -8.40%, H2 +25.46%, three-day holding,
no candidate entered those stages). No candidate, and no null band, has a single
2026 number. Waiting fourteen months to protect a window whose only exposed object
has since been discarded buys nothing, and costs the only fresh year in the archive.

**Why the formula has to change at the same time.** ``arm - base`` is contaminated
by exactly that exposure: base's 2026 outcome is known, so any comparison against
it is anchored on a number already seen. ``z`` against the arm's own matched-null
band is not: the band was never computed for any candidate, in any window. The new
estimator is what makes 2026 usable; it is not a cosmetic rewrite.

Exposure is recorded, not assumed: ``exposure.json`` lists every archived run, the
window it read, and which 2026 dates that covers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import common as cand
from Reinforcement_Learning.dfq_h5_preflight_2026_12_12 import common as pre

ROOT = cand.ROOT
OUT = ROOT / "Reinforcement_Learning" / "runs" / "dfq_acceptance_2026_12_13"

#: The confirmation window. The start is the first full day of the year; the end is
#: the last kline in the snapshot, so the window grows if the data is refreshed.
OOS = ("2026-01-01", None)
HORIZON = 5
BLOCK = 5
SEED = 20261213
BOOTSTRAP = 10_000
STRICT_EXECUTION_PRICES = False

#: Matched-donor nulls per arm. Eight is the smallest number that gives a usable
#: spread estimate (seven degrees of freedom) and a crude 95th percentile.
K_NULLS = 8

#: The rule. All three conditions, not any of them.
RULE = {
    "z_min": 1.6448536269514722,
    "empirical_beat_fraction": 0.875,
    "requires_both_halves": True,
    "statement": ("accept only if (1) z >= 1.645 against the arm's own matched-null band, "
                  "(2) the arm beats at least 7 of its 8 nulls outright, and (3) in every half of "
                  "the window the arm's net is above that half's band median"),
    "why_three": ("z is a dispersion-adjusted level and can be inflated by one extreme draw; the "
                  "empirical clause requires the arm to beat the draws themselves; the per-half "
                  "clause is what caught the frozen base, whose two years cancelled"),
    "percentile_resolution": ("with K nulls the empirical fraction moves in steps of 1/K, so 0.95 "
                              "is not expressible at K=8. 0.875 is 7/8 and is the strictest "
                              "clause available at this K. Raising the bar to 0.95 requires "
                              "K >= 20 nulls, which is a budget decision, not a wording one."),
}

#: Replaces the +2 bp/day economic bar, stated in the band's units. If the band sd is
#: 3.42 bp/day (measured on 2024-2025), the 95th percentile is ~+4.1 bp/day, so the
#: economic and statistical bars now coincide instead of drifting apart.
ECONOMIC_ANCHOR = {
    "old": "+2 bp/day over base",
    "new": "z >= 1.645 and beat >= 7 of 8 nulls in the arm's own band",
    "equivalence_note": ("with the measured band sd, +2 bp/day sits at the 72nd percentile, so "
                         "the old bar was below the construction-noise floor; the new bar is set "
                         "by that floor and is reported per arm, not once"),
}


def resolved_window(out: Path) -> list:
    """The pinned window, or the live one before the freeze has pinned it.

    ``out`` may be the run directory or the pin file itself, so callers and tests do not
    have to agree on a directory layout to read the same number.
    """
    path = Path(out)
    if path.suffix != ".json":
        path = path / "window.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [payload["start"], payload["end"]]
    return [OOS[0], data_end().date().isoformat()]


def stage(*, with_labels: bool = False, cache: int = 8, out: Path = OUT):
    """The 2026 confirmation window, truncated at the pinned end."""
    from Reinforcement_Learning.dfq_v2 import variants, windows
    window = resolved_window(out)
    scoped = variants.with_stages(pre.variant(HORIZON), {pre.STAGE: window})
    return windows.stage_for(scoped, pre.DATA, pre.STAGE, tuple(scoped["stages"][pre.STAGE]),
                             with_labels=with_labels, cache=cache)


def stage_of(window, *, with_labels: bool = True, cache: int = 8):
    """Any explicit window, used to re-measure a development arm for validation."""
    from Reinforcement_Learning.dfq_v2 import variants, windows
    scoped = variants.with_stages(pre.variant(HORIZON), {pre.STAGE: list(window)})
    return windows.stage_for(scoped, pre.DATA, pre.STAGE, tuple(scoped["stages"][pre.STAGE]),
                             with_labels=with_labels, cache=cache)


def data_end() -> pd.Timestamp:
    """The last date actually present in the snapshot, read from the store, not assumed."""
    with pd.HDFStore(pre.DATA, "r") as store:
        storer = store.get_storer("klines_daily")
        tail = store.select("klines_daily", columns=["date"], start=max(storer.nrows - 64, 0))
    return pd.Timestamp(tail["date"].max()).normalize()


def profile():
    return pre.profile_for(HORIZON)


def grammar():
    return pre.grammar_for()


def base_members() -> list:
    return pre.base_members()


REGISTRATION = {
    "stage": "acceptance rewrite: confirmation window 2026, estimator z + percentile",
    "confirmation_window": list(OOS),
    "window_end_rule": ("pinned at freeze time from the last kline then present, and written to "
                        "window.json; later stages read the pin, never the live snapshot, because "
                        "the snapshot moved from 2026-12-11 to 2026-12-12 during this session"),
    "horizon_days": HORIZON,
    "block_days": BLOCK,
    "nulls_per_arm": K_NULLS,
    "null_construction": (
        "the arm's own score panel, handed to the coin shift places away in first-eligible-date "
        "order; receiver keeps its price, eligibility and turnover, so only the signal-to-return "
        "mapping is destroyed"),
    "rule": RULE,
    "economic_anchor": ECONOMIC_ANCHOR,
    "exposure": {
        "already_read_in_2026": ["base (five-formula pool), both halves, by dfq_2026_four_stage"],
        "never_read_in_2026": ["every candidate", "every null band", "every member arm"],
        "consequence": ("arm - base is contaminated in 2026 because base's outcome is published; "
                        "z against the arm's own band is not, because no candidate band exists"),
        "residual_gap": ("2026-12-02 .. last kline has never been read by anything, but it is "
                         "shorter than one h=5 block and cannot confirm anything on its own"),
    },
    "budget": {"labels_read": 0, "confirmation_reads": 0, "candidates": 0, "ppo": 0},
    "note": ("the estimator is label-free: net returns come from the delivered ledger, which "
             "settles on prices and funding. That is a bookkeeping convenience, not permission to "
             "look: any 2026 account run consumes the window for that arm permanently."),
}


def registration_digest() -> str:
    return hashlib.sha256(json.dumps(REGISTRATION, sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def dump(path: Path, payload) -> Path:
    return pre.dump(path, payload)


def sha256_file(path: Path) -> str:
    return pre.sha256_file(path)


# --------------------------------------------------------------------------- #
# the rewrite table
# --------------------------------------------------------------------------- #
#: Every acceptance expression in the DFQ line, and what it becomes. ``status`` is
#: ``closed`` when the result is historical and must keep its original wording, and
#: ``open`` when the expression is still the thing a next run would evaluate.
REWRITES = [
    {
        "id": "W1",
        "where": "DFQ_NEXT_MEASUREMENT_PREREG.md / v6 registration gate",
        "status": "open",
        "old": "overlay - base >= +2.0 bp/day AND Sharpe >= 1.79 on the candidate",
        "new": "z >= 1.645 against the candidate's own 8-null band, beats >= 7 of 8 nulls, "
               "and above that band's median in both 2026 halves",
        "why": ("base is indistinguishable from its own information-free version (audit of "
                "2026-12-13), so the left side of the old expression has no zero point"),
    },
    {
        "id": "W2",
        "where": "runs/dfq_real_measurement_2026-12-11_b0 (comparability recheck)",
        "status": "closed",
        "old": "overlay - base = +2.020 bp/day over 706 days",
        "new": "reported as a historical number only; do not re-test with it",
        "why": "the measured base is not a reference, so this number measures a difference to a "
               "null portfolio, not an increment",
    },
    {
        "id": "W3",
        "where": "dfq_vol_reversal_2026_12_12 / P1, P2, P3",
        "status": "closed",
        "old": "paired arm - arm differences (rv5m - vol20d, rv5m - |ret1|, vol-neutral vs 0)",
        "new": "each arm's own z and percentile; cross-arm claims only from the nested at equal "
               "tilt weight, never from two independent accounts",
        "why": "the paired differences had block SD 38.1 and needed 11,231 days to reach SE 0.804",
    },
    {
        "id": "W4",
        "where": "dfq_vol_reversal_2026_12_12 / scaling (six tilt tests)",
        "status": "closed",
        "old": "t against zero on the tilt difference, max-t over six tests",
        "new": "z of the tilted arm against its own band, at the smallest informative tilt",
        "why": "the tilt family is the only construct in the line with SE near 1, so it is the one "
               "worth carrying into the new rule",
    },
    {
        "id": "W5",
        "where": "dfq_base_audit_2026_12_13 / reference verdict",
        "status": "closed",
        "old": "base net >= +-1 bp/day in both years, same sign, beats both nulls",
        "new": "unchanged; this is already the new form and it produced BASE_IS_NOT_A_REFERENCE",
        "why": "it is the source of the rule, not a user of it",
    },
    {
        "id": "W6",
        "where": "dfq_2026_four_stage / C-A and C-B",
        "status": "closed",
        "old": "cumulative return difference between separate accounts, in percentage points",
        "new": "kept verbatim as history; the experiment is closed and all arms were identical",
        "why": "rewriting a closed result would destroy comparability with its own receipts",
    },
    {
        "id": "W7",
        "where": "candspace / candspace_sample controls",
        "status": "closed",
        "old": "per-control overlay mean bp/day with block bootstrap",
        "new": "kept as candidate-space diagnostics; not an acceptance test",
        "why": "these were screens over 15+ controls, and no control was accepted on this basis",
    },
    {
        "id": "W8",
        "where": "factor_analyse / factor-mine skill acceptance",
        "status": "open",
        "old": "RankIC and grouped long-short thresholds from the skill's own protocol",
        "new": "unchanged for single-factor reporting; if a factor is proposed for the DFQ book "
               "it must also pass W1 on its own band",
        "why": "the skill's thresholds govern a different object (one factor, its own report); "
               "the band rule governs anything that enters the book",
    },
]
