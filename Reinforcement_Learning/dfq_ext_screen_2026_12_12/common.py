"""Direction 2, stage B: a nine-hypothesis single-feature screen on the 5m panels.

What this is
------------
One label look, nine pre-registered hypotheses, no search. Each of the nine
intraday features in ``Reinforcement_Learning/mining/features_5m.py`` gets
exactly one construction, and the question is whether that construction carries
information **orthogonal to the frozen five-member base**, not whether it
predicts on its own.

Why a screen rather than a search
---------------------------------
The audit measured the apparatus' break-even RankIC at about 0.036 and the
family's historical best at 0.0345. The existing 14 daily panels cannot reach
the break-even line, so the binding constraint is the input vocabulary. A search
over nine new inputs would spend the label batch on selection; a screen spends it
on nine fixed yes/no answers. Nine is small enough that a max-t correction is
informative rather than decorative.

What is frozen before the label read
------------------------------------
``REGISTRATION`` is written to ``prereg.json`` and hashed by ``freeze`` before any
label-bearing object exists. ``screen`` refuses to run unless the digest it
computes at start-up equals the one on disk. The nine formula strings, the
direction, the residual definition, the block length, the seed, the thresholds
and the budget are all inside that digest.

Direction policy
----------------
Every hypothesis is registered at ``+1`` (higher feature -> higher forward
relative return). A negative finding is *recorded* and becomes a next-round
hypothesis; it does **not** count as a pass, because flipping the sign after
seeing the statistic is exactly the search inflation this screen exists to avoid.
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
DATA = cand.DATA
V3 = cand.V3
OUT = ROOT / "Reinforcement_Learning" / "runs" / "dfq_ext_screen_2026_12_12"
BARS = ROOT / "data" / "crypto_quant_5m" / "klines"

WINDOW = ("2024-02-01", "2025-12-31")
STAGE = pre.STAGE
HORIZON = 5
BLOCK = 5
SEED = 20261212
BOOTSTRAP = 10_000
TOLERANCE = 1e-10

#: The three numbers measured by the h=5 preflight, and what each one governs.
#: ``139 / 133 / 6`` replace the pre-move ``141 / 132-133 / 8``; the window start
#: is the only thing that changed.
POWER_BUDGET = {
    "rebalance_dates": 139,
    "risk_scored_dates": 133,
    "risk_warmup_dates": 6,
    "informative_share": 0.7963,
    "informative_dates_estimate": 111,
    "applies_to": "the portfolio step (direction 1's authorized batch), where the unit is a "
                  "settled rebalance day",
    "does_not_apply_to": "this IC screen, whose unit is a daily cross-section over all scorable "
                         "days; overlap is handled by the 5-day block SE, not by dropping days",
    "note": "a zero-active overlay day is a genuine paired zero, not a missing observation: it "
            "belongs in the SE denominator and only dilutes the per-informative-day effect",
}

FEATURES = (
    "rv_5m",
    "bpv_ratio",
    "jump_count",
    "intraday_skew",
    "vol_concentration",
    "taker_imbalance_autocorr",
    "intraday_drawdown",
    "overnight_gap",
    "amihud_intraday",
)

#: One construction per feature, frozen. ``CsZ(Rank(.))`` because the metric is a
#: rank correlation (so the outer rank is not a free choice) and because the raw
#: levels are not comparable across features (``amihud_intraday`` is in
#: quote-volume units). The residual regression therefore runs on a bounded,
#: per-day comparable scale.
FORMULAS = {name: f"CsZ(Rank({name}))" for name in FEATURES}

REGISTRATION = {
    "round": "dfq_ext_screen_2026_12_12",
    "purpose": (
        "Direction 2, stage B: decide whether any of the nine already-implemented 5m intraday "
        "features carries information orthogonal to the frozen base, before any of them is "
        "promoted into the DFQ grammar vocabulary."
    ),
    "authorization": "one development label batch; no candidate, no ledger, no NAV, no PPO",
    "window": list(WINDOW),
    "window_change": (
        "start moved from 2024-01-22 to 2024-02-01: flip_e1_qv_volnorm needs 20 days of epsilon "
        "volatility, so 2024-01-22..01-31 had an empty cross-section at every horizon. The move "
        "is the remedy declared in runs/dfq_h5_label_free_2026_12_12_a2b/REPORT.md section 6."
    ),
    "stage": STAGE,
    "horizon_days": HORIZON,
    "block_days": BLOCK,
    "base": {
        "members_source": "dfq_v3 residual_anchor fold0 initial pool",
        "prereg_sha256": "207bee7b4a44b4c483cccc0588a2fc78669284d87573572a3c95722bf78722bb",
        "registration_digest": "839087a2cd131a2ccd7a8a9c0dc8480c31e73f811e1a5fbd369a0ba54ad2da74",
    },
    "hypotheses": [{"name": name, "formula": FORMULAS[name], "direction": 1,
                    "definition": "Reinforcement_Learning/mining/features_5m.py, same-day "
                                  "aggregate of bars whose open time is inside the UTC day"}
                   for name in FEATURES],
    "statistic": (
        "per signal day: z-score the candidate cross-section, regress it on [1, z(base)] over the "
        "joint finite eligible set, keep the residual, and take its Spearman correlation with the "
        "z-scored forward 5-day label; the reported number is the mean over scorable days"
    ),
    "residual_rules": {
        "min_coins": 8,
        "min_days": 200,
        "ols": "ordinary least squares with an intercept, per day, joint finite set only",
        "residual_keep_ratio": 0.0,
    },
    "inference": {
        "bootstrap": BOOTSTRAP,
        "seed": SEED,
        "block_days": BLOCK,
        "sensitivity_blocks": [5, 10, 20],
        "alpha_one_sided": 0.05,
        "family": "single-step max-t over the nine fixed hypotheses",
        "interval": "ordinary 90% two-sided from the same draws",
    },
    "thresholds": {
        "point_residual_rank_ic": 0.012,
        "family_corrected_lower_bound": 0.0,
        "min_coverage": 0.60,
        "min_valid_days": 200,
        "note": "0.012 is half of the ~0.048 the apparatus needs for +2 bp/day as a portfolio "
                "factor; a screen must clear the half bar to be worth a portfolio test",
    },
    "power_budget": POWER_BUDGET,
    "budget": {"labels_read": 1, "ledgers": 0, "navs": 0, "new_candidates": 0, "ppo_runs": 0,
               "return_2026_access": 0, "cpu_hours": 1, "workers": 2},
    "stop_rules": [
        "stop before the label read if any panel's PIT coverage is below 0.60 on the window",
        "stop if the freeze digest on disk differs from the digest computed at start-up",
        "stop if a panel is not cutoff invariant at the three registered cutoffs",
        "record every hypothesis, including the ones that fail; do not re-run with a new window",
    ],
    "decision_rule": [
        "PROMOTE a feature only if its residual RankIC point estimate is >= +0.012 at the "
        "registered +1 direction, its family-corrected one-sided 5% lower bound is > 0, its "
        "coverage is >= 0.60 and it has >= 200 valid days",
        "NEGATIVE_SIGN records a reliably negative statistic as a next-round hypothesis only",
        "NO_EVIDENCE otherwise",
        "the round verdict is PROMOTE if at least one feature is PROMOTED, else NO_PROMOTION",
    ],
    "exposure": {
        "2024-02-01..2025-12-31": "already exposed development history for this repository",
        "2026": "sealed; no code path in this package builds a 2026 stage",
    },
}

CUTOFFS = ("2024-06-15", "2024-12-31", "2025-06-30")


def registration_digest() -> str:
    return hashlib.sha256(json.dumps(REGISTRATION, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, payload) -> Path:
    return cand.dump(path, payload)


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stage_for(horizon: int = HORIZON, *, with_labels: bool = False, cutoff=None, cache: int = 16):
    """The same label-free stage family the preflight used, on the new window."""
    base = load(V3 / "residual_anchor" / "variant.json")
    variant = {**base, "rebalance_days": int(horizon), "label_days": int(horizon)}
    end = cutoff or WINDOW[1]
    scoped = pre.variants.with_stages(variant, {STAGE: [WINDOW[0], end]})
    stage = pre.windows.stage_for(scoped, DATA, STAGE, tuple(scoped["stages"][STAGE]),
                                  with_labels=with_labels, cache=cache)
    if not with_labels and stage.labels is not None:
        raise RuntimeError("a label-free stage must not carry labels")
    return stage


def profile():
    return pre.profile_for(HORIZON)


def score_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Signal days whose 5-day exit still lands inside the window. No label involved."""
    start, maturity = pd.Timestamp(WINDOW[0]), pd.Timestamp(WINDOW[1])
    usable = index[(index >= start) & (index <= maturity)]
    return usable[usable + pd.Timedelta(days=1 + HORIZON) <= maturity]


def rebalance_dates(targets: pd.DataFrame, prof=None) -> pd.DatetimeIndex:
    prof = prof or profile()
    delay = pd.Timedelta(days=prof.signal_delay_days)
    anchor = pd.Timestamp(prof.anchor_date)
    start, maturity = pd.Timestamp(WINDOW[0]), pd.Timestamp(WINDOW[1])
    end = maturity - pd.Timedelta(days=1 + prof.rebalance_days)
    grid = (targets.index + delay - anchor).days % prof.rebalance_days == 0
    active = grid & (targets.index >= start) & (targets.index <= end) & targets.notna().any(axis=1)
    return targets.index[np.asarray(active)]
