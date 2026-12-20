"""Direction 2, stage C: is the intraday volatility sort anything more than a daily one?

The screen found ``rv_5m`` at residual RankIC -0.1183, three times the family's
historical best and three times the apparatus' break-even. That number cannot be
promoted on its own for three reasons recorded in the screen report: rank IC is
not net return, the most likely channel is a volatility/beta sort, and the
residual was taken against a composite dominated by ``lnto_20d`` rather than
against volatility itself.

This module runs the test that those three reasons demand, at portfolio
resolution rather than IC resolution:

1. **Does it beat the cheap proxies?** ``vol_20d`` (a 20-day realised vol already
   in the base) and ``|ret1|`` (one day of absolute return) are built with the
   same orientation, the same grouping and the same costs. If ``rv_5m`` does not
   beat both, it is the same factor at a higher data cost and the family closes.
2. **Does anything survive removing volatility?** ``rv5m_vol_neutral`` is the
   per-day residual of ``rv_5m`` on ``vol_20d``. If that arm's net return is zero,
   the effect is a volatility sort and nothing more.
3. **What is the beta?** Mandatory, not optional: BTC beta, equal-weight market
   beta, R-squared, and the realised-volatility spread between the two legs.

Everything is oriented so that a higher score means a higher expected return, so
every arm runs at ``factor_direction = +1`` and the negative sign lives in the
construction.

Scope and budget
----------------
One label batch and one ledger batch (five arms x three scenarios). No candidate
is implemented, no PPO, no 2026. The window is the exposed 2024-02-01 .. 2025-12-31.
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
OUT = ROOT / "Reinforcement_Learning" / "runs" / "dfq_vol_reversal_2026_12_12"

WINDOW = ("2024-02-01", "2025-12-31")
HORIZON = 5
BLOCK = 5
SEED = 20261212
BOOTSTRAP = 10_000
TOLERANCE = 1e-10

#: The delivered accounting policy, and the reason it is not the strict one.
#:
#: ``market.evaluate_stage`` passes ``strict_execution_prices=True``, which masks a
#: placeholder-kline open and halts any account holding into that date. On this data
#: that happens at 2025-01-07 FTMUSDT, so every arm stops in early January and the
#: measurement would cover 337 days instead of 706. ``dfq_v2/acceptance.py:165``
#: records that the delivered v1 numbers, the candspace ledgers and the B0
#: reconciliation all used ``False`` — last valid open, forced exit, each trade
#: registered. This round matches the delivered policy; the first build, which used
#: the strict flag out of habit, is recorded as amendment a1.
STRICT_EXECUTION_PRICES = False

#: The three measured numbers from the h=5 preflight, with what each governs.
POWER_BUDGET = {
    "rebalance_dates": 139,
    "risk_scored_dates": 133,
    "informative_dates": 112,
    "blocks_of_5_days": 27,
    "target_block_se_bp_per_day": 0.804,
    "required_daily_diff_sd_bp": 9.3,
    "derivation": "SE = sd_block / sqrt(139/5); SE <= 0.804 needs sd_block <= 4.18 bp/day, "
                  "i.e. an iid daily paired sd <= 9.3 bp/day",
    "note": "the 112 informative figure is a dilution factor, not a sample size: a zero-active "
            "overlay day is a genuine paired zero and stays in the SE denominator",
}

ARMS = {
    "rv5m": {
        "role": "candidate",
        "construction": "Neg(CsZ(Rank(rv_5m)))",
        "source": "5m panel, nine-feature build of 2026-12-12",
        "direction_applied": -1,
        "registered_direction_of_signal": "high intraday realised volatility -> low forward return",
    },
    "vol20d": {
        "role": "control",
        "construction": "Neg(CsZ(Rank(TsStd(ret1, 20))))",
        "source": "daily grammar; this formula is also base member vol_20d",
        "direction_applied": -1,
        "registered_direction_of_signal": "high 20-day realised volatility -> low forward return",
    },
    "absret1": {
        "role": "control",
        "construction": "Neg(CsZ(Rank(Abs(ret1))))",
        "source": "daily grammar",
        "direction_applied": -1,
        "registered_direction_of_signal": "large absolute one-day move -> low forward return",
    },
    "rv5m_vol_neutral": {
        "role": "diagnostic",
        "construction": "Neg(CsZ(residual of rv_5m on [1, vol20d], per day))",
        "source": "computed",
        "direction_applied": -1,
        "registered_direction_of_signal": "the part of intraday vol that is not the 20-day vol",
    },
    "base": {
        "role": "reference",
        "construction": "frozen five-member composite with archived weights",
        "source": "dfq_v3 residual_anchor fold0",
        "direction_applied": 1,
        "registered_direction_of_signal": "the incumbent",
    },
}

COMPARISONS = {
    "P1_rv5m_minus_vol20d": {"left": "rv5m", "right": "vol20d",
                             "question": "does the intraday measure beat the daily one?"},
    "P2_rv5m_minus_absret1": {"left": "rv5m", "right": "absret1",
                              "question": "does the intraday measure beat one day of |return|?"},
    "P3_vol_neutral_against_zero": {"left": "rv5m_vol_neutral", "right": None,
                                    "question": "does anything survive removing the 20-day vol span?"},
}

DIAGNOSTIC_COMPARISONS = {
    "rv5m_minus_base": ("rv5m", "base"),
    "vol20d_minus_base": ("vol20d", "base"),
    "absret1_minus_base": ("absret1", "base"),
}

REGISTRATION = {
    "round": "dfq_vol_reversal_2026_12_12",
    "purpose": (
        "Direction 2, stage C: decide at portfolio resolution whether the rv_5m volatility sort is "
        "an independent effect or a more expensive version of a daily volatility proxy, and report "
        "the beta and leg-volatility structure that determines whether the return is alpha."
    ),
    "authorization": "one label batch and one ledger batch; no candidate implementation, no PPO",
    "window": list(WINDOW),
    "horizon_days": HORIZON,
    "rebalance_days": HORIZON,
    "anchor_date": "2024-01-01",
    "groups": 5,
    "group_tie_policy": "symmetric_fractional",
    "costs": {"fee_per_side_bp": 5, "slippage_per_side_bp": 10, "funding": "real, strict mode",
              "primary_scenario": "all_costs"},
    "arms": ARMS,
    "comparisons": COMPARISONS,
    "diagnostic_comparisons": {key: list(value) for key, value in DIAGNOSTIC_COMPARISONS.items()},
    "base": {
        "members_source": "dfq_v3 residual_anchor fold0 initial pool",
        "prereg_sha256": "207bee7b4a44b4c483cccc0588a2fc78669284d87573572a3c95722bf78722bb",
        "registration_digest": "839087a2cd131a2ccd7a8a9c0dc8480c31e73f811e1a5fbd369a0ba54ad2da74",
    },
    "inference": {
        "bootstrap": BOOTSTRAP, "seed": SEED, "block_days": BLOCK,
        "sensitivity_blocks": [5, 10, 20],
        "alpha_one_sided": 0.05,
        "family": "single-step max-t over the three registered comparisons",
        "interval": "ordinary 90% two-sided from the same draws",
        "mde": "2.487 * block SE at 80% power for +2 bp/day against zero",
    },
    "thresholds": {
        "minimum_economic_effect_bp_per_day": 2.0,
        "rv5m_own_net_mean_bp_per_day": 0.0,
        "beats_both_proxies": "P1 and P2 simultaneously: paired mean > 0 and family lower bound > 0",
        "survives_vol_removal": "P3 paired mean > 0 and family lower bound > 0",
        "volatility_spread_reference": "long-leg minus short-leg trailing 20-day realised vol; a "
                                       "volatility sort must show a clearly negative spread",
    },
    "decision_rule": [
        "PRECISION_INSUFFICIENT if a comparison's MDE exceeds the larger of its point estimate and "
        "the 2 bp/day economic floor, or if fewer than 20 complete blocks are available",
        "VOL_PROXY if P1 or P2 fails: rv_5m is not better than the cheap proxy it must beat",
        "VOL_CHANNEL_ONLY if P3 fails: the effect is the 20-day volatility span and nothing more",
        "NOT_PROFITABLE if rv_5m's own all-cost net mean is <= 0",
        "CANDIDATE_HOLDS only if rv_5m is net positive, beats both proxies and survives P3",
    ],
    "power_budget": POWER_BUDGET,
    "budget": {"labels_read": 1, "ledger_batches": 1, "accounts": len(ARMS),
               "scenario_ledgers": 3 * len(ARMS), "new_candidates": 0, "ppo_runs": 0,
               "return_2026_access": 0},
    "stop_rules": [
        "stop if the freeze digest on disk differs from the digest computed at start-up",
        "stop if any arm's account status is not complete",
        "record every arm, including the ones that lose; never re-run with a flipped sign",
    ],
    "exposure": {
        "2024-02-01..2025-12-31": "already exposed development history",
        "2026": "sealed; no code path builds a 2026 stage",
    },
}


def registration_digest() -> str:
    return hashlib.sha256(json.dumps(REGISTRATION, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


#: Written after the first build and deliberately not folded into ``REGISTRATION``,
#: so the frozen digest still verifies. It changes one execution flag and nothing
#: else: no arm, comparison, threshold, window or cost was touched.
AMENDMENT_A1 = {
    "version": "a1",
    "date": "2026-12-12",
    "post_hoc": True,
    "trigger": (
        "The first build passed strict_execution_prices=True, which is what "
        "market.evaluate_stage does. All five accounts returned status=incomplete and "
        "halted between 2024-02-05 and 2025-01-06 (absret1 ran to 2025-05-21)."
    ),
    "change": {"field": "strict_execution_prices", "was": True, "now": False},
    "evidence": [
        "dfq_v2/acceptance.py:165 records that the delivered v1 metrics, the candspace "
        "ledgers and the B0 reconciliation all ran with strict_execution_prices=False, "
        "because the working-tree backtest quarantines placeholder-kline dates before the "
        "loop and any position held into such a date halts the account (2025-01-07 FTMUSDT).",
        "The observed halt of the base arm on 2025-01-06 is the day before that date, so "
        "the diagnosis is mechanical rather than statistical.",
    ],
    "not_changed": ["arms", "comparisons", "thresholds", "window", "horizon", "costs",
                    "bootstrap", "seed", "decision rule"],
    "cost": "the first build consumed one ledger batch without producing a usable account; "
            "the round therefore charges two ledger batches, not one",
    "note": "This amendment was written without any return having been read from a completed "
            "account; the accounts were incomplete, not merely unflattering.",
}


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


def stage():
    """Label-free stage: the accounts need prices and funding, not forward labels."""
    from Reinforcement_Learning.dfq_ext_screen_2026_12_12 import common as screen_common
    return screen_common.stage_for(HORIZON, with_labels=False, cache=8)


def stage_for_labels():
    """The one label-bearing stage, used only by the descriptive RankIC step."""
    from Reinforcement_Learning.dfq_ext_screen_2026_12_12 import common as screen_common
    return screen_common.stage_for(HORIZON, with_labels=True, cache=8)


def profile():
    return pre.profile_for(HORIZON)


def ext_panels() -> dict:
    from Reinforcement_Learning.dfq_ext_screen_2026_12_12 import panels5m
    return panels5m.load(ROOT / "Reinforcement_Learning" / "runs" / "dfq_ext_screen_2026_12_12"
                         / "ext_features.h5")
