"""Candidate-space and scorer-capability round — paths, frozen registration, fingerprints.

Two questions, one mechanism, one frozen library
------------------------------------------------
1. Does a mechanism-constrained library of 12-24 deduplicated formulas contain an
   economically meaningful full-cost increment over the frozen five-formula base?
2. Can a training-window scorer identify, in advance, the candidate that carries
   a net increment in the next window?

The mechanism is **attention-conditioned idiosyncratic shock**: an idiosyncratic
(market-model residual) move is expected to *continue* in low-attention coins
(slow information diffusion) and to *reverse* in high-attention coins
(attention-driven overshoot). This is a sign-flip interaction. It is not the
lead-lag catch-up mechanism, which the research ledger already rejected four
times (``lead_lag_catchup_factor``, ``LeadLag_BetaSpillover_Factor``,
``LeadLag_Catchup_Gap_V1_probe_vetoed``, ``intraday_market_response_gap_factor``).

Everything in ``REGISTRATION`` is frozen before any score-window return is read.
The machine-readable copy is written and hashed by ``scorers.freeze`` and checked
by ``ledger.execute``; ``verify`` re-checks that no registered value moved.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "crypto_quant.h5"
V3 = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v3_2026-12-09"

RUNS = ROOT / "Reinforcement_Learning" / "runs" / "candspace_2026-12-10"
AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "candspace_2026-12-10"

#: 2024 folds copied verbatim from the frozen v3 variant. Read, never re-derived.
FOLDS = (
    (("2024-01-01", "2024-03-31"), ("2024-04-01", "2024-05-31")),
    (("2024-01-01", "2024-04-30"), ("2024-06-01", "2024-07-31")),
    (("2024-01-01", "2024-06-30"), ("2024-08-01", "2024-09-30")),
    (("2024-01-01", "2024-08-31"), ("2024-10-01", "2024-11-30")),
)
SEGMENTS = tuple(fold[1] for fold in FOLDS)

WEIGHT = 0.10               # fixed overlay weight, every candidate
HORIZON = 3                 # label hold in days (matches the frozen variant)
BLOCK = 5
BLOCKS = (5, 10, 20)
SEED = 20261210
BAR_BP_PER_DAY = 2.0        # economic target for the full-cost increment

BETA_WINDOW = 60            # trailing days for the market-model beta
VOL_WINDOW = 20             # trailing days for the idiosyncratic scale
ATT_WINDOW = 20             # trailing days for the relative-activity attention proxy
PLACEBO_SEED = 20261210
RANDOM_DRAWS = 10000
TOP_K = 5                   # fixed K for the Top-K comparison
MIN_CROSS_SECTION = 10      # minimum eligible coins for a usable fit-window day

#: Every candidate is stored already oriented so that **higher = expected higher
#: forward relative return**. ``direction`` is therefore applied at construction
#: and every overlay uses +1.
CANDIDATES = (
    # --- core: attention-conditioned idiosyncratic shock (sign flip) ----------
    {"name": "flip_e1_qv_cont", "kind": "flip", "epsilon_days": 1,
     "attention": "qv", "mode": "continuous", "volnorm": False, "direction": 1,
     "role": "core",
     "formula": "eps1 * (0.5 - pct_rank(quote_volume))"},
    {"name": "flip_e1_qv_bin", "kind": "flip", "epsilon_days": 1,
     "attention": "qv", "mode": "tercile", "volnorm": False, "direction": 1,
     "role": "core",
     "formula": "eps1 * (+1 if attention_qv in bottom tercile, -1 if top, 0 middle)"},
    {"name": "flip_e1_tc_cont", "kind": "flip", "epsilon_days": 1,
     "attention": "tc", "mode": "continuous", "volnorm": False, "direction": 1,
     "role": "core",
     "formula": "eps1 * (0.5 - pct_rank(trade_count))"},
    {"name": "flip_e1_rel_cont", "kind": "flip", "epsilon_days": 1,
     "attention": "rel", "mode": "continuous", "volnorm": False, "direction": 1,
     "role": "core",
     "formula": "eps1 * (0.5 - pct_rank(log(quote_volume / 20d mean quote_volume)))"},
    {"name": "flip_e3_qv_cont", "kind": "flip", "epsilon_days": 3,
     "attention": "qv", "mode": "continuous", "volnorm": False, "direction": 1,
     "role": "core",
     "formula": "eps3 * (0.5 - pct_rank(quote_volume))"},
    {"name": "flip_e3_tc_cont", "kind": "flip", "epsilon_days": 3,
     "attention": "tc", "mode": "continuous", "volnorm": False, "direction": 1,
     "role": "core",
     "formula": "eps3 * (0.5 - pct_rank(trade_count))"},
    {"name": "flip_e5_qv_cont", "kind": "flip", "epsilon_days": 5,
     "attention": "qv", "mode": "continuous", "volnorm": False, "direction": 1,
     "role": "core",
     "formula": "eps5 * (0.5 - pct_rank(quote_volume))"},
    {"name": "flip_e1_qv_volnorm", "kind": "flip", "epsilon_days": 1,
     "attention": "qv", "mode": "continuous", "volnorm": True, "direction": 1,
     "role": "core",
     "formula": "eps1/sigma_idio * (0.5 - pct_rank(quote_volume))"},
    # --- controls ------------------------------------------------------------
    {"name": "ctrl_mom_e1", "kind": "plain", "epsilon_days": 1, "direction": 1,
     "role": "control", "formula": "eps1  (unconditional continuation)"},
    {"name": "ctrl_rev_e1", "kind": "plain", "epsilon_days": 1, "direction": -1,
     "role": "control", "formula": "-eps1  (unconditional reversal)"},
    {"name": "ctrl_mom_e3", "kind": "plain", "epsilon_days": 3, "direction": 1,
     "role": "control", "formula": "eps3  (unconditional continuation)"},
    {"name": "ctrl_rev_e3", "kind": "plain", "epsilon_days": 3, "direction": -1,
     "role": "control", "formula": "-eps3  (unconditional reversal)"},
    {"name": "ctrl_beta", "kind": "beta", "direction": 1,
     "role": "control", "formula": "beta_60d  (market-model beta level)"},
    {"name": "ctrl_att_qv", "kind": "attention", "attention": "qv", "direction": 1,
     "role": "control", "formula": "pct_rank(quote_volume)  (attention level)"},
    {"name": "ctrl_att_tc", "kind": "attention", "attention": "tc", "direction": 1,
     "role": "control", "formula": "pct_rank(trade_count)  (attention level)"},
    {"name": "ctrl_abs_eps1", "kind": "plain", "epsilon_days": 1, "direction": -1,
     "role": "control", "formula": "-|eps1|  (idiosyncratic move magnitude)"},
    {"name": "ctrl_max5", "kind": "max", "window": 5, "direction": -1,
     "role": "control", "formula": "-max(ret1 over 5d)  (lottery / MAX control)"},
    {"name": "ctrl_placebo", "kind": "placebo", "epsilon_days": 1,
     "attention": "qv", "direction": 1,
     "role": "control",
     "formula": "eps1 * (0.5 - shuffled pct_rank(quote_volume))  (fixed seed)"},
)
CANDIDATE_NAMES = tuple(item["name"] for item in CANDIDATES)
CANDIDATE_BY_NAME = {item["name"]: item for item in CANDIDATES}

SCORERS = ("pearson_ic", "residual_ic", "trading_proxy")

REGISTRATION = {
    "mechanism": "attention_conditioned_idiosyncratic_shock",
    "mechanism_statement": (
        "An idiosyncratic (market-model residual) move continues in low-attention "
        "coins and reverses in high-attention coins. Attention is proxied by the "
        "cross-sectional percentile of same-day activity."
    ),
    "competing_explanations": [
        "unconditional continuation: +eps",
        "unconditional short-term reversal: -eps",
        "market beta exposure: beta level (eps removes beta*market by construction)",
        "attention level premium: attention percentile",
        "idiosyncratic volatility / lottery: |eps| and MAX5",
        "placebo interaction with a shuffled attention ranking",
    ],
    "falsification": (
        "If the flip candidate's marginal contribution over the best of its direct "
        "controls (ctrl_mom_e1, ctrl_rev_e1, ctrl_att_qv) has a 90% block lower "
        "bound <= 0, the sign-flip interaction adds nothing and the mechanism is "
        "recorded as not distinguishable."
    ),
    "candidates": [dict(item) for item in CANDIDATES],
    "candidate_count": len(CANDIDATES),
    "weight": WEIGHT,
    "horizon_days": HORIZON,
    "beta_window_days": BETA_WINDOW,
    "vol_window_days": VOL_WINDOW,
    "attention_window_days": ATT_WINDOW,
    "placebo_seed": PLACEBO_SEED,
    "folds": [[list(fit), list(score)] for fit, score in FOLDS],
    "scorers": list(SCORERS),
    "scorer_definitions": {
        "pearson_ic": "mean daily Pearson correlation of z(candidate) with the z-scored forward label, fit window only",
        "residual_ic": "per-day cross-sectional regression of z(candidate) on z(base), then mean daily RankIC of the residual, fit window only",
        "trading_proxy": (
            "mean daily 5-group long-short gross increment of the 10% overlay vs the base "
            "on raw forward returns, minus the turnover-derived fee+slippage increment, "
            "fit window only"
        ),
    },
    "top_k": TOP_K,
    "min_cross_section": MIN_CROSS_SECTION,
    "comparisons": ["candidate-base"],
    "block_days": BLOCK,
    "sensitivity_blocks": list(BLOCKS),
    "economic_target_bp_per_day": BAR_BP_PER_DAY,
    "accounting": {
        "universe": "PIT Top50", "execution": "next open", "hold_days": 3,
        "groups": 5, "fee_bp": 5, "slippage_bp": 10, "funding": "real",
        "liquidation": "per fold, explicit",
    },
    "acceptance": [
        "pooled all_costs point estimate >= +2 bp/day",
        "90% block interval (5-day blocks) lower bound > 0",
        "at least 3 of 4 folds positive",
        "mechanism contrast: paired difference vs the best direct control has a 90% block lower bound > 0",
        "search correction: White reality-check p < 0.05 over the whole registered library",
    ],
    "stop_rules": [
        "stop before any score-window return is read if PIT coverage of any candidate "
        "falls below min_coverage on any fold",
        "stop if a candidate exactly duplicates another (same daily ranking or same "
        "5-group target); the duplicate is recorded and dropped",
        "record, never re-tune, a failing formula, window or direction",
    ],
    "min_coverage": 0.60,
    "random_baseline": {
        "scheme": "uniform without replacement, K of N, 10000 draws, fixed seed",
        "seed": SEED,
    },
    "sealed": {
        "2025": "candidate returns stay sealed unless every 2024 acceptance condition holds",
        "2026": "sealed for this round, no exception",
    },
    "existing_exposure": (
        "2025 is not a clean holdout: funding_settlement_squeeze_factor's IS window is "
        "2024-01-01..2025-12-31 and dfq v3 treats 2025 as a validation stage. If 2025 is "
        "ever opened it must be labelled an exposed sample."
    ),
}

CODE_FILES = (
    "factor_common/backtest.py",
    "factor_common/funding.py",
    "factor_common/grouping.py",
    "factor_common/labels.py",
    "factor_common/metrics.py",
    "factor_common/profiles.py",
    "factor_common/value_engine.py",
    "factor_common/data_provider.py",
    "Reinforcement_Learning/market.py",
    "Reinforcement_Learning/pool.py",
    "Reinforcement_Learning/grammar.py",
    "Reinforcement_Learning/dfq_v2/acceptance.py",
    "Reinforcement_Learning/dfq_v2/grammar2.py",
    "Reinforcement_Learning/dfq_v2/windows.py",
    "Reinforcement_Learning/dfq_v2/variants.py",
    "Reinforcement_Learning/dfq_v4/power.py",
    "Reinforcement_Learning/mining/inference.py",
    "Reinforcement_Learning/mining/marginal.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def combined(values: dict) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def digests() -> dict:
    out = {}
    for name in CODE_FILES:
        path = ROOT / name
        if path.is_file():
            out[name] = sha256_file(path)
    for path in sorted((ROOT / "Reinforcement_Learning" / "candspace_2026_12_10").glob("*.py")):
        out[str(path.relative_to(ROOT))] = sha256_file(path)
    return out


def registration_digest() -> str:
    return combined(REGISTRATION)


def data_fingerprint(path: Path = DATA) -> dict:
    path = Path(path)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def dump(path: Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def load(path: Path):
    return json.loads(Path(path).read_text())
