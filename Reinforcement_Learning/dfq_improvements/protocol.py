"""Shared calendar, data, execution assumptions and registration."""
from pathlib import Path

import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10.common import dump, sha256_file
from Reinforcement_Learning.dfq_h5_preflight_2026_12_12.common import EXECUTION
from Reinforcement_Learning.market import Stage
from Reinforcement_Learning.runner import read_config
from factor_common.profiles import resolve_profile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Reinforcement_Learning/runs/dfq_improvements_2026_12_13"
CONFIG = ROOT / "Reinforcement_Learning/configs/dfq_next_h5.json"
DATA = ROOT / "data/crypto_quant.h5"
BARS = ROOT / "data/crypto_quant_5m/klines"
EXCLUSIONS = BARS.parent / "quality_exclusions.json"
HOLD = 5
START = "2024-02-01"
END = "2025-09-30"
FOLDS = (
    ("2024-09-30", "2024-10-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-03-31"),
    ("2025-03-31", "2025-04-01", "2025-06-30"),
    ("2025-06-30", "2025-07-01", END),
)
CUTOFFS = ("2024-06-15", "2024-12-31", "2025-06-30")
SEEDS = (41, 42, 43, 44, 45)
STEPS = 4096
SYNTAX_WINDOW = ("2024-04-01", "2024-06-30")
SEED = 20261213
TOP_K = 5
RANDOM_CANDIDATES = 25
RANDOM_AUDIT = 5
FULL_FAST = 10
DRAWS = 10_000
BLOCK = 5
FAMILY_SIZE = 17
FLOOR_BP = 2.0
TOLERANCE = 1e-10
MIN_COVERAGE = 0.70

MECHANISM = {
    "A": "eligible cross-sectional z-score of -ret1",
    "B": "eligible percentile of 5m buy-share lag-1 correlation (high direction)",
    "C": "A * (1-B)",
    "D": "A * (1 - percentile(abs(daily taker_share - 0.5)))",
    "E": "Neg(CsZ(Rank(TsStd(ret1, 20)))) on the common universe",
}

REGISTRATION = {
    "scope": "historical development; no PPO, Q4 2025 or 2026 observations",
    "calendar": {"start": START, "end": END, "folds": FOLDS, "cutoffs": CUTOFFS},
    "execution": {"hold": HOLD, **EXECUTION, "strict_execution_prices": False,
                  "account": "open at signal+1, liquidate at signal+1+hold, within fold"},
    "syntax": {"seeds": SEEDS, "steps_per_seed": STEPS, "max_tokens": 20,
               "window_copies": [10, 1], "unweighted_and_frequency_matched": True,
               "market_window": SYNTAX_WINDOW, "identity": "signed long-short target, rounded to 12 decimals"},
    "mechanism": {"arms": MECHANISM, "direction": 1, "ties": "average rank / count",
                  "compare": ["C-A", "C-D"], "controls": ["A", "B", "E"],
                  "common_pool": "all five signals defined, >=8 names",
                  "5m_quality": "288 distinct aligned open times, exact UTC closes, source exclusions, all shares valid",
                  "advancement": "positive C net, both later-fold net gains >2 bp/day and joint lower bounds >0, "
                                 "both gains and controlled IC positive in a majority of folds"},
    "ranking": {
        "candidate_source": "A-E plus first 25 distinct nontrivial structures from fixed-seed legacy vocabulary with bounded mask",
        "candidate_direction": "fixed high for every formula and oriented template",
        "initial_pool": "five INITIAL_FORMULAS freshly fit on each fold's matured training labels",
        "methods": ["random", "single_ic", "pool_ic", "marginal_ic", "residual", "fast", "full"],
        "fast": "residual IC / max(block SE, .02) + 0.5 * lower quartile of three calendar segment ICs / .02 "
                "- 0.05 * (AST tokens/20 + max lookback/60)",
        "full": "fast + 0.25 * all-cost net bp/day/10 + 0.25 * (1 - nearest signed target overlap); extra turnover penalty 0",
        "full_account_sample": {"top_fast": FULL_FAST, "random_from_rest": RANDOM_AUDIT,
                                "missing": "not evaluated; common-ledger comparisons use common ledger subset"},
        "top_k": TOP_K, "minimum_training_coverage": MIN_COVERAGE,
        "minimum_training_ic_days": 40, "minimum_coins_for_ic": 8,
        "advancement": "positive later-fold Spearman in >2 folds and >2 bp/day improvement over single IC and "
                       "the random expectation on the common subset, with joint lower bounds >0",
    },
    "inference": {"seed": SEED, "draws": DRAWS, "block_days": BLOCK, "economic_floor_bp": FLOOR_BP,
                  "two_sided_simultaneous_coverage": 0.90, "target_power": 0.80,
                  "family": "mechanism net contrasts and reward forward net contrasts, Bonferroni across "
                            "17 registered contrasts, joint calendar block resampling across candidate returns"},
}


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    import json
    body = json.loads(json.dumps(REGISTRATION))
    if path.exists():
        if json.loads(path.read_text()) != body:
            raise RuntimeError("registration changed")
    else:
        dump(path, body)
    (out / "prereg.sha256").write_text(sha256_file(path) + "\n")


def stage(end=END, *, start=START, with_labels=False, extended=None):
    if not pd.Timestamp(START) <= pd.Timestamp(start) < pd.Timestamp(end) <= pd.Timestamp(END):
        raise ValueError("stage outside the frozen research calendar")
    config = read_config(CONFIG)
    config["stages"] = {"train": (start, end)}
    return Stage(DATA, config, "train", with_labels=with_labels,
                 feature_set="ext_v1" if extended else "legacy", ext_path=extended)


def profile():
    return resolve_profile("perp_1d", {"rebalance_days": HOLD, **EXECUTION})


def grid(index, start, end):
    prof = profile()
    delay = pd.Timedelta(days=prof.signal_delay_days)
    shifted = index + delay
    return index[(index >= pd.Timestamp(start))
                 & (shifted + pd.Timedelta(days=HOLD) <= pd.Timestamp(end))
                 & ((shifted - pd.Timestamp(prof.anchor_date)).days % HOLD == 0)]
