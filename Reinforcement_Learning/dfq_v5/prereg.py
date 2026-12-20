"""The Block-0 registration: what is frozen, and the gate that decides S0.

Written before any number is produced. It fixes the estimator grid, the negative
control, the two S0 conditions and the stop rule, so a later report cannot pick
the estimator that looks best and call it the repair.

The registration is stored as a canonical-JSON digest next to the payload. A
change after freezing is not allowed to rewrite it: it goes into
``prereg_delta.json`` as ``{field, before, after, why, kind}`` with ``kind`` one of
``bug`` (the implementation did not compute the registered quantity) or
``structural`` (the registered quantity was not the right one to measure).
"""
from __future__ import annotations

from pathlib import Path

from . import baseline, common

REGISTRATION = {
    "round": "dfq_v5_block0",
    "purpose": ("Repair the baseline-weight measurement, then ask whether the measured "
                "increment of the mined ensembles survives that repair. No search, no "
                "rollout, no new candidate, no 2025/2026 label."),
    "reused_objects": {
        "pools": "runs/dfq_v3_2026-12-09/residual_anchor/folds/fold{k}/search/{arm}_{seed}/pool_NNNNNN.json",
        "variant": "runs/dfq_v3_2026-12-09/residual_anchor/variant.json",
        "folds": "the four 2024 folds as frozen in the variant (fit/score pairs)",
        "execution": "delivered semantics: next open, 3-day hold, 5 groups, 5 bp fee, "
                     "10 bp slippage, real funding, explicit final liquidation",
    },
    "estimators": {
        "reported": list(baseline.ESTIMATORS),
        "lambda_grid": list(baseline.LAMBDA_GRID),
        "primary": "shrink0.50",
        "definition": ("Only the five declared anchors' weights are rewritten; every mined "
                       "member keeps its archived weight, formula and order."),
        "delivered": "the pool's own Adam-refit anchor weights (reproduces v4)",
        "shrink": "(1-lam) * own + lam * equal_magnitude(own); convex, componentwise",
        "equal": "equal magnitude, own sign; a zero weight stays zero",
        "frozen": "the fold's step-0 anchor weights on both legs",
    },
    "steps": {"arms": list(baseline.ARMS) if hasattr(baseline, "ARMS") else ["dfq", "random"],
              "checkpoints": [1024, 2048, 3072, 4096],
              "why_not_0": "the step-0 pool IS the baseline leg; it adds no arm"},
    "inference": {"block_days": 5, "sensitivity": [10, 20], "draws": 10000,
                  "seed": 20261209, "sided": "one", "alpha": 0.05,
                  "segments": "one per fold, no block across a seam"},
    "negative_control": {
        "what": ("re-fit the five anchors on a 5-day block permutation of the same fit-window "
                 "labels, then evaluate the resulting baseline on the REAL score window"),
        "block_days": 5, "repeats_per_fold": 3, "seeds": [20261210, 20261211, 20261212],
        "statistic": "mean_bp(baseline_permuted) - mean_bp(baseline_real), per fold and rep",
        "sample": "12 draws (4 folds x 3 repeats)",
        "not_claimed": "one round of repeats is a stability diagnostic, not a false-positive rate",
    },
    "gate_S0": {
        "condition_a": {"name": "permutation drift", "threshold_bp_per_day": 5.0,
                        "statistic": "standard deviation of the 12 draws"}
        ,
        "condition_b": {"name": "real-label movement", "threshold_bp_per_day": 0.5,
                        "statistic": ("|pooled mean_bp(arm - baseline | candidate estimator) "
                                      "- pooled mean_bp(arm - baseline | delivered)| at the "
                                      "registered primary comparison dfq1024")},
        "order": list(baseline.GATE_ORDER),
        "rule": ("Walk the registered order; the first estimator that satisfies BOTH conditions "
                 "becomes the round's baseline rule. If none does, Block 0 fails, Block 1 does "
                 "not start, and the finding is that the baseline cannot be stabilised by "
                 "re-weighting alone."),
        "delivered_is_not_a_candidate": ("delivered is reported everywhere but cannot pass the "
                                         "gate: condition_a is exactly the defect it exhibits."),
    },
    "metrics": {
        "primary": "all_costs daily return, bp/day, long_short book",
        "reported": ["gross", "all_costs", "paired block interval", "SE", "MDE at 80%/one-sided 5%",
                     "per-fold mean", "daily RankIC of the arm and of the baseline"],
        "power_split": ("report P(detect +2bp vs 0) and P(prove >= +2bp) separately; the second is "
                        "alpha by construction when the true effect equals the floor"),
    },
    "stop_rules": [
        "no new candidate is admitted while S0 is unpassed",
        "no checkpoint, threshold or holding period is changed to make S0 pass",
        "2026 is not read by any code path of this round",
        "a fold whose archived pool is missing is reported missing, never re-searched",
    ],
    "not_done": [
        "no PPO rollout; the search layer is untouched",
        "no 2025 or 2026 label query",
        "no change to factor_common or to the v1-v4 artefacts",
        "no OOF lambda: the shrinkage strength is a fixed grid, not fitted on the same folds",
    ],
}


def payload() -> dict:
    return {"registration": REGISTRATION, "digest": common.combined(REGISTRATION)}


def write(out: Path = common.RUNS, *, force: bool = False) -> dict:
    path = Path(out) / "prereg.json"
    if path.is_file() and not force:
        return common.load(path)
    body = {"digest": common.combined(REGISTRATION), "registration": REGISTRATION,
            "code": common.digests(), "data": common.data_fingerprint(),
            "utc": None}
    common.dump(path, body)
    return body
