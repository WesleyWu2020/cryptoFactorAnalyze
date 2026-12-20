"""The frozen design of the v4 round, written before any result exists.

Everything the round is allowed to decide later is decided here: the comparison
family, the step set, the block lengths, the MDE target, the reward calibration,
the negative-control design, the 5m gate and the stopping rule. The file is
hashed and the digest is copied to ``prereg.sha256``; later artefacts quote it so
a post-hoc change is visible.

Nothing in this round re-opens 2025 except the registered FTMUSDT attribution,
which is retrospective and does not move the verdict; nothing opens 2026 at all.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import common

DESIGN = {
    "id": "dfq_v4_2026-12-09",
    "round": "the next round after v3: paired fold ledgers, reward-mask repair, label negative control, one data-source verdict",
    "splits_utc": {"train": ["2024-01-01", "2024-12-31"],
                   "validation": ["2025-01-01", "2025-12-31"],
                   "test": ["2026-01-01", "2026-11-30"]},
    "sealed": {"window": ["2026-01-01", "2026-11-30"],
               "rule": "no Stage named test is constructed; no 2026 kline, label or 5m partition is read",
               "exception": "none"},
    "reused_v3_products": {
        "run": "Reinforcement_Learning/runs/dfq_v3_2026-12-09/residual_anchor",
        "folds": "folds/fold{0..3}/search/{dfq,random}_{41..45}/pool_{000000,001024,004096}.json",
        "rule": "formulas, directions and weights are taken as frozen; only the account is rebuilt",
    },
    "task1_paired_ledgers": {
        "arms": ["initial", "random", "dfq"],
        "steps": [1024, 4096],
        "primary_step": 1024,
        "primary_step_reason": "the checkpoint v3 froze from the 2024 out-of-fold curve; kept so the pair is comparable",
        "pairs": [["dfq", "initial"], ["dfq", "random"], ["random", "initial"]],
        "segments": "the four fold score windows, each account opened and liquidated inside its own window",
        "block_days_primary": 5,
        "block_days_sensitivity": [5, 10, 20],
        "draws": 10000,
        "seed": 20261209,
        "sided": "one",
        "alpha": 0.05,
        "power_target": 0.8,
        "economic_floor_bp_per_day": 2.0,
        "mde_rule": "(z_{1-alpha} + z_power) * block SE of the pooled paired mean",
        "two_questions": {
            "detect_vs_zero": "power to reject H0: effect = 0 at one-sided 5% when the true effect is +2 bp/day",
            "prove_at_least": "power for the one-sided lower bound to exceed +2 bp/day; needs a true effect above +2 by the SE, so it is reported as a curve, never as a pass/fail on the same data",
        },
        "old_scale_reference": {
            "values_bp_per_day": [13.6, 19.3],
            "status": "superseded: single-account extrapolation from 2024, not a paired increment; reported as a historical yardstick only",
        },
    },
    "task2_ftm": {
        "symbol": "FTMUSDT",
        "rule": "values[symbol] := NaN before grouping for every arm; groups, targets, funding and account rebuilt",
        "scope": "2025 confirmation window, frozen step and frozen ensembles",
        "status": "retrospective attribution; the registered 2025 verdict is unchanged",
    },
    "task3_reward": {
        "defect": "normalize(fill=True) zero-fills the candidate and the anchors before the residual mask is built, so the mask is identically eligible; block_se compacts non-finite days instead of keeping UTC blocks",
        "corrected": {
            "signal_mask": "eligible & finite(candidate) & finite(every anchor)",
            "ic_mask": "signal_mask & finite(label)",
            "rank": "zero-variance anchor columns dropped per day; remaining rank must reach min_rank",
            "degenerate": "sd(residual)/sd(candidate) < keep_ratio -> day refused, candidate zero-reward when it is the majority",
            "blocks": "(date - 2024-01-01).days // block_days; a block with no valid day is absent, a block keeps the days it has",
            "min_days": 40, "min_coins": 8, "se_floor": 0.02, "clip": 3.0, "min_rank": 2, "keep_ratio": 0.05,
        },
        "sensitivity": "the same estimator with the label also inside the regression mask (v3's reading of 'jointly valid')",
        "offline_sequence": "every event the frozen search admitted, per fold, re-scored three ways",
        "calibration": "per fold and per arm, reward -> z = (r - mean)/sd over that fold's admitted candidates",
        "agreement": "Spearman and top-decile overlap against the candidate's leave-one-in marginal IC in the next fold's score window",
        "decision_rule": "keep the residual reward only if the corrected version both (a) ranks candidates more like the next window than the level reward does, and (b) is not dominated by the end-to-end 2024 ablation already on record",
        "deferred": "residual_refit four-fold ablation",
    },
    "task4_negative_control": {
        "permutation": "whole UTC-day cross-sections moved in 5-day blocks; block order permuted with a fixed seed, no block keeps its own labels",
        "independence": "fit-window and score-window labels permuted separately; no block crosses a fold boundary",
        "budget": {"steps": 512, "validate_every": 256, "seeds": [41, 42]},
        "pipeline": "search -> checkpoint selection by the frozen rule on permuted labels -> acceptance on real prices and funding",
        "reported": "whether noise candidates are admitted, whether one is selected, and whether the selected ensemble clears the gates the real search failed",
        "status": "single run per fold; a process diagnostic. A false-positive rate needs the registered repeat count, which this round does not buy",
    },
    "task5_data_source": {
        "order": "freeze the gate, evaluate the gate on metadata and probes, only then look at a label",
        "gate": "Reinforcement_Learning/dfq_v4/data5m.py::GATE",
        "if_pass": "one falsifiable mechanism experiment: active-sell pressure then intraday recovery vs the following 3-day return, with imbalance-only and recovery-only controls, simple formula, same-budget random, and a single-candidate overlay on the frozen initial weights",
        "if_fail": "no new feature; deliver the quality audit and the executable gap list; do not fall through to a second source in the same round",
        "funding_path": "only if 5m is blocked: an event-timed funding signal that is not the legacy daily mean, under the same preregistration",
        "excluded": ["basis", "open interest", "premium: absent from data/crypto_quant.h5"],
    },
    "stopping": {
        "PPO_budget": "no expansion; the same-token, same-unique-candidate evidence does not exist yet",
        "residual_refit": "deferred to a later round",
        "new_2025_reads": "only frozen 2024-qualified candidates, executed once, with the exposure recorded",
    },
    "verification": {
        "static_scan": "factor_common.validation.scan_future_leaks over dfq_v4 and the frozen v3 package",
        "dynamic_cutoff": "frozen dfq ensemble recomputed with data truncated at 2024-09-30 and 2025-06-30",
        "max_abs_diff_tolerance": 1e-10,
        "mask_equality": "eligible and label masks compared element-wise across the truncation",
    },
}


def write(run: Path = common.RUNS, *, force: bool = False) -> dict:
    run = Path(run)
    path = run / "prereg.json"
    if path.exists() and not force:
        raise RuntimeError(f"{path} already exists; the design is frozen (use --force only to rebuild a draft)")
    payload = {**DESIGN,
               "registered_utc": pd.Timestamp.utcnow().isoformat(),
               "data": common.data_fingerprint(),
               "code": common.digests(),
               "code_combined": common.combined(common.digests())}
    common.dump(path, payload)
    digest = common.sha256_file(path)
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    print(f"prereg {digest}")
    return {"path": str(path), "sha256": digest}


if __name__ == "__main__":
    print(json.dumps(write(), indent=2))
