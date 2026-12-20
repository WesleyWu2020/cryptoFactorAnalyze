"""Out-of-fold selection on 2024 only, and the pre-registered 2025 gate.

The v1 delivery chose the checkpoint by 2025 full-year IC and then reported
2025 as the validation set, so selection and confirmation shared a window.
Here every checkpoint decision is made on sequential 2024 folds: a fold fits on
an earlier segment and scores on a later one, and the *same* rule is applied to
the full-2024 fit before any 2025 row is read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..runner import dump

PRIMARY_RULE = "strategy_mean_oof"
SECONDARY_RULE = "per_seed_oof"

#: Frozen before validation is opened. A pair of daily series must clear the
#: lower bound of these intervals to count as an increment.
GATE = {
    "id": "dfq_v2_expansion_gate_v1",
    "registered_utc": None,
    "primary_rule": PRIMARY_RULE,
    "steps": [0, 1024, 2048, 3072, 4096],
    "checks": {
        "G1_no_budget_degradation": {
            "statement": ("2024 out-of-fold mean score IC of the DFQ arm at 4096 tokens is not more than "
                          "0.005 below its own 1024 value"),
            "threshold": -0.005,
        },
        "G2_dfq_beats_random": {
            "statement": ("2025 daily paired difference of all-cost long-short net returns "
                          "(dfq - random) has a 5-day block bootstrap 95% lower bound above 0"),
            "threshold": 0.0,
        },
        "G3_increment_over_initial": {
            "statement": ("2025 daily paired difference of all-cost long-short net returns "
                          "(dfq - initial) has a 5-day block bootstrap 95% lower bound above 0"),
            "threshold": 0.0,
        },
    },
    "inference": {"block_days": 5, "draws": 10000, "seed": 20261208, "hac_lag": 3},
    "if_pass": "freeze formulas, direction, weights, checkpoint, costs and read-out, then open 2026 once",
    "if_fail": "2026 stays sealed; report which changes passed and whether expanding the PPO budget is justified",
}


def fold_table(window_result: dict, index: int) -> list[dict]:
    rows = []
    for arm in window_result["arms"]:
        for checkpoint in arm["score_checkpoints"]:
            rows.append({
                "fold": index, "fit_window": "..".join(window_result["fit_window"]),
                "score_window": "..".join(window_result["score_window"]),
                "strategy": arm["strategy"], "seed": arm["seed"], "step": checkpoint["step"],
                "score_ic": checkpoint["score_combination_pearson_ic"],
                "train_ic": checkpoint.get("combination_train_pearson_ic"),
                "baseline_score_ic": window_result["baseline_score_ic"],
                "reasons": json.dumps(arm["reasons"], sort_keys=True),
                "completion_rate": arm.get("completion_rate"),
                "unique_formulas": arm.get("unique_formulas"),
                "tokens_per_unique_valid_formula": arm.get("tokens_per_unique_valid_formula"),
                "accepted": arm.get("accepted"),
            })
    return rows


def load_folds(run: Path) -> tuple[pd.DataFrame, list[dict]]:
    frame_path = run / "folds" / "fold_scores.csv"
    frames = []
    windows = []
    for index in range(8):
        path = run / "folds" / f"fold{index}" / "search" / "window_result.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        windows.append({"index": index, "fit": payload["fit_window"], "score": payload["score_window"],
                        "baseline_ic": payload["baseline_score_ic"]})
        frames.append(pd.DataFrame(fold_table(payload, index)))
    if not frames:
        raise FileNotFoundError(f"no completed folds under {frame_path.parent}")
    return pd.concat(frames, ignore_index=True), windows


def oof_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.dropna(subset=["score_ic"])
    return (df.groupby(["strategy", "seed", "step"])["score_ic"].mean()
            .unstack("step"))


def choose(oof: pd.DataFrame, strategy: str) -> dict:
    """Primary rule: one step per strategy from the seed-mean OOF curve."""
    block = oof.loc[strategy]
    per_step = block.mean(axis=0)
    steps = [int(s) for s in per_step.index]
    best = max(steps, key=lambda s: (per_step.loc[s], -s))
    per_seed = {}
    for seed, row in block.iterrows():
        candidates = [int(s) for s in row.index if np.isfinite(row.loc[s])]
        per_seed[int(seed)] = max(candidates, key=lambda s: (row.loc[s], -s))
    return {"strategy": strategy, "primary_step": best,
            "primary_curve": {str(int(s)): float(per_step.loc[s]) for s in steps},
            "per_seed": per_seed,
            "seed_spread": {str(int(s)): float(block.loc[:, s].std(ddof=1)) for s in steps}}


def freeze_from_folds(frozen_run: Path, ablation_run: Path) -> dict:
    """Freeze one shared checkpoint for both arms from the 2024 folds only.

    Registered rule (fixed before any 2025 row is read): a single step ``s*`` is
    chosen as the argmax of the seed-mean 2024 out-of-fold score IC of the **DFQ**
    arm, ties going to the earlier step, and *both* arms are then read at ``s*``
    so "same token budget" holds literally. The per-arm argmax that the v1 run
    used is reported as a sensitivity, never as the decision.

    No validation or test panel is constructed here.
    """
    frame, windows = load_folds(ablation_run)
    oof = oof_matrix(frame)
    dfq = choose(oof, "dfq")
    rng = choose(oof, "random")
    step = int(dfq["primary_step"])
    steps = [int(s) for s in oof.columns]
    budget_check = dfq["primary_curve"]["4096"] - dfq["primary_curve"]["1024"]
    gate = {**GATE, "registered_utc": pd.Timestamp.utcnow().isoformat(),
            "selection_rule": "shared checkpoint from the DFQ 2024 out-of-fold curve"}
    decision = {
        "variant": json.loads((frozen_run / "variant.json").read_text())["name"],
        "fold_windows": windows, "primary_rule": "shared_step_dfq_oof",
        "step": step,
        "dfq_curve": dfq["primary_curve"], "random_curve": rng["primary_curve"],
        "dfq_per_seed_step": dfq["per_seed"], "step_seed_spread": dfq["seed_spread"],
        "sensitivity_per_arm_step": {"dfq": step, "random": rng["primary_step"]},
        "curve_gap_dfq_minus_random": {str(s): float(dfq["primary_curve"][str(s)] - rng["primary_curve"][str(s)])
                                       for s in steps},
        "G1_no_budget_degradation": {
            "observed": float(budget_check),
            "threshold": GATE["checks"]["G1_no_budget_degradation"]["threshold"],
            "pass": bool(budget_check >= GATE["checks"]["G1_no_budget_degradation"]["threshold"])},
        "selection_frozen_utc": pd.Timestamp.utcnow().isoformat(),
        "validation_read_before_this_file": False,
        "test_read_before_this_file": False,
    }
    dump(frozen_run / "selection.json", {"gate": gate, "decision": decision})
    dump(frozen_run / "gate.json", gate)
    return {"gate": gate, "decision": decision}


def freeze_selection(run: Path) -> dict:
    frame, windows = load_folds(run)
    oof = oof_matrix(frame)
    dfq = choose(oof, "dfq")
    rng = choose(oof, "random")
    budget_check = dfq["primary_curve"]["4096"] - dfq["primary_curve"]["1024"]
    gate = {**GATE, "registered_utc": pd.Timestamp.utcnow().isoformat()}
    decision = {
        "fold_windows": windows,
        "primary_rule": PRIMARY_RULE,
        "dfq": dfq, "random": rng,
        "G1_no_budget_degradation": {"observed": budget_check,
                                     "pass": bool(budget_check >= GATE["checks"]["G1_no_budget_degradation"]["threshold"])},
        "dfq_minus_random_by_step": {str(int(s)): float(dfq["primary_curve"][str(int(s))]
                                                        - rng["primary_curve"][str(int(s))])
                                     for s in [int(s) for s in oof.columns]},
        "selection_frozen_utc": pd.Timestamp.utcnow().isoformat(),
        "validation_read_before_this_file": False,
    }
    dump(run / "selection.json", {"gate": gate, "decision": decision})
    dump(run / "gate.json", gate)
    frame.to_csv(run / "folds" / "fold_scores.csv", index=False)
    return {"gate": gate, "decision": decision}


def selected_members(run: Path, strategy: str) -> dict:
    """Members of the checkpoint the frozen rule picked, from the full-2024 fit."""
    selection = json.loads((run / "selection.json").read_text())["decision"]
    step = selection[strategy]["primary_step"]
    return {"strategy": strategy, "step": step, "pools": members_at(run, strategy, step)}


def members_at(run: Path, strategy: str, step: int) -> dict:
    arms = json.loads((run / "fit" / "window_result.json").read_text())["arms"]
    out = {}
    for arm in arms:
        if arm["strategy"] != strategy or step not in [c["step"] for c in arm["checkpoints"]]:
            continue
        checkpoint = next(c for c in arm["checkpoints"] if c["step"] == step)
        out[int(arm["seed"])] = json.loads((run / "fit" / checkpoint["pool"]).read_text())["members"]
    return out
