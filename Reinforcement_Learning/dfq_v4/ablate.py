"""Offline reward ablation on the frozen 2024 candidate sequence.

The candidate sequence is **not** regenerated. For each fold, every event that the
frozen search actually admitted (``accepted`` / ``accepted_with_eviction``) is
re-read from ``candidates.jsonl`` and re-scored three ways on the fold's own fit
window:

``level``     the candidate's own cross-sectional IC on the filled normalised
              panel — the v1/v2 reward object;
``v3``        ``dfq_v3.reward.residual_reward`` on the filled panels, exactly as
              the pool called it;
``corrected`` ``residual_reward_fixed`` on the raw panels with UTC date blocks.

Common scale
------------
The registered calibration (fixed before the numbers were read): inside each
fold and each arm, every reward series is standardised as
``z = (r - mean) / sd`` over that fold's admitted candidates. Only the ordering
and the shape carry over — the scales of a residual t-statistic and a pool IC are
not comparable otherwise.

Agreement with realised performance
-----------------------------------
Each candidate is then scored on the **next** fold's score window — dates the
fit never saw — by its leave-one-in marginal IC: the 90/10 blend
``(1-w) z(initial) + w z(candidate)`` against the frozen 3-day label, paired
against the initial blend on the same days (``mining.marginal.marginal_series``).
A reward that ranks candidates the way the next window does is doing its job; a
reward whose ordering is unrelated to it is noise with a sign.

Fold 3 has no next fold inside 2024, so it contributes to the reward-shape
statistics but not to the agreement statistics. Nothing in 2025 or 2026 is read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..dfq_v2 import grammar2, windows
from ..market import INITIAL_FORMULAS
from ..mining import marginal as M
from ..pool import daily_ic, finite_mean, normalize
from . import common, rewardx

ACCEPTED = {"accepted", "accepted_with_eviction"}


def _admitted(run: Path, fold: int, seeds) -> list[dict]:
    rows, seen = [], set()
    for seed in seeds:
        path = run / "folds" / f"fold{fold}" / "search" / f"dfq_{seed}" / "candidates.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("reason") not in ACCEPTED or not event.get("formula"):
                continue
            key = (event["formula"], seed)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"formula": event["formula"], "seed": seed,
                         "token_step": event.get("token_step"),
                         "logged_reward": event.get("reward"),
                         "logged_basis": event.get("reward_basis"),
                         "logged_single_ic": event.get("single_train_pearson_ic"),
                         "logged_combination_ic": event.get("combination_train_pearson_ic"),
                         "pool_size": event.get("pool_size")})
    return rows


def _z(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if finite.sum() < 2:
        return np.full_like(values, np.nan)
    mean, sd = values[finite].mean(), values[finite].std(ddof=1)
    out = np.full_like(values, np.nan)
    if sd > 0:
        out[finite] = (values[finite] - mean) / sd
    else:
        out[finite] = 0.0
    return out


def _agreement(reward: dict, realised: dict) -> dict:
    keys = [k for k in reward if k in realised and np.isfinite(reward[k]) and np.isfinite(realised[k])]
    if len(keys) < 5:
        return {"n": len(keys), "spearman": None, "top_decile_overlap": None}
    a = np.array([reward[k] for k in keys])
    b = np.array([realised[k] for k in keys])
    rho = spearmanr(a, b).statistic if a.std() > 0 and b.std() > 0 else float("nan")
    k = max(1, int(round(0.1 * len(keys))))
    top_a = set(np.array(keys)[np.argsort(-a)[:k]])
    top_b = set(np.array(keys)[np.argsort(-b)[:k]])
    return {"n": len(keys), "spearman": float(rho) if np.isfinite(rho) else None,
            "top_decile_overlap": len(top_a & top_b) / k}


def run_fold(variant: dict, data: Path, run: Path, fold: int, seeds, *,
             label_in_mask: bool = False) -> dict:
    grammar = grammar2.make_grammar(variant)
    fit_window = windows.fold_windows(variant)[fold][0]
    stage = windows.stage_for(variant, data, "fit", fit_window, cache=48)
    eligible = stage.eligible.to_numpy()
    labels = stage.labels.to_numpy()
    sample = stage.sample
    eligible_s = eligible[sample]
    labels_s = labels[sample]
    dates = stage.open.index[sample]

    anchors_raw = [stage.evaluator(grammar.parse_formula(formula)).to_numpy(dtype=float)[sample]
                   for formula in INITIAL_FORMULAS.values()]
    anchors_filled = [normalize(a, eligible_s, fill=True) for a in anchors_raw]
    initial_members = [{"name": k, "formula": v,
                        "ast": grammar.parse_formula(v).record(),
                        "rpn": grammar.parse_formula(v).rpn(), "weight": 1.0}
                       for k, v in INITIAL_FORMULAS.items()]
    base_values = stage.values([initial_members], grammar)

    next_fold = fold + 1
    next_stage = None
    if next_fold < len(variant["folds"]):
        next_stage = windows.stage_for(variant, data, "score",
                                       windows.fold_windows(variant)[next_fold][1], cache=48)
        next_base = next_stage.values([initial_members], grammar)

    rows = []
    for item in _admitted(run, fold, seeds):
        node = grammar.parse_formula(item["formula"])
        raw = stage.evaluator(node).to_numpy(dtype=float)[sample]
        filled = normalize(raw, eligible_s, fill=True)
        level = finite_mean(daily_ic(filled, labels_s)[0])
        v3 = rewardx.residual_reward_v3(filled, anchors_filled, labels_s, eligible_s)
        fixed = rewardx.residual_reward_fixed(raw, anchors_raw, labels_s, eligible_s, dates,
                                              config=variant.get("residual"),
                                              label_in_mask=label_in_mask)
        row = {**item, "level_reward": level,
               "v3_reward": v3["reward"], "v3_basis": v3["basis"],
               "fixed_reward": fixed["reward"], "fixed_basis": fixed["basis"],
               "raw_coverage": fixed["components"].get("raw_coverage"),
               "fixed_valid_days": fixed["components"].get("valid_days"),
               "v3_valid_days": v3["components"].get("valid_days"),
               "fixed_blocks": fixed["components"].get("blocks"),
               "v3_blocks": v3["components"].get("blocks"),
               "fixed_rejected": fixed["components"].get("rejected"),
               "v3_rejected": v3["components"].get("rejected"),
               "fixed_se": fixed["components"].get("se_used"),
               "v3_se": v3["components"].get("se_used"),
               "next_fold_marginal": None}
        if next_stage is not None:
            panel = next_stage.evaluator(node)
            score = next_stage.eligible
            series = M.marginal_series(panel, next_base, next_stage.labels, eligible=score)
            row["next_fold_marginal"] = float(series.mean()) if series.notna().any() else None
            row["next_fold_days"] = int(series.notna().sum())
        rows.append(row)

    frame = pd.DataFrame(rows)
    reward_cols = {"level": "level_reward", "v3": "v3_reward", "fixed": "fixed_reward"}
    shape = {}
    for name, column in reward_cols.items():
        values = frame[column].to_numpy(dtype=float)
        basis = frame["v3_basis" if name == "v3" else ("fixed_basis" if name == "fixed" else "logged_basis")] \
            if (name != "level") else pd.Series(["level"] * len(frame))
        shape[name] = {
            "n": int(len(values)), "finite": int(np.isfinite(values).sum()),
            "unavailable": int(np.isnan(values).sum()),
            "zero_reward": int((values == 0).sum()),
            "positive": int((values > 0).sum()), "negative": int((values < 0).sum()),
            "median_abs": float(np.nanmedian(np.abs(values))) if np.isfinite(values).any() else None,
            "sd": float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else None,
            "bases": basis.value_counts().to_dict() if name != "level" else {"level": len(frame)},
        }
    scaled = {name: _z(frame[column].to_numpy(dtype=float)) for name, column in reward_cols.items()}
    order = {}
    for left in ("level", "v3"):
        for right in ("fixed",):
            if left == right:
                continue
            a, b = scaled[left], scaled[right]
            mask = np.isfinite(a) & np.isfinite(b)
            if mask.sum() >= 5 and np.std(a[mask]) > 0 and np.std(b[mask]) > 0:
                order[f"{left}-{right}"] = float(spearmanr(a[mask], b[mask]).statistic)
            else:
                order[f"{left}-{right}"] = None
    realised = {str(i): frame.loc[i, "next_fold_marginal"] for i in frame.index
                if pd.notna(frame.loc[i, "next_fold_marginal"])}
    agreement = {name: _agreement({str(i): scaled[name][i] for i in frame.index}, realised)
                 for name in reward_cols}
    if fit_window and len(frame):
        frame.to_csv(common.AUDITS / "reward_ablation" / f"fold{fold}_candidates.csv", index=False)
    return {"fold": fold, "fit_window": list(fit_window),
            "next_fold": next_fold if next_stage is not None else None,
            "admitted_candidates": int(len(frame)),
            "unique_formulas": int(frame["formula"].nunique()) if len(frame) else 0,
            "shape": shape, "reorder": order, "agreement": agreement,
            "raw_coverage_mean": float(frame["raw_coverage"].mean()) if len(frame) else None,
            "v3_valid_days_mean": float(frame["v3_valid_days"].mean()) if len(frame) else None,
            "fixed_valid_days_mean": float(frame["fixed_valid_days"].mean()) if len(frame) else None,
            "v3_blocks_mean": float(frame["v3_blocks"].mean()) if len(frame) else None,
            "fixed_blocks_mean": float(frame["fixed_blocks"].mean()) if len(frame) else None,
            "rows": rows}


def execute(run: Path = common.V3 / "residual_anchor", data: Path = common.DATA,
            out: Path = common.RUNS / "reward_ablation", *, label_in_mask: bool = False) -> dict:
    variant = json.loads((run / "variant.json").read_text())
    seeds = tuple(variant["seeds"])
    (common.AUDITS / "reward_ablation").mkdir(parents=True, exist_ok=True)
    folds = []
    for fold in range(4):
        record = run_fold(variant, data, run, fold, seeds, label_in_mask=label_in_mask)
        folds.append(record)
        print(f"fold{fold}: {record['admitted_candidates']} admitted, "
              f"v3 blocks {record['v3_blocks_mean']}, fixed blocks {record['fixed_blocks_mean']}",
              flush=True)
    pooled = {name: {} for name in ("level", "v3", "fixed")}
    for record in folds:
        for name, block in record["agreement"].items():
            if block["spearman"] is None:
                continue
            pooled[name].setdefault("spearman", []).append(
                {"fold": record["fold"], "value": block["spearman"], "n": block["n"]})
    summary = {"label_in_mask": label_in_mask, "per_fold": folds,
               "agreement_pooled": pooled,
               "reorder": {r["fold"]: r["reorder"] for r in folds},
               "shape": {r["fold"]: r["shape"] for r in folds}}
    common.dump(out / "summary.json", common.seal({"reward_ablation": summary}))
    return summary
