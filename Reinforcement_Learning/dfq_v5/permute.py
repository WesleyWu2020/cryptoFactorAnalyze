"""Permutation drift of the baseline: how far the five anchors' ledger moves on noise.

The v4 negative control found that the *search* layer barely responds to permuted
labels while the *baseline* layer moves by +1.6 to +22.8 bp/day. That is the same
quantity this round is trying to repair, measured on the estimator rather than on
the arm. The design here is deliberately minimal:

1. fit the five anchors on the fold's real fit-window labels (must reproduce the
   archived step-0 pool, which is checked);
2. fit them again on 5-day block permutations of those same labels;
3. score **every** fit on the real, time-ordered score window and record each
   estimator's baseline ledger.

Only step 2 touches labels, and only the fit window's. The score window is never
permuted here because the baseline never reads it — the drift is a property of the
weight fit, and keeping the evaluation window real makes the number comparable to
the block-0 tables.

Three repeats per fold is a stability diagnostic. It is not a false-positive rate:
that would need the registered repeat count at a real token budget.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, windows
from ..market import validation_pearson
from ..dfq_v4 import power
from . import baseline, common, replay

BLOCK_DAYS = 5
REPEATS = 3
SEEDS = (20261210, 20261211, 20261212)


def _cell(stage, grammar, ensembles, ledger_dir: Path, tag: str) -> dict:
    """``ensembles`` is a list of member lists — one per seed for an arm, one for a leg."""
    return replay._cell(stage.values(ensembles, grammar), stage, ledger_dir, tag)


def run_fold(variant: dict, data: Path, run: Path, fold: int, out: Path, *,
             seeds, estimators=baseline.ESTIMATORS, perturb_arms=("dfq",),
             perturb_steps=(1024,), force: bool = False) -> dict:
    path = out / f"fold{fold}.json"
    if path.is_file() and not force:
        return common.load(path)

    fit, score = windows.fold_windows(variant)[fold]
    fit_stage = windows.stage_for(variant, data, "fit", fit, cache=16)
    score_stage = windows.stage_for(variant, data, "score", score, cache=32)
    grammar = grammar2.make_grammar(variant)
    ledger_dir = out / "ledgers" / f"fold{fold}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    archived = replay.step0(run, fold, seeds)
    real = baseline.fit_anchors(fit_stage, variant, label_source="real")
    check = baseline.compare(real.weights, baseline.anchor_weights(archived))
    if check["max_abs_diff"] > 1e-12:
        raise RuntimeError(f"fold {fold}: real-label anchor refit does not reproduce the "
                           f"archived step-0 pool ({check})")

    fits = {"real": real}
    for seed in SEEDS[:REPEATS]:
        fits[f"perm{seed}"] = baseline.permuted_fit(fit_stage, variant, seed=seed)

    record = {"fold": fold, "fit": list(fit), "score": list(score),
              "reproduction": check, "block_days": BLOCK_DAYS,
              "fits": {name: fit.as_dict()["weights"] for name, fit in fits.items()},
              "permutation_meta": {name: fit.meta for name, fit in fits.items() if fit.meta},
              "cells": {}, "drift": {}}
    daily = {}
    for estimator in estimators:
        mode, lam = replay._parse(estimator)
        reference = baseline.anchor_weights(archived)
        for name, fit in fits.items():
            leg = baseline.estimate(list(fit.members), mode=mode, lam=lam, reference=reference)
            tag = f"{name}_{estimator}"
            cell = _cell(score_stage, grammar, [leg], ledger_dir, tag)
            daily[tag] = cell["series"]
            record["cells"][tag] = {k: v for k, v in cell.items() if k != "series"}
            record["cells"][tag]["anchor_weights"] = baseline.anchor_weights(leg)
        base = daily[f"real_{estimator}"]
        for name in fits:
            if name == "real":
                continue
            other = daily[f"{name}_{estimator}"]
            diff = (other - base).dropna()
            record["drift"][f"{name}_{estimator}"] = {
                "days": int(len(diff)),
                "mean_bp": float(diff.mean()) * power.BP if len(diff) else None,
                "sd_bp": float(diff.std()) * power.BP if len(diff) > 1 else None,
                "weight_diff": baseline.compare(fits[name].weights, real.weights)}
    frame = pd.DataFrame(daily)
    frame.index.name = "date"
    frame.to_csv(ledger_dir / "daily.csv")
    record["increment"] = _perturb_increment(run, fold, seeds, fits, score_stage, grammar,
                                             ledger_dir, arms=perturb_arms, steps=perturb_steps)
    common.dump(path, record)
    return record


def _perturb_increment(run: Path, fold: int, seeds, fits: dict, stage, grammar, ledger_dir: Path,
                       *, arms=("dfq",), steps=(1024,)) -> dict:
    """Both legs under every anchor draw — the gate-v2 statistic's raw material.

    ``baseline.estimate(mode="frozen", reference=draw.weights)`` is exactly "keep the
    frozen member list, but take the anchors from this draw", which is what a
    redrawn fit would hand to the account. Applying it to **both** legs is the point:
    the arm and its baseline then share one weight draw, so what remains is the part
    of the redraw that reaches the reported difference.
    """
    initial = replay.step0(run, fold, seeds)
    out = {}
    for arm in arms:
        for step in steps:
            key = f"{arm}{step}"
            out[key] = {}
            for name, fit in fits.items():
                legs = {"base": [baseline.estimate(initial, mode="frozen", reference=fit.weights)]}
                legs["arm"] = [baseline.estimate(replay.load_pool(run, fold, arm, seed, step),
                                                 mode="frozen", reference=fit.weights)
                               for seed in seeds]
                cells = {side: _cell(stage, grammar, members, ledger_dir, f"p_{name}_{key}_{side}")
                         for side, members in legs.items()}
                diff = (cells["arm"]["series"] - cells["base"]["series"]).dropna()
                out[key][name] = {
                    "arm_bp": float(cells["arm"]["series"].mean()) * power.BP,
                    "base_bp": float(cells["base"]["series"].mean()) * power.BP,
                    "delta_bp": float(diff.mean()) * power.BP if len(diff) else None,
                    "days": int(len(diff))}
    return out


def summarise(records: list[dict], *, estimators=baseline.ESTIMATORS) -> dict:
    out = {"repeats": REPEATS, "seeds": list(SEEDS[:REPEATS]), "block_days": BLOCK_DAYS,
           "estimators": {}, "reproduction": {f"fold{r['fold']}": r["reproduction"] for r in records}}
    for estimator in estimators:
        rows = []
        for rec in records:
            for key, value in rec["drift"].items():
                if key.endswith(estimator):
                    rows.append({"fold": rec["fold"], "draw": key, **value})
        values = np.array([r["mean_bp"] for r in rows if r["mean_bp"] is not None], dtype=float)
        weight_moves = [r["weight_diff"]["max_abs_diff"] for r in rows]
        out["estimators"][estimator] = {
            "draws": len(values),
            "mean_bp": float(values.mean()) if len(values) else None,
            "sd_bp": float(values.std(ddof=1)) if len(values) > 1 else None,
            "min_bp": float(values.min()) if len(values) else None,
            "max_bp": float(values.max()) if len(values) else None,
            "abs_max_bp": float(np.abs(values).max()) if len(values) else None,
            "weight_max_abs_diff_max": float(max(weight_moves)) if weight_moves else None,
            "rows": rows}
    return out
