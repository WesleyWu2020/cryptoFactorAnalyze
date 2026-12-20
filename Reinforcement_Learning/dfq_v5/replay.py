"""Replay the four frozen 2024 folds under several baseline-weight estimators.

Nothing is searched, refit or selected. For each fold the frozen pools
(``pool_00NNNN.json``) are read as they are, only the five anchors' weights are
rewritten by :mod:`baseline`, and the fold's own score window is marked to market
under the delivered execution rules. Read twice, the same fold gives:

* the **baseline leg** — the five declared formulas alone, re-weighted by the same
  estimator as the arm it is compared with;
* the **arm leg** — the arm's own members, anchors re-weighted, mined formulas
  untouched.

Holding the weight rule fixed on both legs is the measurement repair. The
delivered estimator reproduces v4's ``dfq1024 - initial1024`` number exactly, which
is the check that this module replays rather than re-derives.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, windows
from ..dfq_v2.acceptance import _accounts, _series_from_ledger
from ..market import validation_pearson
from ..dfq_v4 import power
from . import baseline, common

STEPS = (1024, 2048, 3072, 4096)
ARMS = ("dfq", "random")
SEGMENTS_NOTE = "one segment per fold; blocks never bridge a seam"


def _pool_path(run: Path, fold: int, strategy: str, seed: int, step: int) -> Path:
    return run / "folds" / f"fold{fold}" / "search" / f"{strategy}_{seed}" / f"pool_{step:06d}.json"


def load_pool(run: Path, fold: int, strategy: str, seed: int, step: int) -> list[dict]:
    path = _pool_path(run, fold, strategy, seed, step)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text())["members"]


def step0(run: Path, fold: int, seeds) -> list[dict]:
    """The fold's step-0 pool. All seeds agree; the disagreement is a hard error."""
    reference = load_pool(run, fold, "dfq", seeds[0], 0)
    key = [(m["formula"], round(float(m["weight"]), 12)) for m in reference]
    for seed in seeds[1:]:
        other = load_pool(run, fold, "dfq", seed, 0)
        if [(m["formula"], round(float(m["weight"]), 12)) for m in other] != key:
            raise RuntimeError(f"fold {fold} seed {seed}: step-0 pool differs from seed {seeds[0]}")
    return reference


def frozen_reference(run: Path, fold: int, seeds) -> dict:
    return baseline.anchor_weights(step0(run, fold, seeds))


def ensemble(run: Path, fold: int, strategy: str, step: int, seeds, *,
             estimator: str, reference: dict | None) -> list[list[dict]]:
    """One member list per seed, anchors re-weighted by ``estimator``."""
    mode, lam = _parse(estimator)
    out = []
    for seed in seeds:
        members = step0(run, fold, seeds) if step == 0 else load_pool(run, fold, strategy, seed, step)
        out.append(baseline.estimate(members, mode=mode, lam=lam, reference=reference))
    return out


def _parse(name: str) -> tuple[str, float]:
    if name in ("delivered", "equal", "frozen"):
        return name, 0.0
    if name.startswith("shrink"):
        return "shrink", float(name[len("shrink"):])
    raise ValueError(f"unknown estimator {name!r}")


def baseline_leg(reference_members: list[dict], *, estimator: str,
                 reference: dict | None) -> list[dict]:
    """The five anchors alone under the same estimator — the arm's only control."""
    mode, lam = _parse(estimator)
    return baseline.estimate(reference_members, mode=mode, lam=lam, reference=reference)


def _cell(values, stage, ledger_dir: Path, tag: str) -> dict:
    reports = _accounts(values, stage, ledger_dir, tag)
    series = _series_from_ledger(ledger_dir / f"score_{tag}_long_short_all_costs.csv")
    execution = ((reports.get("long_short") or {}).get("all_costs") or {}).get("execution") or {}
    return {"series": series,
            "ic": validation_pearson(values, stage),
            "coverage": float(np.isfinite(values.iloc[stage.sample]).sum(axis=1).ge(5).mean()),
            "status": ((reports.get("long_short") or {}).get("all_costs") or {}).get("status"),
            "liquidation_reached": execution.get("liquidation_reached"),
            "forced_exits": len(execution.get("unpriceable_forced_exits") or [])}


def run_fold(variant: dict, data: Path, run: Path, fold: int, out: Path, *, seeds,
             estimators=baseline.ESTIMATORS, steps=STEPS, force: bool = False) -> dict:
    path = out / f"fold{fold}.json"
    if path.is_file() and not force:
        return common.load(path)

    fit, score = windows.fold_windows(variant)[fold]
    stage = windows.stage_for(variant, data, "score", score, cache=32)
    grammar = grammar2.make_grammar(variant)
    ledger_dir = out / "ledgers" / f"fold{fold}"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    reference = frozen_reference(run, fold, seeds)
    initial = step0(run, fold, seeds)

    record = {"fold": fold, "fit": list(fit), "score": list(score), "steps": list(steps),
              "anchors": list(baseline.ANCHORS), "frozen_anchor_weights": reference,
              "delivered_anchor_weights": baseline.anchor_weights(initial),
              "estimators": {}, "cells": {}}
    daily = {}
    for estimator in estimators:
        base = _cell(stage.values([baseline_leg(initial, estimator=estimator, reference=reference)],
                                  grammar), stage, ledger_dir, f"base_{estimator}")
        record["estimators"][estimator] = {
            "baseline": {k: v for k, v in base.items() if k != "series"},
            "anchor_weights": baseline.anchor_weights(
                baseline_leg(initial, estimator=estimator, reference=reference)),
            "arms": {}}
        daily[f"base_{estimator}"] = base["series"]
        for arm in ARMS:
            for step in steps:
                name = f"{arm}{step}"
                members_by_seed = ensemble(run, fold, arm, step, seeds,
                                           estimator=estimator, reference=reference)
                cell = _cell(stage.values(members_by_seed, grammar), stage, ledger_dir,
                             f"{name}_{estimator}")
                tag = f"{name}_{estimator}"
                daily[tag] = cell["series"]
                record["cells"][tag] = {k: v for k, v in cell.items() if k != "series"}
                record["cells"][tag]["pool_sizes"] = [len(m) for m in members_by_seed]
        print(f"fold{fold} {estimator}: baseline IC={base['ic']:.6f} "
              f"{len(ARMS) * len(steps)} arms", flush=True)

    frame = pd.DataFrame(daily)
    frame.index.name = "date"
    frame.to_csv(ledger_dir / "daily.csv")
    record["segments"] = [list(score)]
    record["ledger_days"] = int(len(frame))
    common.dump(path, record)
    return record


def summarise(records: list[dict], out: Path, *, estimators=baseline.ESTIMATORS) -> dict:
    """Pooled paired increment for every (arm, step, estimator), plus per-fold rows."""
    segments = [tuple(rec["score"]) for rec in records]
    frames = [pd.read_csv(out / "ledgers" / f"fold{rec['fold']}" / "daily.csv",
                          parse_dates=["date"]).set_index("date") for rec in records]
    pooled = pd.concat(frames).sort_index()
    pooled.to_csv(out / "oof_daily.csv")
    result = {"segments": [list(s) for s in segments], "days": int(len(pooled)),
              "estimators": list(estimators), "comparisons": {}, "per_fold": {}}
    for estimator in estimators:
        base = f"base_{estimator}"
        if base not in pooled:
            continue
        for arm in ARMS:
            for key in sorted(c for c in pooled.columns if c.startswith(f"{arm}") and c.endswith(estimator)):
                step = int(key[len(arm):].split("_")[0])
                entry = power.paired(pooled[key], pooled[base], segments, block=5)
                result["comparisons"][f"{key}-baseline"] = {
                    "arm": arm, "step": step, "estimator": estimator, "primary_5d": entry,
                    "sensitivity": power.sensitivity(pooled[key], pooled[base], segments)}
                rows = {}
                for index, (start, end) in enumerate(segments):
                    mask = (pooled.index >= pd.Timestamp(start)) & (pooled.index <= pd.Timestamp(end))
                    diff = (pooled.loc[mask, key] - pooled.loc[mask, base]).dropna()
                    rows[f"fold{index}"] = {"days": int(len(diff)),
                                            "mean_bp": float(diff.mean()) * power.BP if len(diff) else None}
                result["per_fold"][f"{key}-baseline"] = rows
    return result


def execute(variant: dict, data: Path, run: Path, out: Path, *, seeds,
            estimators=baseline.ESTIMATORS, steps=STEPS, force: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    common.dump(out / "variant.json", variant)
    records = [run_fold(variant, data, run, fold, out, seeds=seeds, estimators=estimators,
                        steps=steps, force=force) for fold in range(4)]
    summary = summarise(records, out, estimators=estimators)
    common.dump(out / "summary.json", common.seal({"block0": summary}))
    return summary
