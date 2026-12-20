"""Replay the four frozen 2024 folds into full-cost daily ledgers and paired power.

What is reused, and what is recomputed
--------------------------------------
*Reused* — the member set, the formula, the direction and the weight of every
checkpoint, exactly as the fold's fit left them (``pool_00NNNN.json``). No
re-search, no refit, no re-selection: the fold that produced the pool is not
touched. *Recomputed* — only the account: the fold's own score window is
rebuilt as a ``Stage`` and the frozen ensemble is marked to market on it with the
delivered execution rules (next open, 3-day hold, 5 groups, 5 bp fee, 10 bp
slippage, real funding, placeholder quarantine, explicit final liquidation).

Each fold opens and liquidates its own account, so no return crosses a seam. The
fold's labels are also cut by the stage itself: a label whose exit falls outside
the score window is dropped, which is the "no cross-fold label" rule.

The paired statistics are computed on the *actual* daily differences of those
accounts, at the registered 5-day block, with 10- and 20-day blocks as
sensitivity, and the MDE is derived from the same block means.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, windows
from ..dfq_v2.acceptance import _accounts, _series_from_ledger
from ..market import validation_pearson
from . import common, power

STEPS = (1024, 4096)
ARMS = ("initial", "random", "dfq")
PRIMARY_STEP = 1024
SEGMENTS_KEY = "segments"


def _pool(run: Path, fold: int, strategy: str, seed: int, step: int) -> dict:
    path = run / "folds" / f"fold{fold}" / "search" / f"{strategy}_{seed}" / f"pool_{step:06d}.json"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text())


def _ensemble(run: Path, fold: int, strategy: str, step: int, seeds) -> tuple[list, dict]:
    pools = {}
    for seed in seeds:
        pools[seed] = _pool(run, fold, strategy, seed, step)["members"]
    return [pools[s] for s in seeds], {s: len(pools[s]) for s in seeds}


def _initial(run: Path, fold: int, seeds) -> tuple[list, dict]:
    """Step-0 pool. All seeds start from the same five formulas; assert they agree."""
    reference = _pool(run, fold, "dfq", seeds[0], 0)["members"]
    for seed in seeds[1:]:
        other = _pool(run, fold, "dfq", seed, 0)["members"]
        if [(m["formula"], m["weight"]) for m in other] != [(m["formula"], m["weight"]) for m in reference]:
            raise RuntimeError(f"fold {fold} seed {seed} step-0 pool differs from seed {seeds[0]}")
    return [reference], {"members": len(reference)}


def _completeness(reports: dict) -> dict:
    out = {}
    for book in ("long_short", "long_only"):
        out[book] = {}
        for scenario, payload in (reports.get(book) or {}).items():
            if not isinstance(payload, dict):
                continue
            execution = payload.get("execution") or {}
            out[book][scenario] = {
                "status": payload.get("status"),
                "halt_reason": execution.get("halt_reason"),
                "liquidation_reached": execution.get("liquidation_reached"),
                "last_successful_day": execution.get("last_successful_day"),
                "forced_exits": len(execution.get("unpriceable_forced_exits") or []),
            }
    return out


def _calendar_gaps(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    expected = pd.date_range(start, end, freq="D")
    present = set(index)
    missing = [d for d in expected if d not in present]
    return {"expected_days": len(expected), "ledger_days": len(index),
            "missing_days": len(missing),
            "missing_first": missing[0].date().isoformat() if missing else None,
            "missing_last": missing[-1].date().isoformat() if missing else None}


def run_fold(variant: dict, data: Path, run: Path, fold: int, out: Path, *, seeds) -> dict:
    fit, score = windows.fold_windows(variant)[fold]
    stage = windows.stage_for(variant, data, "score", score, cache=32)
    grammar = grammar2.make_grammar(variant)
    ledger_dir = out / "ledgers" / f"fold{fold}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    record = {"fold": fold, "fit": list(fit), "score": list(score),
              "score_dates": int(len(stage.sample)),
              "first_signal": stage.open.index[stage.sample][0].date().isoformat(),
              "last_signal": stage.open.index[stage.sample][-1].date().isoformat(),
              "columns": int(stage.open.shape[1]),
              "active_symbols": int(stage.eligible.any().sum()),
              "eligible_coin_days": int(stage.eligible.to_numpy().sum()),
              "label_coin_days": int(np.isfinite(stage.labels.iloc[stage.sample]).to_numpy().sum()),
              "arms": {}, "missing_products": []}

    daily = {}
    for arm in ARMS:
        for step in STEPS:
            name = f"{arm}{step}"
            try:
                if arm == "initial":
                    ensembles, sizes = _initial(run, fold, seeds)
                else:
                    ensembles, sizes = _ensemble(run, fold, arm, step, seeds)
            except FileNotFoundError as error:
                record["missing_products"].append({"arm": arm, "step": step, "error": str(error)})
                continue
            values = stage.values(ensembles, grammar)
            reports = _accounts(values, stage, ledger_dir, name)
            series = _series_from_ledger(
                ledger_dir / f"score_{name}_long_short_all_costs.csv")
            daily[name] = series
            ic = validation_pearson(values, stage)
            record["arms"][name] = {
                "step": step, "strategy": arm, "pool_sizes": sizes,
                "score_ic": ic,
                "coverage": {"share_days_ge5": float(np.isfinite(values.iloc[stage.sample]).sum(axis=1).ge(5).mean()),
                             "mean_finite_coins": float(np.isfinite(values.iloc[stage.sample]).sum(axis=1).mean())},
                "scenarios": {book: list((reports.get(book) or {}).keys())
                              for book in ("long_short", "long_only")},
                "completeness": _completeness(reports),
                "ledger": _calendar_gaps(series.index, stage.start, stage.maturity),
                "forced_exits_total": sum(
                    len((payload.get("execution") or {}).get("unpriceable_forced_exits") or [])
                    for book in ("long_short", "long_only")
                    for payload in (reports.get(book) or {}).values() if isinstance(payload, dict)),
            }
    if daily:
        frame = pd.DataFrame(daily)
        frame.index.name = "date"
        frame.to_csv(ledger_dir / "paired_daily.csv")
    record["segments"] = [list(score)]
    return record


def summarise(fold_records: list[dict], ledger_root: Path) -> dict:
    """Pooled out-of-fold paired stats for each arm pair at each step."""
    segments = [tuple(rec["score"]) for rec in fold_records]
    frames = []
    for rec in fold_records:
        path = ledger_root / f"fold{rec['fold']}" / "paired_daily.csv"
        if path.is_file():
            frames.append(pd.read_csv(path, parse_dates=["date"]).set_index("date"))
    if not frames:
        return {"error": "no fold ledgers"}
    pooled = pd.concat(frames).sort_index()
    out = {"segments": [list(s) for s in segments],
           "folds": len(frames), "days": int(len(pooled)),
           "arms": sorted(pooled.columns), "paired": {}, "oof_daily": {}}
    pooled.to_csv(ledger_root / "oof_paired_daily.csv")
    for step in STEPS:
        pairs = (("dfq", "initial"), ("dfq", "random"), ("random", "initial"))
        for left, right in pairs:
            lcol, rcol = f"{left}{step}", f"{right}{step}"
            if lcol not in pooled or rcol not in pooled:
                continue
            key = f"{left}{step}-{right}{step}"
            out["paired"][key] = {
                "primary_5d": power.paired(pooled[lcol], pooled[rcol], segments, block=5),
                "sensitivity": power.sensitivity(pooled[lcol], pooled[rcol], segments),
            }
            out["oof_daily"][key] = (pooled[lcol] - pooled[rcol]).dropna()
    return out


def per_fold(pooled: pd.DataFrame, segments: list[tuple]) -> dict:
    """The same paired means fold by fold, so a pooled number can be audited."""
    out = {}
    for left, right in (("dfq1024", "initial1024"), ("dfq1024", "random1024"),
                        ("dfq4096", "initial4096"), ("dfq4096", "random4096")):
        if left not in pooled or right not in pooled:
            continue
        rows = {}
        for index, (start, end) in enumerate(segments):
            mask = (pooled.index >= pd.Timestamp(start)) & (pooled.index <= pd.Timestamp(end))
            diff = (pooled.loc[mask, left] - pooled.loc[mask, right]).dropna()
            se = power.block_se([diff], [(start, end)], block=5)
            rows[f"fold{index}"] = {"days": int(len(diff)),
                                    "mean_bp": float(diff.mean()) * power.BP if len(diff) else None,
                                    "se_bp": se["se_bp"],
                                    "cumulative": float((1 + diff).prod() - 1) if len(diff) else None}
        out[f"{left}-{right}"] = rows
    return out


def resummarise(out: Path = common.RUNS / "fold_ledgers") -> dict:
    """Rebuild ``summary.json`` from the certified fold ledgers, no backtest rerun."""
    out = Path(out)
    folds = [json.loads((out / f"fold{index}.json").read_text()) for index in range(4)]
    summary = summarise(folds, out / "ledgers")
    frames = [pd.read_csv(out / "ledgers" / f"fold{r['fold']}" / "paired_daily.csv",
                          parse_dates=["date"]).set_index("date") for r in folds]
    pooled = pd.concat(frames).sort_index()
    summary["per_fold"] = per_fold(pooled, [tuple(r["score"]) for r in folds])
    summary["folds"] = [{k: r[k] for k in ("fold", "fit", "score", "score_dates", "active_symbols",
                                           "eligible_coin_days", "missing_products")}
                        for r in folds]
    summary["completeness"] = {f"fold{r['fold']}": {arm: rec["completeness"]
                                                    for arm, rec in r["arms"].items()} for r in folds}
    summary["account_days"] = {f"fold{r['fold']}": {arm: rec["ledger"] for arm, rec in r["arms"].items()}
                               for r in folds}
    summary["forced_exits"] = {f"fold{r['fold']}": {arm: rec["forced_exits_total"]
                                                    for arm, rec in r["arms"].items()} for r in folds}
    if "oof_daily" in summary:
        power_summary = {}
        for key, series in summary["oof_daily"].items():
            se = summary["paired"][key]["primary_5d"]["se_bp"]
            power_summary[key] = {"se_bp": se, **power.mde(se),
                                  "power_at_2bp_vs_zero": power.power_for(2.0, se, floor_bp=0.0),
                                  "power_at_5bp_vs_zero": power.power_for(5.0, se, floor_bp=0.0),
                                  "prove_floor_2bp_when_true_2bp": power.power_for(2.0, se, floor_bp=2.0),
                                  "prove_floor_2bp_when_true_5bp": power.power_for(5.0, se, floor_bp=2.0)}
        summary["mde"] = power_summary
        summary["oof_daily"] = {k: {"days": int(len(v)), "mean_bp": float(v.mean()) * power.BP,
                                    "sd_bp": float(v.std()) * power.BP}
                                for k, v in summary["oof_daily"].items()}
    common.dump(out / "summary.json", common.seal({"fold_ledgers": summary}))
    return summary


def execute(run: Path = common.V3 / "residual_anchor", data: Path = common.DATA,
            out: Path = common.RUNS / "fold_ledgers") -> dict:
    variant = json.loads((run / "variant.json").read_text())
    seeds = tuple(variant["seeds"])
    out.mkdir(parents=True, exist_ok=True)
    common.dump(out / "variant.json", variant)
    folds = []
    for fold in range(4):
        record = run_fold(variant, data, run, fold, out, seeds=seeds)
        common.dump(out / f"fold{fold}.json", record)
        folds.append(record)
        print(f"fold{fold}: {len(record['arms'])} arms, missing {len(record['missing_products'])}",
              flush=True)
    summary = summarise(folds, out / "ledgers")
    frames = [pd.read_csv(out / "ledgers" / f"fold{r['fold']}" / "paired_daily.csv",
                          parse_dates=["date"]).set_index("date") for r in folds]
    summary["per_fold"] = per_fold(pd.concat(frames).sort_index(), [tuple(r["score"]) for r in folds])
    summary["folds"] = [{k: r[k] for k in ("fold", "fit", "score", "score_dates", "active_symbols",
                                           "eligible_coin_days", "missing_products")}
                        for r in folds]
    summary["completeness"] = {f"fold{r['fold']}": {arm: rec["completeness"]
                                                    for arm, rec in r["arms"].items()} for r in folds}
    if "oof_daily" in summary:
        power_summary = {}
        for key, series in summary["oof_daily"].items():
            se = summary["paired"][key]["primary_5d"]["se_bp"]
            power_summary[key] = {"se_bp": se, **power.mde(se),
                                  "power_at_2bp_vs_zero": power.power_for(2.0, se, floor_bp=0.0),
                                  "power_at_5bp_vs_zero": power.power_for(5.0, se, floor_bp=0.0),
                                  "prove_floor_2bp_when_true_2bp": power.power_for(2.0, se, floor_bp=2.0),
                                  "prove_floor_2bp_when_true_5bp": power.power_for(5.0, se, floor_bp=2.0)}
        summary["mde"] = power_summary
        summary["oof_daily"] = {k: {"days": int(len(v)), "mean_bp": float(v.mean()) * power.BP,
                                    "sd_bp": float(v.std()) * power.BP}
                                for k, v in summary["oof_daily"].items()}
    common.dump(out / "summary.json", common.seal({"fold_ledgers": summary}))
    return summary
