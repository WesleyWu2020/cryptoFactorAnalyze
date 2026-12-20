"""Four-fold full-cost ledgers, three reconciliations, and paired power.

The reconciliations change exactly one link at a time:

``orig``    v4 exactly: equal-weight five-formula base, original NaN -> 0 blend
``wfix``    only the base is unified to the fold's fitted ``initial_pool.json``
``afix``    also the conditional-outside blend is repaired (zero contribution,
            base preserved)
``afixq``   ``afix`` with placeholder-affected / duplicate / off-grid coin-days
            demoted to ``missing`` (quality sensitivity, not the registered one)

Every arm is marked to market by the same ``factor_common`` account used by v4:
PIT Top50, next open, 3-day hold, 5 groups, 5 bp fee, 10 bp slippage, real
funding, one account per fold with explicit final liquidation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, windows
from ..dfq_v2.acceptance import _accounts, _series_from_ledger
from ..dfq_v4 import power
from ..market import INITIAL_FORMULAS
from . import common, data5m, signal

ARMS = ("base", "orig", "wfix", "afix", "afixq")
COMPARISONS = {"orig": "orig-base", "wfix": "wfix-base", "afix": "afix-base",
               "afixq": "afixq-base"}
SCENARIOS = ("gross", "trading_net", "all_costs")


def _read(ledger_dir: Path, name: str, book: str = "long_short",
          scenario: str = "all_costs") -> pd.Series:
    return _series_from_ledger(ledger_dir / f"score_{name}_{book}_{scenario}.csv")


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
                "forced_exits": len(execution.get("unpriceable_forced_exits") or []),
            }
    return out


def _initial_equal_weight(grammar) -> list[dict]:
    return [{"name": key, "formula": formula, "ast": grammar.parse_formula(formula).record(),
             "rpn": grammar.parse_formula(formula).rpn(), "weight": 1.0}
            for key, formula in INITIAL_FORMULAS.items()]


def _fold_masks(panel: pd.DataFrame, eligible: pd.DataFrame, *, quality: bool):
    quality_frame = data5m.quality_by_day(panel) if quality else None
    masks, candidate = signal.classify(panel, eligible, quality=quality_frame)
    return masks, candidate


def _mask_counts(masks: signal.Masks, sample: np.ndarray) -> dict:
    def total(arr):
        return int(arr[sample].sum())

    return {"eligible": total(masks.eligible), "available": total(masks.available),
            "triggered": total(masks.triggered), "non_trigger": total(masks.non_trigger),
            "missing": total(masks.missing), "out_of_pool": int(masks.out_of_pool.sum())}


def _daily_diagnostics(masks: signal.Masks, eligible: pd.DataFrame, sample: np.ndarray) -> pd.DataFrame:
    dates = eligible.index[sample]
    rows = {
        "date": dates,
        "eligible": masks.eligible[sample].sum(axis=1),
        "available": masks.available[sample].sum(axis=1),
        "triggered": masks.triggered[sample].sum(axis=1),
        "non_trigger": masks.non_trigger[sample].sum(axis=1),
        "missing": masks.missing[sample].sum(axis=1),
    }
    return pd.DataFrame(rows)


def run_fold(variant: dict, panel: pd.DataFrame, fold: int, out: Path) -> dict:
    fit, score = windows.fold_windows(variant)[fold]
    stage = windows.stage_for(variant, common.DATA, "score", score, cache=32)
    grammar = grammar2.make_grammar(variant)
    eligible = stage.eligible
    ledger_dir = out / "ledgers" / f"fold{fold}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    members = json.loads((common.V3 / "residual_anchor" / "folds" / f"fold{fold}" /
                          "search" / "initial_pool.json").read_text())["members"]
    base_fit = stage.values([members], grammar)
    base_eq = stage.values([_initial_equal_weight(grammar)], grammar)

    masks_used, candidate_used = _fold_masks(panel, eligible, quality=False)
    masks_quality, candidate_quality = _fold_masks(panel, eligible, quality=True)

    arms = {
        "base": base_fit,
        "orig": signal.original_overlay(base_eq, candidate_used, eligible),
        "wfix": signal.original_overlay(base_fit, candidate_used, eligible),
        "afix": signal.blend(base_fit, candidate_used, masks_used, eligible),
        "afixq": signal.blend(base_fit, candidate_quality, masks_quality, eligible),
    }

    series = {}
    completeness = {}
    for name, values in arms.items():
        reports = _accounts(values, stage, ledger_dir, name)
        completeness[name] = _completeness(reports)
        series[name] = {scenario: _read(ledger_dir, name, scenario=scenario)
                        for scenario in SCENARIOS}

    base = series["base"]["all_costs"]
    paired = {}
    for arm, key in COMPARISONS.items():
        diff = (series[arm]["all_costs"] - base).dropna()
        paired[key] = diff
        diff.rename("diff").to_frame().assign(date=diff.index).to_csv(
            ledger_dir / f"paired_{key}_all_costs.csv", index=False)

    record = {
        "fold": fold, "fit": list(fit), "score": list(score),
        "score_dates": int(len(stage.sample)),
        "columns": int(stage.open.shape[1]),
        "eligible_coin_days": int(masks_used.eligible[stage.sample].sum()),
        "mask_counts_used": _mask_counts(masks_used, stage.sample),
        "mask_counts_quality": _mask_counts(masks_quality, stage.sample),
        "account_complete": {name: all(v.get("status") == "complete"
                                       for v in completeness[name]["long_short"].values())
                             for name in ARMS},
        "completeness": completeness,
        "paired": {},
    }
    for key, diff in paired.items():
        se = power.block_se([diff], [tuple(score)], block=5)["se_bp"]
        record["paired"][key] = {"days": int(len(diff)),
                                 "mean_bp": float(diff.mean()) * power.BP,
                                 "se_bp": se}
    diagnostics = _daily_diagnostics(masks_used, eligible, stage.sample)
    diagnostics.to_csv(ledger_dir / "daily_mask_counts.csv", index=False)
    return record


def _pooled(fold_records: list[dict], ledger_root: Path, scenario: str = "all_costs") -> dict:
    segments = [tuple(rec["score"]) for rec in fold_records]
    frames = {}
    for arm in ARMS:
        parts = [_read(ledger_root / f"fold{rec['fold']}", arm, scenario=scenario)
                 for rec in fold_records]
        frames[arm] = pd.concat(parts).sort_index()
    base = frames["base"]
    out = {"scenario": scenario, "segments": [list(s) for s in segments],
           "folds": len(fold_records), "paired": {}, "oof_daily": {}}
    daily = {}
    for arm, key in COMPARISONS.items():
        left = frames[arm]
        both = left.notna() & base.notna()
        diff = (left[both] - base[both]).sort_index()
        daily[key] = diff
        out["oof_daily"][key] = {"days": int(len(diff)),
                                 "mean_bp": float(diff.mean()) * power.BP if len(diff) else None,
                                 "sd_bp": float(diff.std()) * power.BP if len(diff) > 1 else None}
        out["paired"][key] = {
            "primary_5d": power.paired(left, base, segments, block=5),
            "sensitivity": power.sensitivity(left, base, segments),
            "per_fold": _per_fold(left, base, segments),
        }
        se = out["paired"][key]["primary_5d"]["se_bp"]
        out["paired"][key]["mde"] = power.mde(se) if se else {"mde_bp": None}
        out["paired"][key]["power"] = {
            "detect_2bp_vs_zero": power.power_for(2.0, se, floor_bp=0.0) if se else None,
            "prove_at_least_2bp_true_2bp": power.power_for(2.0, se, floor_bp=2.0) if se else None,
            "prove_at_least_2bp_true_5bp": power.power_for(5.0, se, floor_bp=2.0) if se else None,
        }
    frame = pd.DataFrame(daily)
    frame.index.name = "date"
    frame.to_csv(ledger_root / f"oof_paired_{scenario}.csv")
    return out


def _per_fold(left: pd.Series, right: pd.Series, segments: list[tuple]) -> dict:
    rows = {}
    for index, (start, end) in enumerate(segments):
        mask = (left.index >= pd.Timestamp(start)) & (left.index <= pd.Timestamp(end))
        diff = (left.loc[mask] - right.loc[mask]).dropna()
        se = power.block_se([diff], [(start, end)], block=5)["se_bp"]
        rows[f"fold{index}"] = {"days": int(len(diff)),
                                "mean_bp": float(diff.mean()) * power.BP if len(diff) else None,
                                "se_bp": se}
    return rows


def execute(panel_path: Path | None = None, out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.RUNS / "fold_ledgers"
    out.mkdir(parents=True, exist_ok=True)
    variant = json.loads((common.V3 / "residual_anchor" / "variant.json").read_text())
    common.dump(out / "variant.json", variant)
    if panel_path is None:
        panel = data5m.build_panel()
        panel.to_parquet(out / "panel_2024.parquet")
    else:
        panel = pd.read_parquet(panel_path)
    records = []
    for fold in range(4):
        record = run_fold(variant, panel, fold, out)
        common.dump(out / f"fold{fold}.json", record)
        records.append(record)
        print(f"fold{fold}: afix {record['paired']['afix-base']['mean_bp']:+.4f} bp/day "
              f"(base days {record['paired']['afix-base']['days']})", flush=True)

    summary = {"folds": records, "panel": str(panel_path) if panel_path else "rebuilt",
               "scenarios": {}}
    for scenario in SCENARIOS:
        summary["scenarios"][scenario] = _pooled(records, out / "ledgers", scenario)
    summary["registered"] = {"weight": common.WEIGHT, "tercile": common.TERCILE,
                             "bar_2024": common.BAR_2024, "window": list(common.WINDOW_2024)}
    common.dump(out / "summary.json", common.seal({"recheck5m": summary}))
    return summary
