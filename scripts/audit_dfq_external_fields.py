"""P0 field audit for the ext_v3 external daily fields (no labels read).

Reads the eligible universe of the DFQ train and validation stages, measures
coverage / redundancy of the 23 external daily fields stored in the sealed
ext_v3 snapshot, and writes a machine-readable audit plus CSV.

Pre-registered admission rules (fixed before reading any returns):
    coverage_train >= 0.80  AND coverage_validation >= 0.80  (eligible cells)
    max |mean daily cross-sectional rank corr| vs the 31 existing features < 0.85
    internal redundancy: greedy drop when |corr| >= 0.90 with an already kept
    external field; keep the higher-coverage field, tie-break alphabetically.

Usage:
    ./.venv/bin/python scripts/audit_dfq_external_fields.py
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Reinforcement_Learning.grammar import FEATURE_SETS  # noqa: E402
from Reinforcement_Learning.market import Stage  # noqa: E402
from Reinforcement_Learning.mining.external_panels import (  # noqa: E402
    EXTERNAL_PANELS, EXTERNAL_SOURCE, DATA,
)
from Reinforcement_Learning.mining.snapshot_ext import read_feature_panels  # noqa: E402
from Reinforcement_Learning.runner import read_config  # noqa: E402

CONFIG = ROOT / "Reinforcement_Learning/configs/crypto_cpu_5x4096.json"
MIN_COVERAGE_TRAIN = 0.80
MIN_COVERAGE_VALIDATION = 0.80
MAX_CORR_EXISTING = 0.85
MAX_CORR_EXTERNAL = 0.90
MIN_PAIRS = 8


def _row_rank_corr(x: pd.DataFrame, y: pd.DataFrame, eligible: pd.DataFrame,
                   min_pairs: int = MIN_PAIRS) -> pd.Series:
    """Per-day Spearman correlation between two panels on common eligible cells."""
    xv = x.where(eligible).to_numpy(dtype="float64")
    yv = y.where(eligible).to_numpy(dtype="float64")
    common = np.isfinite(xv) & np.isfinite(yv)
    xv = np.where(common, xv, np.nan)
    yv = np.where(common, yv, np.nan)
    xr = pd.DataFrame(xv, index=x.index).rank(axis=1, method="average").to_numpy(dtype="float64")
    yr = pd.DataFrame(yv, index=y.index).rank(axis=1, method="average").to_numpy(dtype="float64")
    count = common.sum(axis=1).astype("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_x = np.nanmean(xr, axis=1, keepdims=True)
        mean_y = np.nanmean(yr, axis=1, keepdims=True)
        dx = xr - mean_x
        dy = yr - mean_y
        num = np.nansum(dx * dy, axis=1)
        vx = np.nansum(dx * dx, axis=1)
        vy = np.nansum(dy * dy, axis=1)
    valid = (count >= min_pairs) & (vx > 1e-12) & (vy > 1e-12) & np.isfinite(num)
    corr = np.full(len(xv), np.nan)
    corr[valid] = num[valid] / np.sqrt(vx[valid] * vy[valid])
    return pd.Series(corr, index=x.index)


def _summary(corr: pd.Series):
    values = corr.dropna()
    if values.empty:
        return {"mean": None, "median": None, "days": 0}
    return {"mean": float(values.mean()), "median": float(values.median()),
            "days": int(len(values))}


def _panel_coverage(panel: pd.DataFrame, eligible: pd.DataFrame, start, end) -> dict:
    window = (eligible.index >= pd.Timestamp(start)) & (eligible.index <= pd.Timestamp(end))
    mask = eligible.loc[window].fillna(False).astype(bool)
    values = panel.loc[mask.index].where(mask)
    eligible_cells = int(mask.to_numpy().sum())
    finite_cells = int(np.isfinite(values.to_numpy(dtype="float64")).sum())
    return {"eligible_cells": eligible_cells, "finite_cells": finite_cells,
            "coverage": (finite_cells / eligible_cells) if eligible_cells else 0.0}


def run_audit(snapshot: Path, out_json: Path, out_csv: Path) -> dict:
    config = read_config(CONFIG)
    train_dates = (pd.Timestamp(config["stages"]["train"][0]), pd.Timestamp(config["stages"]["train"][1]))
    val_dates = (pd.Timestamp(config["stages"]["validation"][0]), pd.Timestamp(config["stages"]["validation"][1]))
    stages = {}
    for name in ("train", "validation"):
        stages[name] = Stage(DATA, config, name, feature_set="ext_v2", ext_path=snapshot,
                             with_labels=False)
    existing_names = list(FEATURE_SETS["ext_v2"])
    external_panels = read_feature_panels(snapshot, EXTERNAL_PANELS)

    train = stages["train"]
    eligible_train = train.eligible
    grid_dates, grid_symbols = train.open.index, train.open.columns
    existing = {name: train.evaluator.features[name] for name in existing_names}
    fields = {}
    for name in EXTERNAL_PANELS:
        panel = external_panels[name].reindex(index=grid_dates, columns=grid_symbols)
        panel = panel.where(np.isfinite(panel.to_numpy(dtype="float64")))
        fields[name] = panel

    manifest = json.loads((Path(EXTERNAL_SOURCE) / "_manifest.json").read_text(encoding="utf-8"))
    families = {name: manifest.get("fields", {}).get(name, {}).get("family", "unknown")
                for name in EXTERNAL_PANELS}

    # source-level inf counts (before cleaning)
    inf_counts = {}
    for name in EXTERNAL_PANELS:
        raw = pd.read_parquet(Path(EXTERNAL_SOURCE) / f"{name}.parquet").to_numpy(dtype="float64")
        inf_counts[name] = int(np.isinf(raw).sum())

    rows = []
    external_corr = {name: {} for name in EXTERNAL_PANELS}
    for name in EXTERNAL_PANELS:
        panel = fields[name]
        cov_train = _panel_coverage(panel, eligible_train, *train_dates)
        val_stage = stages["validation"]
        val_panel = external_panels[name].reindex(index=val_stage.open.index, columns=val_stage.open.columns)
        val_panel = val_panel.where(np.isfinite(val_panel.to_numpy(dtype="float64")))
        cov_val = _panel_coverage(val_panel, val_stage.eligible, *val_dates)
        best = {"name": None, "mean": 0.0, "abs": 0.0, "days": 0}
        for other in existing_names:
            corr = _row_rank_corr(panel, existing[other], eligible_train)
            stats = _summary(corr)
            mean = stats["mean"] if stats["mean"] is not None else 0.0
            if abs(mean) > abs(best["mean"]):
                best = {"name": other, "mean": mean, "abs": abs(mean), "days": stats["days"]}
        rows.append({
            "field": name, "family": families[name],
            "coverage_train": cov_train["coverage"], "coverage_validation": cov_val["coverage"],
            "finite_cells_train": cov_train["finite_cells"],
            "eligible_cells_train": cov_train["eligible_cells"],
            "inf_cells_in_source": inf_counts[name],
            "max_abs_corr_existing": best["abs"], "most_correlated_existing": best["name"],
            "corr_existing_signed": best["mean"], "corr_days": best["days"],
        })
    for i, left in enumerate(EXTERNAL_PANELS):
        for right in EXTERNAL_PANELS[i + 1:]:
            stats = _summary(_row_rank_corr(fields[left], fields[right], eligible_train))
            mean = stats["mean"] if stats["mean"] is not None else 0.0
            external_corr[left][right] = mean
            external_corr[right][left] = mean

    # admission rules
    for row in rows:
        name = row["field"]
        peers = external_corr[name]
        best = {"name": None, "mean": 0.0}
        for other, mean in peers.items():
            if abs(mean) > abs(best["mean"]):
                best = {"name": other, "mean": mean}
        row["max_abs_corr_external"] = abs(best["mean"])
        row["most_correlated_external"] = best["name"]
    for row in rows:
        reasons = []
        if row["coverage_train"] < MIN_COVERAGE_TRAIN:
            reasons.append(f"coverage_train<{MIN_COVERAGE_TRAIN}")
        if row["coverage_validation"] < MIN_COVERAGE_VALIDATION:
            reasons.append(f"coverage_validation<{MIN_COVERAGE_VALIDATION}")
        if row["max_abs_corr_existing"] >= MAX_CORR_EXISTING:
            reasons.append(f"corr_existing>={MAX_CORR_EXISTING}({row['most_correlated_existing']})")
        row["reasons"] = reasons
        row["pass_base"] = not reasons

    # internal redundancy: keep higher-coverage field, tie-break alphabetically
    candidates = sorted([r for r in rows if r["pass_base"]],
                        key=lambda r: (-r["coverage_train"], r["field"]))
    kept, dropped = [], {}
    for row in candidates:
        conflict = None
        for other in kept:
            corr = external_corr[row["field"]].get(other["field"], 0.0)
            if abs(corr) >= MAX_CORR_EXTERNAL:
                conflict = (other["field"], corr)
                break
        if conflict is None:
            kept.append(row)
        else:
            dropped[row["field"]] = f"redundant_with={conflict[0]}({conflict[1]:.3f})"
    kept_names = [row["field"] for row in rows if row["field"] in {k["field"] for k in kept}]
    for row in rows:
        if row["pass_base"] and row["field"] in dropped:
            row["reasons"] = [dropped[row["field"]]]
        row["decision"] = "keep" if row["field"] in kept_names else "drop"

    report = {
        "generated_by": "scripts/audit_dfq_external_fields.py",
        "snapshot": str(Path(snapshot).relative_to(ROOT)),
        "labels_read": False,
        "periods": {"train": [d.date().isoformat() for d in train_dates],
                    "validation": [d.date().isoformat() for d in val_dates]},
        "rules": {
            "min_coverage_train": MIN_COVERAGE_TRAIN,
            "min_coverage_validation": MIN_COVERAGE_VALIDATION,
            "max_abs_corr_existing": MAX_CORR_EXISTING,
            "max_abs_corr_external": MAX_CORR_EXTERNAL,
            "corr_metric": "mean daily cross-sectional Spearman on eligible cells",
            "min_pairs_per_day": MIN_PAIRS,
        },
        "existing_features": existing_names,
        "fields": rows,
        "kept": kept_names,
        "dropped": [r["field"] for r in rows if r["decision"] == "drop"],
        "external_corr_matrix": external_corr,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path,
                        default=ROOT / "outputs/dfq_ext_v3_2026_12_20/market_snapshot_ext_v3.h5")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "outputs/dfq_ext_v3_2026_12_20/field_audit.json")
    parser.add_argument("--csv", type=Path,
                        default=ROOT / "outputs/dfq_ext_v3_2026_12_20/field_audit.csv")
    args = parser.parse_args(argv)
    report = run_audit(args.snapshot, args.out, args.csv)
    print(json.dumps({"kept": report["kept"], "dropped": report["dropped"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
