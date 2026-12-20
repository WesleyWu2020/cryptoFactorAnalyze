"""Replay a finished breadth-50 run from its saved models in a fresh process.

Rebuilds every quarter's predictions from ``models/<quarter>/<arm>/model.json``,
re-derives the baseline pool mapping and the cost ledgers, and compares each
against the artefacts the training run wrote.  Nothing is retrained.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    out = args.output.resolve()

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_ml_breadth50 import prepare_runtime, assert_active_runtime

    runtime = prepare_runtime(out)
    sys.path.insert(0, str(runtime))
    assert_active_runtime(runtime)

    from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
    from ML_factor_mining import comparison as paired
    from ML_factor_mining.breadth50_comparison import (
        HORIZON, arms_from_scores, extend_features, FixedFeatures,
    )
    from ML_factor_mining.breadth50_inputs import load_frozen_panel
    from ML_factor_mining.breadth50_pool import load_pool
    from ML_factor_mining.models import load_model

    manifest = pd.read_csv(out / "MANIFEST.csv")
    names = list(manifest.factor_id)
    values = {name: pd.read_parquet(out / "inputs" / "values" / f"{name}.parquet") for name in names}
    panel = load_frozen_panel()
    from dataclasses import replace
    h3 = replace(panel, profile=replace(panel.profile, rebalance_days=HORIZON))
    windows = quarterly_windows(SearchConfig(test_end="2026-10-02"), "expanding")

    fits, checks = {}, []
    for window in windows:
        fold = paired.execution_fold(window)
        directory = out / "models" / fold.quarter
        if not directory.is_dir():
            continue
        receipt = json.loads((directory / "audit.json").read_text())
        stop = fold.prediction_end
        frame, _ = extend_features(panel.slice(fold.retrain_at, stop), values, names)
        fit: dict[str, pd.Series] = {}
        for arm in ("B", "C", "D"):
            if not (directory / arm / "model.json").is_file():
                continue
            model = load_model(directory / arm)
            used = json.loads((directory / f"audit_{arm}.json").read_text())["used_columns"]
            factors = [c for c in used if not c.startswith("__missing__")]
            X = FixedFeatures(factors, arm).transform(frame)[0]
            prediction = pd.Series(model.predict(X), index=X.index, name="score")
            saved = pd.read_parquet(directory / f"{arm}_predictions.parquet")
            saved = saved.set_index(["date", "instrument"])["score"]
            left, right = prediction.align(saved, join="outer")
            drift = float(np.nanmax(np.abs(left.to_numpy() - right.to_numpy())))
            left_wide = left.unstack("instrument")
            right_wide = right.unstack("instrument").reindex(
                index=left_wide.index, columns=left_wide.columns)
            identical_rank = left_wide.rank(axis=1).equals(right_wide.rank(axis=1))
            checks.append({"check": "prediction", "quarter": fold.quarter, "arm": arm,
                           "rows": int(len(saved)), "max_abs_diff": drift,
                           "rank_identical": bool(identical_rank)})
            if drift > args.tolerance or not identical_rank:
                raise AssertionError(f"{fold.quarter}/{arm} prediction drift {drift}")
            fit[arm] = prediction
        fits[fold.quarter] = {"scores": fit}

    arms, score_matrices, _masked, _groups, _equal = arms_from_scores(
        panel, h3, ("B", "C"), fits, include_d=any("D" in result["scores"] for result in fits.values()))
    if any("D" in result["scores"] for result in fits.values()):
        arms, score_matrices, _masked, _groups, _equal = arms_from_scores(
            panel, h3, ("B", "C", "D"), fits, include_d=True)

    test = h3.slice("2024-12-31", "2026-10-02")
    for arm, target in arms.items():
        if arm == "baseline_ctrl":
            continue
        path = out / "arms" / arm / "targets.parquet"
        if not path.is_file():
            continue
        saved = pd.read_parquet(path).reindex_like(test.opens)
        fresh = target.reindex_like(test.opens)
        difference = float(np.nanmax(np.abs(saved.to_numpy() - fresh.to_numpy())))
        checks.append({"check": "targets", "arm": arm, "max_abs_diff": difference})
        if difference > args.tolerance:
            raise AssertionError(f"{arm} target drift {difference}")

        account = account_targets(test, fresh, signal_start="2024-12-31", signal_end="2026-09-30")
        saved_ledger = pd.read_parquet(out / "arms" / arm / "all_costs" / "ledger.parquet")
        replay_ledger = account["scenarios"]["all_costs"]["ledger"]
        columns = [c for c in ("return", "equity") if c in saved_ledger.columns]
        difference = float(np.nanmax(np.abs(
            saved_ledger[columns].to_numpy() - replay_ledger.reindex(saved_ledger.index)[columns].to_numpy())))
        checks.append({"check": "ledger", "arm": arm, "max_abs_diff": difference})
        if difference > args.tolerance:
            raise AssertionError(f"{arm} ledger drift {difference}")

    report = {"status": "passed", "tolerance": args.tolerance, "checks": checks,
              "quarters": sorted(fits)}
    (out / "replay.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    frame = pd.DataFrame(checks)
    print(frame.groupby("check").max_abs_diff.describe().to_string())
    print(f"REPLAY PASSED {out}")


if __name__ == "__main__":
    main()
