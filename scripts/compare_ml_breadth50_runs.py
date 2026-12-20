"""Compare two breadth-50 runs: winners, predictions, targets, ledgers, metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def compare(reference: Path, candidate: Path) -> dict:
    rows = []

    def record(kind, key, left, right):
        if left is None or right is None:
            rows.append({"kind": kind, "key": key, "status": "missing"})
            return
        common = [column for column in left.columns
                  if column in right.columns and pd.api.types.is_numeric_dtype(left[column])]
        left_values = left[common].to_numpy(dtype="float64")
        right_values = right[common].to_numpy(dtype="float64")
        if left_values.shape != right_values.shape:
            rows.append({"kind": kind, "key": key, "status": "shape_mismatch",
                         "left_shape": list(left_values.shape),
                         "right_shape": list(right_values.shape)})
            return
        difference = float(np.nanmax(np.abs(left_values - right_values)))
        rows.append({"kind": kind, "key": key, "status": "compared",
                     "max_abs_diff": difference,
                     "left_shape": list(left_values.shape), "right_shape": list(right_values.shape)})

    # Quarter-level model decisions.
    decisions = pd.read_csv(reference / "quarter_decisions.csv")
    other = pd.read_csv(candidate / "quarter_decisions.csv")
    merged = decisions.merge(other, on="quarter", suffixes=("_ref", "_new"))
    winner_same = True
    for column in ("B_alpha", "C_alpha", "D_alpha"):
        if f"{column}_ref" in merged:
            winner_same &= bool(np.allclose(merged[f"{column}_ref"], merged[f"{column}_new"],
                                            equal_nan=True))

    # Per-quarter predictions.
    for directory in sorted((reference / "models").iterdir()):
        if not directory.is_dir():
            continue
        other_dir = candidate / "models" / directory.name
        for arm in ("B", "C", "D"):
            path = directory / f"{arm}_predictions.parquet"
            if not path.is_file():
                continue
            left = pd.read_parquet(path)
            right_path = other_dir / f"{arm}_predictions.parquet"
            right = pd.read_parquet(right_path) if right_path.is_file() else None
            if right is not None:
                left = left.sort_values(["date", "instrument"]).reset_index(drop=True)
                right = right.sort_values(["date", "instrument"]).reset_index(drop=True)
            record("prediction", f"{directory.name}/{arm}", left, right)

    # Targets and ledgers per arm.
    arms = sorted(path.name for path in (reference / "arms").iterdir() if path.is_dir())
    for arm in arms:
        for name, relative in (("targets", "targets.parquet"),
                               ("ledger", "all_costs/ledger.parquet")):
            left_path = reference / "arms" / arm / relative
            right_path = candidate / "arms" / arm / relative
            if not left_path.is_file() or not right_path.is_file():
                continue
            left = pd.read_parquet(left_path)
            right = pd.read_parquet(right_path)
            if name == "targets":
                left, right = left.align(right, join="outer")
            else:
                columns = [c for c in left.columns if c in right.columns]
                left, right = left[columns], right.reindex(left.index)[columns]
            record(name, arm, left, right)

    # Metric table.
    left_metrics = pd.read_csv(reference / "metrics.csv")
    right_metrics = pd.read_csv(candidate / "metrics.csv")
    numeric = [c for c in left_metrics.select_dtypes("number").columns if c in right_metrics]
    key = ["arm", "period"]
    merged = left_metrics[key + numeric].merge(right_metrics[key + numeric], on=key,
                                               suffixes=("_ref", "_new"))
    worst = {}
    for column in numeric:
        a, b = merged[f"{column}_ref"], merged[f"{column}_new"]
        worst[column] = float(np.nanmax(np.abs(a.to_numpy() - b.to_numpy())))

    frame = pd.DataFrame(rows)
    differences = frame.loc[frame.status.eq("compared"), "max_abs_diff"]
    return {
        "reference": str(reference), "candidate": str(candidate),
        "winners_identical": bool(winner_same),
        "quarters_reference": len(decisions), "quarters_candidate": len(other),
        "artefacts_compared": int(len(frame)),
        "artefacts_missing": int(frame.status.eq("missing").sum()),
        "max_abs_diff": float(differences.max()) if len(differences) else None,
        "metric_max_abs_diff": worst,
        "checks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    result = compare(args.reference.resolve(), args.candidate.resolve())
    result["tolerance"] = args.tolerance
    result["status"] = ("passed" if (result["winners_identical"]
                                     and result["artefacts_missing"] == 0
                                     and result["max_abs_diff"] is not None
                                     and result["max_abs_diff"] <= args.tolerance) else "failed")
    (args.candidate / "cross_run.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "winners_identical", "artefacts_compared",
                                             "artefacts_missing", "max_abs_diff")}, indent=2))
    print(json.dumps(result["metric_max_abs_diff"], indent=2))


if __name__ == "__main__":
    main()
