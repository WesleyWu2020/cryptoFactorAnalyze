"""Compare two mapping-remediation runs: targets, orders, ledgers, metrics.

Used for the independent clean-directory rerun required by the plan.  Writes
``cross_run.json`` into the candidate directory and exits non-zero on any
difference above the tolerance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TABLES = ("ledger", "orders", "positions", "valuation_prices", "funding")


def _numeric(frame: pd.DataFrame, columns) -> np.ndarray:
    usable = [name for name in columns
              if name in frame.columns and pd.api.types.is_numeric_dtype(frame[name])]
    return frame[usable].to_numpy(dtype="float64")


def compare(reference: Path, candidate: Path, tolerance: float = 1e-10) -> dict:
    rows = []

    def record(kind: str, key: str, left: np.ndarray, right: np.ndarray) -> None:
        if left.shape != right.shape:
            rows.append({"kind": kind, "key": key, "status": "shape_mismatch",
                         "left": list(left.shape), "right": list(right.shape)})
            return
        difference = float(np.nanmax(np.abs(left - right))) if left.size else 0.0
        rows.append({"kind": kind, "key": key, "status": "compared",
                     "max_abs_diff": difference})

    arms = sorted(path.name for path in (reference / "arms").iterdir() if path.is_dir())
    for arm in arms:
        left = pd.read_parquet(reference / "arms" / arm / "targets.parquet")
        right = pd.read_parquet(candidate / "arms" / arm / "targets.parquet")
        left, right = left.align(right, join="outer")
        record("targets", arm, _numeric(left, left.columns), _numeric(right, right.columns))
        for table in TABLES:
            a = pd.read_parquet(reference / "arms" / arm / "all_costs" / f"{table}.parquet")
            b = pd.read_parquet(candidate / "arms" / arm / "all_costs" / f"{table}.parquet")
            if table == "funding":
                if a.empty and b.empty:
                    rows.append({"kind": table, "key": arm, "status": "compared",
                                 "max_abs_diff": 0.0})
                    continue
                record(table, arm, _numeric(a, a.columns), _numeric(b, b.columns))
            else:
                b = b.reindex(a.index)
                record(table, arm, _numeric(a, a.columns), _numeric(b, a.columns))

    for name in ("metrics", "quarter_metrics", "q2_attribution", "q2_reconciliation",
                 "prediction_legs"):
        path = reference / f"{name}.csv"
        other = candidate / f"{name}.csv"
        if not path.is_file() or not other.is_file():
            rows.append({"kind": name, "key": "-", "status": "missing"})
            continue
        left = pd.read_csv(path)
        right = pd.read_csv(other)
        key = [column for column in ("arm", "period", "quarter", "side", "instrument")
               if column in left.columns and column in right.columns]
        if key:
            left = left.sort_values(key).reset_index(drop=True)
            right = right.sort_values(key).reset_index(drop=True)
        record(name, name, _numeric(left, left.columns), _numeric(right, right.columns))

    frame = pd.DataFrame(rows)
    compared = frame.loc[frame.status.eq("compared"), "max_abs_diff"]
    result = {
        "reference": str(reference), "candidate": str(candidate),
        "artefacts_compared": int(frame.status.eq("compared").sum()),
        "artefacts_missing": int(frame.status.eq("missing").sum()),
        "artefacts_mismatched": int(frame.status.eq("shape_mismatch").sum()),
        "max_abs_diff": float(compared.max()) if len(compared) else None,
        "tolerance": tolerance,
    }
    result["status"] = (
        "passed" if (result["artefacts_missing"] == 0 and result["artefacts_mismatched"] == 0
                     and result["max_abs_diff"] is not None
                     and result["max_abs_diff"] <= tolerance) else "failed")
    (candidate / "cross_run.json").write_text(
        json.dumps({**result, "checks": rows}, indent=2, default=str) + "\n", encoding="utf8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    result = compare(args.reference.resolve(), args.candidate.resolve(), args.tolerance)
    print(json.dumps({key: result[key] for key in ("status", "artefacts_compared",
                                                   "artefacts_missing", "max_abs_diff")},
                     indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
