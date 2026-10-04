"""Same-snapshot daily Spearman gate against every current factor script."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factor_common.loader import load_factor
from factor_common.value_engine import compute_factor
from outputs.gp_factor_audit_20260930.evaluate_shared import cached_provider

OUT = Path(__file__).resolve().parent
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-29")


def mean_daily_spearman(left: pd.DataFrame, right: pd.DataFrame) -> tuple[float, int]:
    dates = left.index.intersection(right.index)
    columns = left.columns.intersection(right.columns)
    a, b = left.loc[dates, columns], right.loc[dates, columns]
    common = a.notna() & b.notna()
    count = common.sum(axis=1)
    ar = a.where(common).rank(axis=1)
    br = b.where(common).rank(axis=1)
    ac = ar.sub(ar.mean(axis=1), axis=0)
    bc = br.sub(br.mean(axis=1), axis=0)
    denominator = np.sqrt(ac.pow(2).sum(axis=1) * bc.pow(2).sum(axis=1))
    daily = ((ac * bc).sum(axis=1) / denominator).where(count >= 10).dropna()
    return float(daily.mean()) if len(daily) else np.nan, int(len(daily))


def main():
    source_dir = ROOT / "factor_analyse" / "factor_mining"
    paths = sorted(p for p in source_dir.glob("*.py")
                   if p.stem not in {"util_factor", "operator_utils", "SuperAlpha_GP_ThreeLeg_Factor"})
    paths += sorted((source_dir / "GP_Factor").glob("*.py"))
    new = pd.read_parquet(
        ROOT / "reports" / "superalpha_three_leg_20260930" / "factor_results"
        / "superalpha_gp_threeleg_factor.parquet"
    ).pivot(index="date", columns="instrument", values="factor")
    provider, _ = cached_provider(quality_end=END)
    rows = []
    for path in paths:
        row = {"factor": path.stem, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        try:
            spec = load_factor(path)
            matrix, diag = compute_factor(spec, provider, start=START, end=END)
            rho, days = mean_daily_spearman(new, matrix)
            row.update({"status": "complete", "mean_daily_spearman": rho,
                        "overlap_days": days, "eligible_count": diag["eligible_count"],
                        "valid_count": diag["valid_count"]})
        except Exception as exc:
            row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        rows.append(row)
        print(path.stem, row["status"], row.get("mean_daily_spearman"), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "current_library_snapshot_corr.csv", index=False)
    result = pd.DataFrame(rows)
    good = result[result.status == "complete"]
    print("complete",len(good),"of",len(result),"max_abs",good.mean_daily_spearman.abs().max(), flush=True)
    top = good.reindex(good.mean_daily_spearman.abs().sort_values(ascending=False).index).head(10)
    print(top.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
