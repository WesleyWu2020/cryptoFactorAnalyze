"""PIT daily rank correlations; no return labels and no unchecked flat caches."""
import numpy as np
import pandas as pd


def correlation_diagnostics(candidate, baselines, eligible, *, start, end,
                            min_assets=5, min_dates=60, min_date_coverage=.6):
    if min_assets < 3 or min_dates < 2 or not 0 < min_date_coverage <= 1:
        raise ValueError("invalid correlation support")
    dates = pd.date_range(start, end, freq="D")
    if dates.empty:
        raise ValueError("empty correlation calendar")
    mask = eligible.reindex(index=dates).fillna(False).astype(bool)
    a = candidate.reindex(index=dates, columns=mask.columns).where(mask)
    comparisons = {}
    for name, baseline in sorted(baselines.items()):
        b = baseline.reindex(index=dates, columns=mask.columns).where(mask)
        finite = np.isfinite(a) & np.isfinite(b)
        counts = finite.sum(axis=1)
        rho = a.where(finite).corrwith(b.where(finite), axis=1, method="spearman")
        rho = rho.where(counts >= min_assets)
        valid = rho.notna()
        enough = int(valid.sum()) >= min_dates and float(valid.mean()) >= min_date_coverage
        comparisons[name] = {
            "status": "complete" if enough else "UNAVAILABLE",
            "n_dates": int(valid.sum()), "date_coverage": float(valid.mean()),
            "min_common_assets": int(counts[valid].min()) if valid.any() else None,
            "mean_rho": float(rho.mean()) if valid.any() else None,
            "mean_abs_rho": float(rho.abs().mean()) if valid.any() else None,
            "abs_rho_p95": float(rho.abs().quantile(.95)) if valid.any() else None,
            "rolling_60d_abs_mean_p95": (
                float(rho.rolling(60, min_periods=30).mean().abs().quantile(.95))
                if rho.rolling(60, min_periods=30).count().ge(30).any() else None),
        }
    complete = bool(comparisons) and all(v["status"] == "complete" for v in comparisons.values())
    return {"status": "complete" if complete else "UNAVAILABLE",
            "max_abs_mean_rho": max(abs(v["mean_rho"]) for v in comparisons.values()) if complete else None,
            "comparisons": comparisons, "start": str(pd.Timestamp(start).date()),
            "end": str(pd.Timestamp(end).date()), "min_assets": min_assets,
            "min_dates": min_dates, "min_date_coverage": min_date_coverage,
            "method": "max_reference_abs_mean_daily_cross_sectional_spearman"}
