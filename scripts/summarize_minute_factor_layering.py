"""Audit five-group ordering and RankIC stability using frozen cached signals.

Grouping uses signal-day values only. Next-open labels are evaluation-only;
group returns are gross diagnostics, not executable net portfolio returns.
Net annual performance is joined from the existing cost replay report.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factor_common.grouping import assign_groups  # noqa: E402
from factor_common.labels import make_labels  # noqa: E402
from factor_common.loader import load_factor  # noqa: E402
from factor_common.manager import FactorManager  # noqa: E402
from factor_common.metrics import _daily_ic, summarize_returns  # noqa: E402
from factor_common.storage import FactorStorage  # noqa: E402
from scripts.summarize_minute_factor_wear_costs import (  # noqa: E402
    CACHE, DATA_END, END, REPORT, START, YEARS, load_saved_matrix,
)


def main():
    manager = FactorManager(base_dir=CACHE, reports_dir=CACHE, persist_evaluations=False)
    storage = FactorStorage(CACHE, flat=True)
    opens = manager.dp.get_single_data("open", start=START, end=DATA_END)
    labels = make_labels(opens, 1).loc[START:END]
    universe = manager.dp.get_universe(start=START, end=END)
    costs = pd.read_csv(REPORT)
    rows, monthly_rows = [], []
    out = ROOT / "reports/minute_factor_layering_stability_20240101_20261003.csv"
    checked_vector_ic = False
    paths = sorted(p for p in (ROOT / "factor_analyse/minute_factor").glob("*.py")
                   if not p.name.startswith("_"))
    for number, path in enumerate(paths, 1):
        spec = load_factor(path)
        values = load_saved_matrix(storage, spec)
        if values is None:
            for period in (*YEARS, "full"):
                rows.append({"factor": spec.factor_id, "period": period,
                             "analysis_status": "missing_or_stale_signal_cache",
                             "signal_source_sha256": spec.source_sha256})
            print(f"[{number}/{len(paths)}] {spec.factor_id}: stale cache excluded", flush=True)
            continue
        values = values.loc[START:END]
        values = values.where(universe.reindex(index=values.index, columns=values.columns)
                              .fillna(False))
        factor_labels = labels.reindex(index=values.index, columns=values.columns)
        groups, _ = assign_groups(values, 5)
        group_returns = pd.DataFrame({
            f"group_{g}": factor_labels.where(groups == g).mean(axis=1)
            for g in range(1, 6)
        })
        paired = np.isfinite(values) & np.isfinite(factor_labels)
        daily_ic = values.where(paired).rank(axis=1).corrwith(
            factor_labels.where(paired).rank(axis=1), axis=1)
        daily_ic = daily_ic.where(paired.sum(axis=1) >= 3).dropna()
        if not checked_vector_ic:
            reference = _daily_ic(values, factor_labels).set_index("date")["rank_ic"]
            if not daily_ic.index.equals(reference.index):
                raise RuntimeError("Vector RankIC dates differ from framework")
            max_diff = float((daily_ic - reference).abs().max())
            if max_diff > 1e-12:
                raise RuntimeError(f"Vector RankIC differs from framework: {max_diff}")
            print(f"Framework RankIC equivalence: max_abs_diff={max_diff:.3g}", flush=True)
            checked_vector_ic = True
        direction = spec.setting["factor_direction"]
        signed_ic = daily_ic * direction
        monthly_ic = signed_ic.groupby(signed_ic.index.to_period("M")).mean()
        for month, ic in monthly_ic.items():
            monthly_rows.append({"factor": spec.factor_id, "month": str(month),
                                 "directional_rankic": ic})
        for period in (*YEARS, "full"):
            returns = group_returns if period == "full" else group_returns.loc[
                group_returns.index.year == period]
            ic = signed_ic if period == "full" else signed_ic.loc[signed_ic.index.year == period]
            mi = monthly_ic if period == "full" else monthly_ic.loc[monthly_ic.index.year == period]
            # October 2026 contains only one complete signal day; exclude
            # unfinished calendar months from monthly stability fractions.
            mi = mi.loc[mi.index.to_timestamp(how="end").normalize() <= END]
            means = returns.mean().to_numpy()
            ordered = means if direction == 1 else means[::-1]
            compounded = np.array([summarize_returns(returns[col])["total_return"]
                                   for col in returns.columns], dtype=float)
            ordered_compounded = compounded if direction == 1 else compounded[::-1]
            row = {
                "factor": spec.factor_id, "period": period, "factor_direction": direction,
                "analysis_status": "complete",
                "signal_source_sha256": spec.source_sha256,
                "signal_end": str(END.date()), "market_data_end": str(DATA_END.date()),
                "directional_rankic": ic.mean(),
                "directional_rankicir": ic.mean() / ic.std(ddof=1) if ic.std(ddof=1) > 1e-12 else np.nan,
                "rankic_dates": len(ic),
                "positive_ic_months": int((mi > 0).sum()), "ic_months": len(mi),
                "positive_ic_month_fraction": (mi > 0).mean() if len(mi) else np.nan,
                "group_mean_order_rho": spearmanr(np.arange(5), ordered).statistic,
                "group_total_order_rho": spearmanr(np.arange(5), ordered_compounded).statistic,
                "ordered_adjacent_pairs": int((np.diff(ordered) > 0).sum()),
                "ordered_total_adjacent_pairs": int((np.diff(ordered_compounded) > 0).sum()),
                "gross_preferred_minus_opposite_bps": (ordered[-1] - ordered[0]) * 10000,
                "label": "D+1_open_to_D+2_open; grouping uses D signal; gross diagnostics",
            }
            for g in range(5):
                row[f"group_{g+1}_mean_bps"] = means[g] * 10000
                row[f"group_{g+1}_total_return"] = compounded[g]
            if period != "full":
                matched = costs.loc[(costs.factor == spec.factor_id) & (costs.year == period)]
                if len(matched) != 1:
                    raise RuntimeError(f"Expected one cost row for {spec.factor_id}/{period}")
                net = matched.iloc[0]
                for field in ("return", "sharpe", "max_drawdown", "wear_cost_pct_initial_equity", "status"):
                    row[f"net_{field}"] = net[field]
            rows.append(row)
        if number % 8 == 0 or number == len(paths):
            print(f"[{number}/{len(paths)}] {spec.factor_id}: grouping and IC audited", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    pd.DataFrame(monthly_rows).to_csv(out.with_name(out.stem + "_monthly_ic.csv"),
                                    index=False, encoding="utf-8-sig")
    print(f"Saved {len(rows)} period rows: {out}", flush=True)


if __name__ == "__main__":
    main()
