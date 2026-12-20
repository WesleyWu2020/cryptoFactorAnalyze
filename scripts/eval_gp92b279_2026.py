"""2026-01-01..2026-10-31 evaluation of the P4 frozen factor.

Evaluates ``factor_analyse/unsubmit/crypto_alpha_top_sum_lsr_volatility_10d.py``
(= GP 92b279b947834812, ``rolling_std_available(top_sum_lsr_mean_1d, 10)``,
direction -1) with the same execution profile used for its 2025 validation
(3-day rebalance, 5 groups, symmetric_fractional ties, fee 0.0005, slippage
0.001, funding included, next-day open execution) on the frozen P4 input
snapshot, and writes a detailed JSON summary next to the HTML report.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "factor_analyse")):
    if p not in sys.path:
        sys.path.insert(0, p)

from factor_common import FactorManager  # noqa: E402
from factor_common.metrics import summarize_returns  # noqa: E402

FACTOR_PATH = (PROJECT_ROOT / "factor_analyse" / "unsubmit"
               / "crypto_alpha_top_sum_lsr_volatility_10d.py")
SNAPSHOT_H5 = (PROJECT_ROOT / "Genetic_Algorithm" / "runs"
               / "ga_external_daily_repaired_p4_rankic_templates_20261219T101544Z.inputs"
               / "crypto_quant.h5")
OUT_DIR = PROJECT_ROOT / "outputs" / "gp_92b279b947834812_eval_2026"

PARAMS = {
    "start": "2026-01-01",
    "end": "2026-10-31",
    "rebalance_days": 3,
    "n_groups": 5,
    "out_of_sample_days": 180,
}


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.date().isoformat()
    return value


def _period_table(ledger: pd.DataFrame, freq: str) -> dict:
    returns = ledger["return"].astype(float).dropna()
    grouped = returns.groupby(returns.index.to_period(freq))
    out = {}
    for period, values in grouped:
        total = float((1.0 + values).prod() - 1.0)
        out[str(period)] = {"return": total, "days": int(len(values))}
    return out


def main() -> int:
    manager = FactorManager(
        h5_path=SNAPSHOT_H5,
        base_dir=OUT_DIR / "factor_results",
        reports_dir=OUT_DIR,
    )
    result = manager.evaluate(str(FACTOR_PATH), params=dict(PARAMS), plot=False)

    perf = result["factor_performance"]
    accounting = result["factor_result"]
    scenarios = accounting["scenarios"]
    group_returns = result["group_returns"]
    profile = result["metadata"]["profile"] if "profile" in result["metadata"] else {}

    summary = {
        "factor_path": str(FACTOR_PATH),
        "snapshot_h5": str(SNAPSHOT_H5),
        "params": PARAMS,
        "status": result["status"],
        "metadata": result["metadata"],
        "diagnostics": result["diagnostics"],
        "split": perf["split"],
        "samples": {},
        "scenarios": {},
        "group_analysis": {},
        "ledger_periods": {},
        "cost_decomposition": {},
    }

    for sample in ("full", "in_sample", "out_of_sample"):
        block = perf["samples"][sample]
        ic = {k: v for k, v in block["ic"].items() if k != "daily"}
        summary["samples"][sample] = {
            "ic": ic,
            "ic_decay": block.get("ic_decay"),
            "rank_ic_autocorr": block.get("rank_ic_autocorr"),
            "rank_ic_half_life": block.get("rank_ic_half_life"),
            "coverage": block.get("coverage"),
            "rebalance_aligned": block.get("rebalance_aligned"),
        }

    for name, block in perf["scenarios"].items():
        summary["scenarios"][name] = {
            "status": block.get("status"),
            "full": block.get("full"),
            "in_sample": block.get("in_sample"),
            "out_of_sample": block.get("out_of_sample"),
            "known_segment": block.get("known_segment"),
        }

    # Per-scenario diagnostics and unresolved funding coverage details.
    summary["scenario_diagnostics"] = {}
    for name in ("gross", "trading_net", "all_costs"):
        scenario = scenarios[name]
        diag = scenario.get("diagnostics") or {}
        entry = {k: v for k, v in diag.items() if not isinstance(v, (pd.DataFrame, pd.Series))}
        coverage = scenario.get("funding_coverage")
        if isinstance(coverage, pd.DataFrame) and not coverage.empty:
            if "status" in coverage.columns:
                entry["funding_coverage_status_counts"] = coverage["status"].value_counts().to_dict()
            unresolved = coverage[~coverage.get("resolved", pd.Series(False, index=coverage.index)).fillna(False).astype(bool)]
            if not unresolved.empty:
                entry["unresolved_funding_coverage"] = unresolved.head(10).to_dict("records")
        summary["scenario_diagnostics"][name] = entry

    # Monthly/quarterly IC from the full-sample daily IC series (raw factor
    # values; direction -1 means the economic sign is the negative).
    daily_ic = pd.DataFrame(perf["samples"]["full"]["ic"]["daily"])
    if not daily_ic.empty:
        daily_ic["date"] = pd.to_datetime(daily_ic["date"])
        daily_ic = daily_ic.set_index("date").astype(float)
        summary["ic_periods"] = {}
        for freq in ("M", "Q"):
            grouped = daily_ic.groupby(daily_ic.index.to_period(freq))
            summary["ic_periods"][freq] = {
                str(period): {
                    "rank_ic_mean": float(frame["rank_ic"].mean()),
                    "ic_mean": float(frame["ic"].mean()),
                    "n_dates": int(len(frame)),
                    "positive_rank_ic_days": float((frame["rank_ic"] > 0).mean()),
                }
                for period, frame in grouped
            }

    # Ledger-level monthly / quarterly breakdowns for each scenario.
    for name in ("gross", "trading_net", "all_costs"):
        ledger = scenarios[name]["ledger"]
        if ledger.empty:
            continue
        entry = {
            "monthly": _period_table(ledger, "M"),
            "quarterly": _period_table(ledger, "Q"),
        }
        summary["ledger_periods"][name] = entry
        if name == "all_costs":
            cols = ["price_pnl", "funding_cashflow", "fee", "slippage", "trade_notional"]
            summary["cost_decomposition"] = {
                col: float(ledger[col].sum()) for col in cols if col in ledger
            }
            summary["cost_decomposition"]["n_days"] = int(len(ledger))
            summary["cost_decomposition"]["avg_daily_turnover"] = float(
                (ledger["trade_notional"] / (ledger["equity"] + ledger["fee"] + ledger["slippage"])).mean()
            )

    # Direction -1: long = group_1 (lowest factor), short = group_5 (highest).
    group_cols = [c for c in group_returns.columns]
    groups = {}
    for col in group_cols:
        series = group_returns[col].astype(float).dropna()
        stats = summarize_returns(series, periods_per_year=365)
        stats["cumulative_2026"] = float((1.0 + series).prod() - 1.0) if len(series) else None
        groups[col] = stats
    spread = group_returns["group_1"] - group_returns["group_5"]
    spread_stats = summarize_returns(spread.dropna(), periods_per_year=365)
    spread_stats["cumulative_2026"] = float((1.0 + spread.dropna()).prod() - 1.0)

    # Rebalance-aligned (non-overlapping) 3-day label returns: signal date d is
    # used when its next-open execution day satisfies the backtest schedule
    # (exec - 2024-01-01) % 3 == 0.
    aligned_index = [
        day for day in group_returns.index
        if ((day + pd.Timedelta(days=1) - pd.Timestamp("2024-01-01")).days % 3 == 0)
    ]
    aligned = group_returns.loc[group_returns.index.isin(aligned_index)].astype(float)
    hpy = 365.0 / 3.0

    def _period_stats(series: pd.Series) -> dict:
        s = series.dropna()
        if len(s) < 2:
            return {"n_periods": int(len(s))}
        total = float((1.0 + s).prod() - 1.0)
        std = float(s.std(ddof=1))
        mean = float(s.mean())
        ann_ret = (1.0 + total) ** (hpy / len(s)) - 1.0 if 1.0 + total > 0 else -1.0
        nav = np.concatenate(([1.0], np.cumprod(1.0 + s.to_numpy())))
        dd = float(((np.maximum.accumulate(nav) - nav) / np.maximum.accumulate(nav)).max())
        return {
            "n_periods": int(len(s)),
            "mean_period_return": mean,
            "win_rate": float((s > 0).mean()),
            "total_return_compounded": total,
            "annualized_return": float(ann_ret),
            "annualized_vol": float(std * math.sqrt(hpy)),
            "sharpe": float(mean / std * math.sqrt(hpy)) if std > 1e-12 else None,
            "max_drawdown": dd,
        }

    aligned_groups = {col: _period_stats(aligned[col]) for col in group_cols}
    aligned_spread = _period_stats(aligned["group_1"] - aligned["group_5"])
    aligned_ls_50 = _period_stats((aligned["group_1"] - aligned["group_5"]) / 2.0)

    summary["group_analysis"] = {
        "groups_daily_simple_sum_convention": groups,
        "group1_minus_group5_daily_simple_sum_spread": spread_stats,
        "rebalance_aligned_groups": aligned_groups,
        "rebalance_aligned_group1_minus_group5": aligned_spread,
        "rebalance_aligned_50_50_long_short": aligned_ls_50,
        "rebalance_aligned_n_periods_dates": [d.date().isoformat() for d in aligned.index[:3]] + ["...", aligned.index[-1].date().isoformat()] if len(aligned) else [],
        "group_rank_corr_with_return": None,
    }
    if group_cols:
        ordered = [aligned_groups[c].get("total_return_compounded") for c in group_cols]
        idx = list(range(1, len(group_cols) + 1))
        if all(v is not None for v in ordered):
            corr = pd.Series(idx).corr(pd.Series(ordered), method="spearman")
            # Group 5 is the long leg under direction +1 / short under -1; the
            # monotonic ordering expected for direction -1 is high -> low.
            summary["group_analysis"]["group_rank_corr_with_return"] = float(corr)

    summary = _clean(summary)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "metrics_2026.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path)
    print(json.dumps({
        "status": summary["status"],
        "split": summary["split"],
        "full_ic": summary["samples"]["full"]["ic"],
        "scenarios": {k: {"status": v["status"], "full": v["full"], "known_segment": v["known_segment"]}
                      for k, v in summary["scenarios"].items()},
        "scenario_diagnostics": summary["scenario_diagnostics"],
        "aligned_groups": summary["group_analysis"]["rebalance_aligned_groups"],
        "aligned_spread": summary["group_analysis"]["rebalance_aligned_group1_minus_group5"],
        "aligned_50_50": summary["group_analysis"]["rebalance_aligned_50_50_long_short"],
        "cost_decomposition": summary["cost_decomposition"],
        "ic_periods": summary.get("ic_periods"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
