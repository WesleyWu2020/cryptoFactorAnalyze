"""Residualised-feature GBDT study on top of the frozen scheme-E protocol.

Motivation (user question): the 2026 losses are concentrated in a few months.
The correlation diagnostic (mean |daily cross-sectional corr| 0.171 in 2025,
0.184 in 2026-01..04, 0.196 in 2026-05..09) shows the collinearity structure is
essentially STABLE across the break, so concentrated losses point at shared
style exposure rather than a sudden redundancy shock.  This module therefore
tests NEUTRALISATION against a small a-priori style set:

    log_market_cap_rank (size), log_relative_quote_volume (liquidity),
    btc_beta_20d (market beta)

Every remaining feature is residualised per day by a cross-sectional OLS on the
three styles plus intercept, in the existing rank space.  The operation is
row-wise within each date, so it uses only date-t information (no look-ahead).
Two variants are compared against scheme E on identical monthly nested fits:

- ``neutral``  28 residual features (style columns removed)
- ``augment``  31 raw + 28 residual features

Everything else is frozen from scheme E: static training window, monthly refit,
first-half feature stability selection, second-half three forward folds with an
eight-day embargo, gated penalised-Sharpe selection, four shallow GBDT configs,
date-equal + causal regime weights.  Evaluated on 2025 (development) and
2026 Q1-Q3 (EXPOSED for development; not a confirmatory test).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import (
    ceiling,
    joint,
    joint_head,
    ml_nested,
    ml_objective_monthly,
    ml_objective_monthly_2026_eval,
    ml_rolling,
    source_panels,
)
from Reinforcement_Learning.dfq_robustness import common

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_residual_gbdt_2026_12_17"
PRIOR_E_2025 = ml_objective_monthly.RUN
PRIOR_E_2026 = ml_objective_monthly_2026_eval.RUN
START = pd.Timestamp("2024-01-01")
END_2025 = pd.Timestamp("2025-12-31")
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2026-09-30")
STYLES = ("log_market_cap_rank", "log_relative_quote_volume", "btc_beta_20d")
VARIANTS = ("neutral", "augment")


# --------------------------------------------------------------------- residualisation
def neutralize_day(Xt, style_cols):
    """Cross-sectional OLS residuals for one date (row-local in time).

    ``Xt`` is (N, P) with NaN outside the eligible mask.  Rows with any missing
    style value are excluded from the regression and receive NaN residuals.
    Each target column is fitted on its own finite rows.  Returns (N, P).
    """
    Xt = np.asarray(Xt, dtype=float)
    S = Xt[:, style_cols]
    valid = np.isfinite(S).all(axis=1)
    out = np.full(Xt.shape, np.nan, dtype=float)
    if valid.sum() < len(style_cols) + 3:
        return out
    rows = np.where(valid)[0]
    B = np.column_stack([np.ones(len(rows)), S[valid]])
    for j in range(Xt.shape[1]):
        y = Xt[valid, j]
        mask = np.isfinite(y)
        if mask.sum() < len(style_cols) + 2:
            continue
        coef, *_ = np.linalg.lstsq(B[mask], y[mask], rcond=None)
        out[rows[mask], j] = y[mask] - B[mask] @ coef
    return out


def residualize_panel(panel, styles=STYLES):
    """Return (neutral_panel, augment_panel) sharing labels/eligibility.

    Both are shallow copies of the input panel with replaced ``X``/``names``;
    the original panel is never mutated.
    """
    style_idx = [panel.names.index(name) for name in styles]
    keep = [i for i in range(panel.P) if i not in style_idx]
    Xn = np.full((panel.T, panel.N, len(keep)), np.nan, dtype=np.float32)
    for t in range(panel.T):
        mask = panel.eligible[t]
        if not mask.any():
            continue
        day = neutralize_day(panel.X[t], style_idx)
        Xn[t] = day[:, keep].astype(np.float32)
    neutral_names = [f"{panel.names[i]}_resid" for i in keep]
    neutral = copy.copy(panel)
    neutral.X, neutral.names, neutral.P = Xn, neutral_names, len(keep)
    augment = copy.copy(panel)
    augment.X = np.concatenate([panel.X, Xn], axis=2)
    augment.names = list(panel.names) + neutral_names
    augment.P = panel.P + len(keep)
    return neutral, augment


def make_months(start_year, n_months):
    rows = []
    for month in range(1, n_months + 1):
        start = pd.Timestamp(year=start_year, month=month, day=1)
        rows.append({"month": f"{start_year}-{month:02d}", "test_start": start,
                     "test_end": start + pd.offsets.MonthEnd(0)})
    return rows


# --------------------------------------------------------------------- fitting
def fit_variant_months(panel, regimes, months, variant):
    prediction = np.full((panel.T, panel.N), np.nan, dtype=float)
    fits, cv_tables = [], []
    for entry in months:
        month, test_start, test_end = entry["month"], entry["test_start"], entry["test_end"]
        train_end = test_start - pd.Timedelta(days=ml_nested.PURGE_DAYS)
        train_dates = panel.dates[(panel.dates >= START) & (panel.dates <= train_end)]
        test_dates = panel.dates[(panel.dates >= test_start) & (panel.dates <= test_end)]
        test_idx = np.where(panel.dates.isin(test_dates))[0]
        selection_dates, _ = ml_nested.inner_folds(train_dates)
        features, _ = ml_nested.feature_stability(panel, selection_dates)
        best, table = ml_objective_monthly.tune_variant(panel, train_dates, features, regimes,
                                                        "sharpe", month, "static")
        cv_tables.append(table.assign(variant=variant))
        _, pred, info = ml_objective_monthly.fit_variant(panel, train_dates, test_dates,
                                                         features, best, regimes, tail=False)
        prediction[test_idx] = pred[test_idx]
        fits.append({"month": month, "variant": variant, "config": best["name"],
                     "feature_count": len(features),
                     "train_end": str(train_end.date()), **info})
        print(f"  {month} {variant}: {best['name']} features={len(features)}", flush=True)
    return prediction, fits, cv_tables


# --------------------------------------------------------------------- evaluation
def evaluate(market, prediction, start, end):
    account = common.Account(market, start, end)
    eligible = market.eligible.to_numpy()
    raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                       index=market.open.index, columns=market.open.columns)
    info = account.run(account.targets(raw))
    net = info.net_bp
    ic = ml_rolling._ic_series(market, prediction, start, end)
    std = net.std(ddof=1)
    monthly = net.groupby(net.index.to_period("M")).mean()
    metrics = {"rank_ic": float(ic.mean()),
               "net_bp": float(net.mean()),
               "total_return_pct": float((np.prod(1 + net / 1e4) - 1) * 100),
               "sharpe": float(np.sqrt(365) * net.mean() / std) if std > 0 else np.nan,
               "max_drawdown_pct": ml_nested._drawdown(net) * 100,
               "turnover": float(info.turnover.mean()),
               "positive_months": int((monthly > 0).sum()), "months": len(monthly),
               "worst_month_net_bp": float(monthly.min())}
    daily = pd.DataFrame({"date": net.index, "net_bp": net.to_numpy(),
                          "turnover": info.turnover.to_numpy()})
    daily_ic = pd.DataFrame({"date": ic.index, "ic": ic.to_numpy()})
    return metrics, daily, daily_ic


def paired_vs_E(daily, daily_ic, reference_daily, reference_ic, label):
    ref = reference_daily.rename(columns={"standalone_net_bp": "ref_net"})
    merged = daily.merge(ref[["date", "ref_net"]], on="date", validate="one_to_one")
    net_stats = joint_head.block_stats(merged.net_bp - merged.ref_net)
    ref_ic = reference_ic.rename(columns={"ic": "ref_ic"})
    pair = daily_ic.merge(ref_ic[["date", "ref_ic"]], on="date", validate="one_to_one").dropna()
    ic_stats = joint_head.block_stats(pair.ic - pair.ref_ic)
    return {"window": label, "delta_rank_ic": ic_stats["mean"],
            "delta_ic_low90": ic_stats["low90"], "delta_ic_high90": ic_stats["high90"],
            "delta_net_bp": net_stats["mean"], "delta_net_low90": net_stats["low90"],
            "delta_net_high90": net_stats["high90"]}


# --------------------------------------------------------------------- run
def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    if path.exists():
        return runner.load(path)
    files = joint.code_hashes()
    for name in ("residual_gbdt.py", "ml_objective_monthly.py", "ml_nested.py",
                 "ml_rolling.py", "ceiling.py", "source_panels.py"):
        file = Path(__file__).resolve().parent / name
        files[str(file.relative_to(ROOT))] = runner.digest(file)
    design = {
        "registered_on": "2026-12-17",
        "scope": "test whether per-day cross-sectional neutralisation against a fixed "
                 "style set improves scheme E; 2025 is the development window, "
                 "2026 Q1-Q3 is EXPOSED for development; not a confirmatory test",
        "motivation": "collinearity diagnostic is stable across the 2026-05 break "
                      "(mean |corr| 0.171/0.184/0.196), so the hypothesis under test is "
                      "shared style exposure, not a redundancy shock",
        "styles": list(STYLES),
        "variants": {"neutral": "28 per-day OLS residual features (style columns removed)",
                     "augment": "31 raw + 28 residual features"},
        "causality": "residualisation is row-local within each date; no future information",
        "protocol": "identical to scheme E: static window, monthly refit, first-half "
                    "feature stability, three embargoed forward folds, gated penalised "
                    "Sharpe selection, four shallow GBDT configs",
        "references": {"2025": str(PRIOR_E_2025.relative_to(ROOT)),
                       "2026Q1Q3": str(PRIOR_E_2026.relative_to(ROOT))},
        "code": files,
    }
    runner.dump(path, design)
    return design


def run_experiment(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    registration(out)
    started = time.perf_counter()
    summary_rows, paired_rows = [], []
    for label, role, months, start, end in (
        ("2025", "validation", make_months(2025, 12), pd.Timestamp("2025-01-01"), END_2025),
        ("2026Q1Q3", "test", make_months(2026, 9), TEST_START, TEST_END),
    ):
        market = source_panels.data_market(role)
        panel = ceiling.PanelData(market)
        regimes = ml_nested.causal_regimes(market.open)
        neutral, augment = residualize_panel(panel)
        print(f"{label}: panel residualised in {time.perf_counter() - started:.1f}s", flush=True)
        ref_daily = pd.read_parquet((PRIOR_E_2025 if label == "2025" else PRIOR_E_2026)
                                    / ("daily_2025.parquet" if label == "2025"
                                       else "daily_2026Q1Q3.parquet"))
        ref_ic = pd.read_parquet((PRIOR_E_2025 if label == "2025" else PRIOR_E_2026)
                                 / ("daily_ic_2025.parquet" if label == "2025"
                                    else "daily_ic_2026Q1Q3.parquet"))
        ref_daily = ref_daily[ref_daily.model == "static_sharpe_selection"][["date", "standalone_net_bp"]]
        ref_ic = ref_ic[ref_ic.model == "static_sharpe_selection"][["date", "ic"]]
        all_fits, all_cv = [], []
        for variant, sub in (("neutral", neutral), ("augment", augment)):
            prediction, fits, cv = fit_variant_months(sub, regimes, months, variant)
            metrics, daily, daily_ic = evaluate(market, prediction, start, end)
            summary_rows.append({"window": label, "variant": variant, **metrics})
            daily.to_parquet(out / f"daily_{variant}_{label}.parquet", index=False)
            daily_ic.to_parquet(out / f"daily_ic_{variant}_{label}.parquet", index=False)
            paired = paired_vs_E(daily, daily_ic, ref_daily, ref_ic, label)
            paired["variant"] = variant
            paired_rows.append(paired)
            all_fits.extend(fits)
            all_cv.extend(cv)
            print(f"{label} {variant}: IC={metrics['rank_ic']:.4f} "
                  f"net={metrics['net_bp']:.3f} sharpe={metrics['sharpe']:.3f}", flush=True)
        pd.DataFrame(all_fits).to_csv(out / f"fits_{label}.csv", index=False)
        pd.concat(all_cv, ignore_index=True).to_csv(out / f"inner_cv_{label}.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out / "results.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "paired_vs_E.csv", index=False)
    runner.dump(out / "analysis_summary.json", {
        "scope": "residualised-feature scheme-E study; 2026 exposed for development",
        "elapsed_seconds": time.perf_counter() - started,
        "prereg_sha256": runner.digest(out / "prereg.json")})
    print(f"residual study done in {time.perf_counter() - started:.1f}s", flush=True)


# --------------------------------------------------------------------- report
def write_report(out=RUN):
    out = Path(out)
    results = pd.read_csv(out / "results.csv")
    paired = pd.read_csv(out / "paired_vs_E.csv")
    results_fmt = results.copy()
    for column in results_fmt.columns[2:]:
        results_fmt[column] = results_fmt[column].map(lambda value: f"{value:.3f}")
    paired_fmt = paired.copy()
    for column in ("delta_rank_ic", "delta_ic_low90", "delta_ic_high90", "delta_net_bp",
                   "delta_net_low90", "delta_net_high90"):
        paired_fmt[column] = paired_fmt[column].map(lambda value: f"{value:+.4f}")
    lines = [
        "# 残差化特征进 GBDT：与 E 方案的同协议对照", "",
        "**动机修正：共线性结构在 2026-05 前后基本稳定（mean |corr| 0.171→0.184→0.196），"
        "集中亏损更像共同风格暴露被打，而不是冗余突然恶化。本实验检验逐日截面对规模/"
        "流动性/BTC beta 中性化是否改善 E。2025 为开发窗，2026 Q1–Q3 已暴露仅作开发证据。**", "",
        "## 结果", "", results_fmt.to_markdown(index=False), "",
        "## 相对 E 基线的逐日配对差（同窗口）", "", paired_fmt.to_markdown(index=False), "",
        "E 基线：2025 IC 0.1892 / 净 19.47 / Sharpe 2.56；2026 Q1–Q3 IC 0.0871 / 净 4.64 / "
        "Sharpe 0.60 / 回撤 −25.9%。", "",
        "## 文件", "",
        "- `results.csv`：两窗口两变体指标；`paired_vs_E.csv`：配对差。",
        "- `daily_*.parquet`：逐日序列；`fits_*.csv` / `inner_cv_*.csv`：训练记录。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prereg", "run", "report"))
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    if args.stage == "prereg":
        design = registration(args.out)
        print("prereg", args.out / "prereg.json", flush=True)
    elif args.stage == "run":
        run_experiment(args.out)
    else:
        write_report(args.out)


if __name__ == "__main__":
    main()
