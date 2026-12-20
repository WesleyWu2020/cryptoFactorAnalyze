"""One-shot preregistered confirmation of E + hivol_quarter on 2026-10-01..11-30.

Protocol (frozen before this window is scored):
- Scheme E signal, replayed unchanged: static training window 2024-01-01 .. test
  month - 6 days, monthly refit, first-half feature stability selection, three
  embargoed forward folds, gated penalised-Sharpe selection over four fixed
  shallow GBDT configurations, date-equal + causal regime weights.
- hivol_quarter guard: trailing 20d market-median realised vol > trailing 120d
  median (lagged one day) -> scale target weights to 0.25, otherwise 1.0.
  Scale changes are executed and charged by the full-cost account.
- Baseline: the identical E signal with no guard, same account, same window.

Hard pass criteria (fixed a priori, evaluated once, no threshold re-tuning):
1. worst calendar month net >= -25 bp/day;
2. max drawdown magnitude reduced by >= 30% versus the unguarded baseline;
3. guarded net >= 80% of baseline net when baseline net > 0, else guarded net
   >= baseline net.

The test snapshot extends to 2026-12-06 so that 5-day labels through 2026-11-30
are fully matured; scoring is hard-clamped to 2026-11-30.  November's training
window includes October data (pre-registered deployment behaviour), never data
from the scored month itself or later.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import (
    ceiling,
    joint,
    ml_nested,
    ml_objective_monthly,
    ml_rolling,
    regime_guard_2026,
    source_panels,
)
from Reinforcement_Learning.dfq_robustness import common

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_e_guard_confirm_2026q4_2026_12_17"
START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2026-10-01")
TEST_END = pd.Timestamp("2026-11-30")
GUARD_LEVEL = 0.25
PASS_WORST_MONTH_BP = -25.0
PASS_DRAWDOWN_REDUCTION = 0.30
PASS_NET_RETENTION = 0.80


def outer_months():
    rows = []
    for month in (10, 11):
        start = pd.Timestamp(year=2026, month=month, day=1)
        rows.append({"month": f"2026-{month:02d}", "test_start": start,
                     "test_end": start + pd.offsets.MonthEnd(0)})
    return rows


def train_bounds(test_start):
    return START, pd.Timestamp(test_start) - pd.Timedelta(days=ml_nested.PURGE_DAYS)


def verdict(baseline, guarded):
    """Preregistered pass/fail rules; evaluated exactly once on saved metrics."""
    worst_month = float(guarded["worst_month_net_bp"])
    base_dd = abs(float(baseline["max_drawdown_pct"]))
    guard_dd = abs(float(guarded["max_drawdown_pct"]))
    base_net = float(baseline["net_bp"])
    guard_net = float(guarded["net_bp"])
    dd_reduction = 1 - guard_dd / base_dd if base_dd > 0 else np.nan
    net_ok = guard_net >= (PASS_NET_RETENTION * base_net if base_net > 0 else base_net)
    checks = {
        "worst_month_ge_minus25": {"value": worst_month, "threshold": PASS_WORST_MONTH_BP,
                                   "pass": bool(worst_month >= PASS_WORST_MONTH_BP)},
        "drawdown_reduction_ge_30pct": {"value": dd_reduction,
                                        "threshold": PASS_DRAWDOWN_REDUCTION,
                                        "pass": bool(np.isfinite(dd_reduction)
                                                     and dd_reduction >= PASS_DRAWDOWN_REDUCTION)},
        "net_retention": {"baseline_net_bp": base_net, "guarded_net_bp": guard_net,
                          "pass": bool(net_ok)},
    }
    return {"checks": checks, "overall_pass": bool(all(c["pass"] for c in checks.values()))}


def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    if path.exists():
        return runner.load(path)
    files = joint.code_hashes()
    for name in ("e_guard_confirm_2026q4.py", "regime_guard_2026.py",
                 "ml_objective_monthly.py", "ml_nested.py", "ml_rolling.py",
                 "ceiling.py", "source_panels.py"):
        file = Path(__file__).resolve().parent / name
        files[str(file.relative_to(ROOT))] = runner.digest(file)
    design = {
        "registered_on": "2026-12-17",
        "scope": "one-shot preregistered confirmation of E + hivol_quarter on "
                 "2026-10-01..2026-11-30; no threshold re-tuning after scoring; "
                 "failure means reverting to unguarded E, not revising the guard",
        "data": {"role": "test", "start": str(TEST_START.date()), "end": str(TEST_END.date()),
                 "snapshot": "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15/inputs/ext_v2_test.h5",
                 "snapshot_sha256": runner.digest(source_panels.INPUTS / "ext_v2_test.h5"),
                 "note": "snapshot extends to 2026-12-06 only to mature 5-day labels"},
        "signal": "scheme E replayed unchanged (static window, monthly refit, "
                  "gated penalised-Sharpe selection, four shallow GBDT configs)",
        "guard": {"trigger": "trailing 20d median-open realised vol > trailing 120d median "
                             "(regime lagged one day)",
                  "level": GUARD_LEVEL, "name": "hivol_quarter"},
        "pass_criteria": {"worst_month_net_bp_min": PASS_WORST_MONTH_BP,
                          "drawdown_reduction_min": PASS_DRAWDOWN_REDUCTION,
                          "net_retention_min_when_baseline_positive": PASS_NET_RETENTION,
                          "baseline_negative_rule": "guarded net >= baseline net"},
        "code": files,
    }
    runner.dump(path, design)
    return design


def fit_signal(panel, regimes):
    prediction = np.full((panel.T, panel.N), np.nan, dtype=float)
    fits, cv_tables = [], []
    for entry in outer_months():
        month, test_start, test_end = entry["month"], entry["test_start"], entry["test_end"]
        train_start, train_end = train_bounds(test_start)
        train_dates = panel.dates[(panel.dates >= train_start) & (panel.dates <= train_end)]
        test_dates = panel.dates[(panel.dates >= test_start) & (panel.dates <= test_end)]
        test_idx = np.where(panel.dates.isin(test_dates))[0]
        selection_dates, _ = ml_nested.inner_folds(train_dates)
        features, _ = ml_nested.feature_stability(panel, selection_dates)
        best, table = ml_objective_monthly.tune_variant(panel, train_dates, features, regimes,
                                                        "sharpe", month, "static")
        cv_tables.append(table)
        _, pred, info = ml_objective_monthly.fit_variant(panel, train_dates, test_dates,
                                                         features, best, regimes, tail=False)
        prediction[test_idx] = pred[test_idx]
        fits.append({"month": month, "config": best["name"], "feature_count": len(features),
                     "train_end": str(train_end.date()), **info})
        print(f"{month}: train_end={train_end.date()} {best['name']} "
              f"features={len(features)}", flush=True)
    return prediction, fits, cv_tables


def run_experiment(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    registration(out)
    started = time.perf_counter()
    market = source_panels.data_market("test")
    if market.open.index.max() < TEST_END or market.labels.index.max() < TEST_END:
        raise RuntimeError("test snapshot does not cover the confirmation window")
    panel = ceiling.PanelData(market)
    regimes = ml_nested.causal_regimes(market.open)
    prediction, fits, cv_tables = fit_signal(panel, regimes)
    pd.DataFrame(fits).to_csv(out / "fits.csv", index=False)
    pd.concat(cv_tables, ignore_index=True).to_csv(out / "inner_cv.csv", index=False)

    account = common.Account(market, TEST_START, TEST_END)
    eligible = market.eligible.to_numpy()
    raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                       index=market.open.index, columns=market.open.columns)
    targets = account.targets(raw)
    ic = ml_rolling._ic_series(market, prediction, TEST_START, TEST_END)
    hivol = regime_guard_2026.hivol_flag(account.days, regimes)
    scale = regime_guard_2026.guard_scale(account.days, hivol, GUARD_LEVEL)
    pd.DataFrame({"date": account.days, "hivol": hivol,
                  "scale": scale.to_numpy()}).to_csv(out / "guard_flags.csv", index=False)

    rows, daily_frames = [], []
    for name, s in (("baseline_E", pd.Series(1.0, index=scale.index)),
                    ("E_hivol_quarter", scale)):
        decision = s.reindex(targets.index).ffill().fillna(1.0)
        info = account.run(targets.mul(decision, axis=0))
        net = info.net_bp
        std = net.std(ddof=1)
        monthly = net.groupby(net.index.to_period("M")).mean()
        rows.append({"model": name, "rank_ic": float(ic.mean()),
                     "net_bp": float(net.mean()),
                     "total_return_pct": float((np.prod(1 + net / 1e4) - 1) * 100),
                     "sharpe": float(np.sqrt(365) * net.mean() / std) if std > 0 else np.nan,
                     "max_drawdown_pct": ml_nested._drawdown(net) * 100,
                     "turnover": float(info.turnover.mean()),
                     "worst_month_net_bp": float(monthly.min()),
                     "oct_net_bp": float(monthly.get(pd.Period("2026-10"), np.nan)),
                     "nov_net_bp": float(monthly.get(pd.Period("2026-11"), np.nan)),
                     "hivol_days": int(hivol.sum()), "days": len(hivol)})
        daily_frames.append(pd.DataFrame({
            "date": net.index, "model": name, "net_bp": net.to_numpy(),
            "price_bp": info.price_pnl_bp.to_numpy(), "funding_bp": info.funding_bp.to_numpy(),
            "turnover": info.turnover.to_numpy()}))
    result = pd.DataFrame(rows)
    result.to_csv(out / "results.csv", index=False)
    pd.concat(daily_frames, ignore_index=True).to_parquet(out / "daily.parquet", index=False)
    baseline, guarded = result.iloc[0], result.iloc[1]
    decision = verdict(baseline, guarded)
    runner.dump(out / "verdict.json", decision)
    runner.dump(out / "analysis_summary.json", {
        "scope": "one-shot confirmation of E + hivol_quarter on 2026-10..11",
        "market_max_loaded": str(market.open.index.max().date()),
        "scored_end": str(TEST_END.date()),
        "elapsed_seconds": time.perf_counter() - started,
        "prereg_sha256": runner.digest(out / "prereg.json")})
    print(f"confirmation done in {time.perf_counter() - started:.1f}s "
          f"overall_pass={decision['overall_pass']}", flush=True)
    return result, decision


def write_report(out=RUN):
    out = Path(out)
    result = pd.read_csv(out / "results.csv")
    decision = runner.load(out / "verdict.json")
    flags = pd.read_csv(out / "guard_flags.csv")
    table = result.copy()
    for column in table.columns[1:]:
        table[column] = table[column].map(lambda value: f"{value:.3f}")
    lines = [
        "# E + hivol_quarter 预注册确认：2026-10-01 至 2026-11-30", "",
        "**一次性确认协议：信号与 guard 规则在评分前冻结；任何门槛不过都回退到无 guard 的 E，"
        "不在本窗口回头调参。**", "",
        "## 结果", "", table.to_markdown(index=False), "",
        f"hivol 触发：{int(flags.hivol.sum())}/{len(flags)} 个信号日（敞口降至 25%）。", "",
        "## 预注册判定", "",
    ]
    for name, check in decision["checks"].items():
        lines.append(f"- `{name}`：**{'通过' if check['pass'] else '未通过'}**（{check}）")
    lines += ["", f"**总体判定：{'通过' if decision['overall_pass'] else '未通过'}。**", "",
              "## 文件", "",
              "- `results.csv` / `daily.parquet`：指标与逐日序列；`guard_flags.csv`：逐日触发。",
              "- `fits.csv` / `inner_cv.csv`：E 信号逐月训练记录；`verdict.json`：判定明细。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prereg", "run", "report"))
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    if args.stage == "prereg":
        design = registration(args.out)
        print("prereg", args.out / "prereg.json", design["data"], flush=True)
    elif args.stage == "run":
        run_experiment(args.out)
    else:
        write_report(args.out)


if __name__ == "__main__":
    main()
