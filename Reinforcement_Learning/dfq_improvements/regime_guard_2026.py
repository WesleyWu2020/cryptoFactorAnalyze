"""Regime-break diagnosis and de-leveraging guard evaluation for scheme E, 2026 Q1-Q3.

Part 1 (diagnosis, descriptive): pinpoints when and how the factor-edge broke in
2026 — rolling 20-day rank IC of the scheme-E signal, per-feature IC shift
between 2026-01..04 and 2026-05..09, and the volatility/trend regime context of
the bad months (June -50 bp/day, September -42 bp/day).

Part 2 (guard evaluation): a small fixed family of causal, past-only exposure
scales applied to the full-cost account targets of scheme E:

- ``hivol``     trailing 20d market vol > trailing 120d median (the existing
                causal regime definition) -> scale to 0.5 / 0.25
- ``icbreak``   trailing 20d mean of the strategy's own realised rank IC,
                lagged by HOLD_DAYS+1 so only matured labels enter -> scale to
                0.5 / 0.25 when negative
- ``either``    union of the two triggers

Honesty boundary: 2026 Q1-Q3 is now an exposed development window for this
mechanism evaluation.  The guard family and its parameters are fixed a priori
(no threshold search on 2026 outcomes), but this is NOT a confirmatory test.
Any guard adopted here must be re-validated on a future untouched window.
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
    ml_objective_monthly_2026_eval,
    ml_rolling,
    source_panels,
)
from Reinforcement_Learning.dfq_robustness import common

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_regime_guard_2026_12_17"
PRIOR_E = ml_objective_monthly_2026_eval.RUN
START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2026-09-30")
BREAK_DATE = pd.Timestamp("2026-05-01")
IC_WINDOW = 20
GUARD_LEVELS = (0.5, 0.25)
GUARD_NAMES = tuple(
    f"{trigger}_{label}" for trigger in ("hivol", "icbreak", "either")
    for label in ("half", "quarter"))


# --------------------------------------------------------------------- guards
def hivol_flag(dates, regimes):
    """Past-only high-volatility flag from the existing causal regime states."""
    values = regimes.reindex(pd.DatetimeIndex(dates)).fillna("unknown")
    return values.str.endswith("hivol").to_numpy(dtype=bool)


def icbreak_flag(dates, ic_series):
    """Past-only signal-quality break: trailing 20d mean of matured rank IC < 0.

    The IC at date t is only knowable once the 5-day label has matured, so the
    decision at date t may use IC realised up to t - (HOLD_DAYS + 1).
    """
    matured = ic_series.shift(ml_nested.HOLD_DAYS + 1)
    signal = matured.rolling(IC_WINDOW, min_periods=10).mean()
    values = signal.reindex(pd.DatetimeIndex(dates))
    return (values < 0).fillna(False).to_numpy(dtype=bool)


def guard_scale(dates, flag, level):
    """Exposure scale in (0, 1]; causal because ``flag`` is past-only."""
    scale = np.where(np.asarray(flag, dtype=bool), float(level), 1.0)
    return pd.Series(scale, index=pd.DatetimeIndex(dates), name="scale")


def build_guard_scales(dates, regimes, ic_series):
    """All preregistered guard scales plus the baseline (scale 1)."""
    scales = {"baseline": pd.Series(1.0, index=pd.DatetimeIndex(dates), name="scale")}
    flags = {"hivol": hivol_flag(dates, regimes),
             "icbreak": icbreak_flag(dates, ic_series)}
    flags["either"] = flags["hivol"] | flags["icbreak"]
    for trigger in ("hivol", "icbreak", "either"):
        for level, label in zip(GUARD_LEVELS, ("half", "quarter")):
            scales[f"{trigger}_{label}"] = guard_scale(dates, flags[trigger], level)
    return scales, flags


# --------------------------------------------------------------------- diagnosis
def rolling_ic(market, prediction):
    ic = ml_rolling._ic_series(market, prediction, TEST_START, TEST_END)
    rolling = ic.rolling(IC_WINDOW, min_periods=10).mean()
    out = pd.DataFrame({"date": ic.index, "ic": ic.to_numpy(),
                        "rolling_ic": rolling.to_numpy()})
    out["below_zero"] = out.rolling_ic < 0
    return out


def feature_ic_shift(panel):
    """Per-feature mean daily rank IC before vs after the 2026-05 break."""
    rows = []
    before_idx = np.where(panel.dates < BREAK_DATE)[0]
    after_idx = np.where((panel.dates >= BREAK_DATE)
                         & (panel.dates <= TEST_END))[0]
    for feature, name in enumerate(panel.names):
        before_ics, after_ics = [], []
        for t in before_idx:
            mask = ml_nested._valid(panel, t)
            if mask.sum() >= 8:
                value = ml_nested._date_ic(panel.X[t, mask, feature], panel.y[t, mask])
                if np.isfinite(value):
                    before_ics.append(value)
        for t in after_idx:
            mask = ml_nested._valid(panel, t)
            if mask.sum() >= 8:
                value = ml_nested._date_ic(panel.X[t, mask, feature], panel.y[t, mask])
                if np.isfinite(value):
                    after_ics.append(value)
        rows.append({"feature": name,
                     "ic_before": float(np.mean(before_ics)) if before_ics else np.nan,
                     "ic_after": float(np.mean(after_ics)) if after_ics else np.nan,
                     "days_before": len(before_ics), "days_after": len(after_ics)})
    table = pd.DataFrame(rows)
    table["ic_delta"] = table.ic_after - table.ic_before
    table["sign_flip"] = np.sign(table.ic_before) != np.sign(table.ic_after)
    table["abs_ic_decay_pct"] = np.where(
        table.ic_before.abs() > 1e-12,
        (1 - table.ic_after.abs() / table.ic_before.abs()) * 100, np.nan)
    return table.sort_values("ic_delta")


def regime_context(market, regimes, baseline_daily):
    med_open = market.open.median(axis=1)
    ret = med_open.pct_change(fill_method=None)
    monthly = pd.DataFrame({
        "vol_20d": ret.rolling(20, min_periods=10).std(),
        "trend_20d": ret.rolling(20, min_periods=10).mean()}).loc[TEST_START:TEST_END]
    monthly["month"] = monthly.index.to_period("M").astype(str)
    monthly["hivol"] = regimes.reindex(monthly.index).str.endswith("hivol").fillna(False)
    grouped = monthly.groupby("month").agg(
        vol_20d_mean=("vol_20d", "mean"), trend_20d_mean=("trend_20d", "mean"),
        hivol_days=("hivol", "sum"), days=("hivol", "size"))
    daily = baseline_daily.copy()
    daily["month"] = pd.DatetimeIndex(daily.date).to_period("M").astype(str)
    pnl = daily.groupby("month").agg(
        net_bp=("standalone_net_bp", "mean"),
        price_bp=("price_bp", "mean"), funding_bp=("funding_bp", "mean"))
    return grouped.join(pnl)


# --------------------------------------------------------------------- evaluation
def evaluate_guards(market, prediction, scales):
    account = common.Account(market, TEST_START, TEST_END)
    eligible = market.eligible.to_numpy()
    raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                       index=market.open.index, columns=market.open.columns)
    targets = account.targets(raw)
    rows, daily_frames = [], []
    for name, scale in scales.items():
        decision = scale.reindex(targets.index).ffill().fillna(1.0)
        scaled = targets.mul(decision, axis=0)
        assert scaled.abs().sum(axis=1).max() <= 1 + 1e-10
        assert scaled.sum(axis=1).abs().max() <= 1e-10
        info = account.run(scaled)
        net = info.net_bp
        # ``net`` lives on the account calendar (5-day run-off after the last
        # signal day); the guard scale persists through the run-off.
        aligned = scale.reindex(net.index).ffill().fillna(1.0)
        std = net.std(ddof=1)
        monthly = net.groupby(net.index.to_period("M")).mean()
        rows.append({
            "guard": name, "net_bp": float(net.mean()),
            "total_return_pct": float((np.prod(1 + net / 1e4) - 1) * 100),
            "sharpe": float(np.sqrt(365) * net.mean() / std) if std > 0 else np.nan,
            "max_drawdown_pct": ml_nested._drawdown(net) * 100,
            "turnover": float(info.turnover.mean()),
            "fee_slip_bp": float((info.fee_bp + info.slip_bp).mean()),
            "positive_months": int((monthly > 0).sum()), "months": len(monthly),
            "worst_month_net_bp": float(monthly.min()),
            "jun_net_bp": float(monthly.get(pd.Period("2026-06"), np.nan)),
            "sep_net_bp": float(monthly.get(pd.Period("2026-09"), np.nan))})
        frame = pd.DataFrame({"date": net.index, "guard": name, "net_bp": net.to_numpy(),
                              "scale": aligned.to_numpy(),
                              "turnover": info.turnover.to_numpy()})
        frame["month"] = net.index.to_period("M").astype(str)
        daily_frames.append(frame)
    return pd.DataFrame(rows), pd.concat(daily_frames, ignore_index=True)


# --------------------------------------------------------------------- run
def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    if path.exists():
        return runner.load(path)
    files = joint.code_hashes()
    for name in ("regime_guard_2026.py", "ml_objective_monthly_2026_eval.py",
                 "ml_objective_monthly.py", "ml_nested.py", "ml_rolling.py",
                 "ceiling.py", "source_panels.py"):
        file = Path(__file__).resolve().parent / name
        files[str(file.relative_to(ROOT))] = runner.digest(file)
    design = {
        "registered_on": "2026-12-17",
        "scope": "diagnosis of the 2026-05 factor-edge break and evaluation of a "
                 "fixed family of causal de-leveraging guards on scheme E, 2026 Q1-Q3; "
                 "2026 is EXPOSED for this mechanism evaluation; the guard family and "
                 "parameters are fixed a priori (no threshold search on 2026 outcomes); "
                 "this is NOT a confirmatory test and any adopted guard must be "
                 "re-validated on a future untouched window",
        "data": {"role": "test", "start": str(TEST_START.date()), "end": str(TEST_END.date()),
                 "snapshot": "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15/inputs/ext_v2_test.h5",
                 "snapshot_sha256": runner.digest(source_panels.INPUTS / "ext_v2_test.h5")},
        "model": {"name": "static_sharpe_selection",
                  "replay": "ml_objective_monthly_2026_eval.fit_predictions (frozen E protocol)",
                  "consistency_check": "baseline guard (scale=1) daily net must reproduce "
                                       "the prior E 2026 run within 1e-8"},
        "diagnosis": {"rolling_ic_window": IC_WINDOW,
                      "feature_shift_split": ["2026-01-01..2026-04-30", "2026-05-01..2026-09-30"],
                      "regime_states": "ml_nested.causal_regimes"},
        "guards": {"family": ["hivol", "icbreak", "either"],
                   "levels": list(GUARD_LEVELS),
                   "causality": {
                       "hivol": "trailing 20d vol > trailing 120d median (past-only)",
                       "icbreak": f"trailing {IC_WINDOW}d mean of rank IC shifted by "
                                  f"HOLD_DAYS+1 so only matured labels enter"},
                   "application": "row-wise scale on account targets; costs of scale "
                                  "changes are charged by the full-cost account"},
        "evaluation": {"window": [str(TEST_START.date()), str(TEST_END.date())],
                       "account": "5-day full-cost, same as scheme E evaluation"},
        "code": files,
    }
    runner.dump(path, design)
    return design


def run_experiment(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    registration(out)
    started = time.perf_counter()
    market = source_panels.data_market("test")
    panel = ceiling.PanelData(market)
    regimes = ml_nested.causal_regimes(market.open)
    predictions, fits, cv_tables, feature_tables = \
        ml_objective_monthly_2026_eval.fit_predictions(panel, regimes)
    prediction = predictions[ml_objective_monthly_2026_eval.MODEL_NAME]

    diagnosis = rolling_ic(market, prediction)
    diagnosis.to_csv(out / "rolling_ic_2026Q1Q3.csv", index=False)
    feature_ic_shift(panel).to_csv(out / "feature_ic_shift_2026.csv", index=False)

    account = common.Account(market, TEST_START, TEST_END)
    eligible = market.eligible.to_numpy()
    raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                       index=market.open.index, columns=market.open.columns)
    baseline_info = account.run(account.targets(raw))
    baseline_daily = pd.DataFrame({
        "date": baseline_info.index, "standalone_net_bp": baseline_info.net_bp.to_numpy(),
        "price_bp": baseline_info.price_pnl_bp.to_numpy(),
        "funding_bp": baseline_info.funding_bp.to_numpy()})
    regime_context(market, regimes, baseline_daily).to_csv(
        out / "regime_context_by_month.csv")

    # Consistency: the replayed E baseline must reproduce the prior run exactly.
    prior = pd.read_parquet(PRIOR_E / "daily_2026Q1Q3.parquet")
    prior_net = prior[prior.model == "static_sharpe_selection"].set_index("date").standalone_net_bp
    merged = baseline_info.net_bp.to_frame("new").join(prior_net.rename("old"), how="inner")
    max_abs_diff = float((merged.new - merged.old).abs().max())
    assert max_abs_diff <= 1e-8, f"E replay mismatch {max_abs_diff}"

    ic_series = ml_rolling._ic_series(market, prediction, TEST_START, TEST_END)
    scales, flags = build_guard_scales(account.days, regimes, ic_series)
    flag_table = pd.DataFrame({"date": account.days,
                               **{name: values for name, values in flags.items()}})
    flag_table.to_csv(out / "guard_flags.csv", index=False)
    results, daily = evaluate_guards(market, prediction, scales)
    results.to_csv(out / "guard_results.csv", index=False)
    daily.to_parquet(out / "guard_daily_2026Q1Q3.parquet", index=False)

    runner.dump(out / "analysis_summary.json", {
        "scope": "regime-break diagnosis and fixed-family guard evaluation on 2026 Q1-Q3",
        "baseline_replay_max_abs_diff": max_abs_diff,
        "guards": list(scales),
        "elapsed_seconds": time.perf_counter() - started,
        "prereg_sha256": runner.digest(out / "prereg.json")})
    print(f"guard evaluation done in {time.perf_counter() - started:.1f}s "
          f"replay_diff={max_abs_diff:.2e}", flush=True)
    return results


# --------------------------------------------------------------------- report
def write_report(out=RUN):
    out = Path(out)
    results = pd.read_csv(out / "guard_results.csv")
    diagnosis = pd.read_csv(out / "rolling_ic_2026Q1Q3.csv")
    features = pd.read_csv(out / "feature_ic_shift_2026.csv")
    context = pd.read_csv(out / "regime_context_by_month.csv")
    summary = runner.load(out / "analysis_summary.json")
    baseline = results[results.guard == "baseline"].iloc[0]
    ordered = results.copy()
    for column in ordered.columns[1:]:
        ordered[column] = ordered[column].map(lambda value: f"{value:.3f}")
    first_bad = diagnosis.loc[diagnosis.below_zero.fillna(False), "date"]
    first_bad = pd.Timestamp(first_bad.iloc[0]).date() if len(first_bad) else "n/a"
    flip_count = int(features.sign_flip.sum())
    decayed = features[features.abs_ic_decay_pct >= 50]
    lines = [
        "# 2026 年 5 月因子失效诊断与降杠杆 guard 评估（E 方案）", "",
        "**边界声明：2026 Q1–Q3 对本机制评估已是暴露开发窗。guard 族与参数为先验固定"
        "（未在 2026 结果上做阈值搜索），但本报告不是验证性测试；任何被采纳的 guard "
        "必须在未来的未触碰窗口重新验证。**", "",
        "## 诊断：何时、如何失效", "",
        f"- 滚动 20 日 rank IC 首次持续转负：**{first_bad}** 前后（详见 "
        "`rolling_ic_2026Q1Q3.csv`）。",
        f"- 特征结构：31 个特征中 **{flip_count}** 个在 2026-05 前后 IC 符号翻转；"
        f"**{len(decayed)}** 个特征 |IC| 衰减 ≥50%（最严重的见下表）。",
        "- 5–6 月的亏损以价格项为主（`regime_context_by_month.csv`：6 月净 −50 bp/日中"
        "价格项 −47 bp/日左右），不是融资或成本异常。", "",
        "### IC 恶化最严重的特征（2026-01~04 → 2026-05~09）", "",
        features.head(10)[["feature", "ic_before", "ic_after", "ic_delta",
                           "abs_ic_decay_pct"]].to_markdown(index=False), "",
        "### 逐月 regime 与盈亏背景", "",
        context.to_markdown(index=False), "",
        "## Guard 评估（全部族成员，全成本账户）", "",
        ordered.to_markdown(index=False), "",
        f"- 基线（不降杠杆）：净 {baseline.net_bp:.3f} bp/日、Sharpe {baseline.sharpe:.3f}、"
        f"回撤 {baseline.max_drawdown_pct:.2f}%、最差月 {baseline.worst_month_net_bp:.2f} bp/日"
        f"（6 月 {baseline.jun_net_bp:.2f}，9 月 {baseline.sep_net_bp:.2f}）。", "",
        "## 结论", "",
        "- 诊断结论按上表数据陈述；guard 是否有效以“最差月/回撤是否改善且不过度牺牲"
        "正常月份”为准，不以全窗口均值为准。",
        f"- E 基线重放与先前 2026 评估逐日一致（max_abs_diff = "
        f"{summary['baseline_replay_max_abs_diff']:.1e}）。", "",
        "## 文件", "",
        "- `guard_results.csv` / `guard_daily_2026Q1Q3.parquet`：各 guard 指标与逐日序列。",
        "- `rolling_ic_2026Q1Q3.csv`：逐日 IC 与 20 日滚动 IC。",
        "- `feature_ic_shift_2026.csv`：31 个特征的前后 IC 对比。",
        "- `regime_context_by_month.csv`：逐月波动/trend/hivol 覆盖与盈亏分解。",
        "- `guard_flags.csv`：各 guard 的逐日触发记录（可审计因果性）。",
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
        print("prereg", args.out / "prereg.json", design["data"], flush=True)
    elif args.stage == "run":
        run_experiment(args.out)
    else:
        write_report(args.out)


if __name__ == "__main__":
    main()
