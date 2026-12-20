"""Forward deployment test of scheme E (static_sharpe_selection) on 2026 Q1-Q3.

Scheme E was selected as the best of six monthly nested variants using only the
2024-2025 development window (run ``dfq_ml_objective_monthly_2024_2025_2026_12_16``).
Its full protocol is frozen: static training window 2024-01-01 .. test month - 6
days, first-half three-block feature stability selection, second-half three
forward folds with an eight-day embargo, model selection by the gated penalised
Sharpe rule, four fixed shallow GBDT configurations, date-equal plus causal
regime weights.

This module deploys that frozen protocol month by month over 2026 Q1-Q3: each
2026 month is predicted by a model fitted strictly before that month.  Inner
feature/config selection uses only data inside each training window (past
relative to the scored month) — that is the pre-registered deployment behaviour,
not outcome-based tuning on 2026.  No 2026 result is used to change the protocol,
the weights, the grid or the selection rule.

Outputs: absolute 2026 Q1-Q3 full-cost metrics for E, same-window decay versus
E's own 2025 Q1-Q3 development performance (with explicit >=50% flags), and
paired daily comparisons against the frozen reference models of the earlier
2026 GBDT evaluation.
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
    joint_head,
    ml_nested,
    ml_nested_2026_eval,
    ml_objective_monthly,
    ml_rolling,
    net_eval,
    source_panels,
    source_v4,
)
from Reinforcement_Learning.dfq_robustness import common
from Reinforcement_Learning.pool import normalize

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_ml_objective_monthly_2026_eval_2026_12_17"
PRIOR_E = ml_objective_monthly.RUN
PRIOR_2026 = ml_nested_2026_eval.RUN
START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2026-09-30")
MODEL_NAME = "static_sharpe_selection"
MODEL_ORDER = (MODEL_NAME,)


def outer_months_2026():
    rows = []
    for month in range(1, 10):
        start = pd.Timestamp(year=2026, month=month, day=1)
        end = start + pd.offsets.MonthEnd(0)
        rows.append({"month": f"2026-{month:02d}", "test_start": start, "test_end": end})
    return rows


def train_bounds(test_start):
    """Frozen scheme-E static window: all history since 2024-01-01, purged."""
    return START, pd.Timestamp(test_start) - pd.Timedelta(days=ml_nested.PURGE_DAYS)


def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    if path.exists():
        return runner.load(path)
    files = joint.code_hashes()
    for name in ("ml_objective_monthly_2026_eval.py", "ml_objective_monthly.py",
                 "ml_nested.py", "ml_rolling.py", "ceiling.py", "source_panels.py",
                 "source_v4.py"):
        file = Path(__file__).resolve().parent / name
        files[str(file.relative_to(ROOT))] = runner.digest(file)
    design = {
        "registered_on": "2026-12-17",
        "scope": "user-requested forward deployment test of scheme E on 2026 Q1-Q3; "
                 "E's protocol was frozen on the 2024-2025 development window "
                 "(dfq_ml_objective_monthly_2024_2025_2026_12_16) and is replayed "
                 "without modification; no 2026 outcome changes the protocol, "
                 "weights, grid or selection rule",
        "data": {"role": "test", "start": str(TEST_START.date()), "end": str(TEST_END.date()),
                 "snapshot": "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15/inputs/ext_v2_test.h5",
                 "snapshot_sha256": runner.digest(source_panels.INPUTS / "ext_v2_test.h5")},
        "outer": {"months": [row["month"] for row in outer_months_2026()],
                  "purge_days": ml_nested.PURGE_DAYS,
                  "window": "static: 2024-01-01 .. test month - 6 days",
                  "note": "each scored month uses only data strictly before it; inner "
                          "selection inside each training window is deployment behaviour"},
        "protocol": {
            "inherited_from": "Reinforcement_Learning/runs/dfq_ml_objective_monthly_2024_2025_2026_12_16/prereg.json",
            "feature_selection": "ml_nested.feature_stability on the first half of each window",
            "tuning": "three forward folds, eight-day embargo, gated penalised Sharpe "
                      "(ml_objective_monthly.tune_variant, variant='sharpe')",
            "grid": list(ml_nested.SHALLOW_GRID),
            "weights": "date-equal + causal regime (ml_nested.training_weights); "
                       "tail weighting disabled (E uses the pointwise objective)",
            "training_objective": "weighted pointwise MSE on 5-day rank labels",
        },
        "evaluation": {
            "rank_ic": "daily cross-sectional Spearman; at least eight valid names",
            "accounts": "5-day full-cost standalone and paired A2 overlay",
            "intervals": "10-day circular block bootstrap, 4000 draws, nominal 90%",
            "decay_rule": "retention = 2026Q1Q3 / 2025Q1Q3 on the same metrics; "
                          ">=50% decay flags are descriptive thresholds",
            "references": ["E on 2025Q1-Q3 (development window)",
                           "nested_gbdt_shallow (frozen annual nested, prior 2026 eval)",
                           "legacy_static_gbdt (prior 2026 eval)"]},
        "code": files,
    }
    runner.dump(path, design)
    return design


# --------------------------------------------------------------------- fit
def fit_predictions(panel, regimes):
    predictions = {MODEL_NAME: np.full((panel.T, panel.N), np.nan, dtype=float)}
    fits, cv_tables, feature_tables = [], [], []
    for entry in outer_months_2026():
        month, test_start, test_end = entry["month"], entry["test_start"], entry["test_end"]
        train_start, train_end = train_bounds(test_start)
        train_dates = panel.dates[(panel.dates >= train_start) & (panel.dates <= train_end)]
        test_dates = panel.dates[(panel.dates >= test_start) & (panel.dates <= test_end)]
        test_indices = np.where(panel.dates.isin(test_dates))[0]
        selection_dates, _ = ml_nested.inner_folds(train_dates)
        features, stability = ml_nested.feature_stability(panel, selection_dates)
        stability["month"] = month
        feature_tables.append(stability)
        feature_names = [panel.names[index] for index in features]
        best, table = ml_objective_monthly.tune_variant(panel, train_dates, features, regimes,
                                                        "sharpe", month, "static")
        cv_tables.append(table)
        _, prediction, info = ml_objective_monthly.fit_variant(
            panel, train_dates, test_dates, features, best, regimes, tail=False)
        predictions[MODEL_NAME][test_indices] = prediction[test_indices]
        best_row = table[table.config == best["name"]].iloc[0]
        fits.append({"month": month, "model": MODEL_NAME, "config": best["name"],
                     "feature_count": len(features), "features": ",".join(feature_names),
                     "train_start": str(train_start.date()), "train_end": str(train_end.date()),
                     **best_row.drop(["month", "scheme", "variant", "config"]).to_dict(),
                     **info})
        print(f"{month}: train={len(train_dates)}d features={len(features)} "
              f"{best['name']} score={best_row.score:.4f} gate={bool(best_row.gate_passed)}",
              flush=True)
    return predictions, fits, cv_tables, feature_tables


# --------------------------------------------------------------------- evaluation
def evaluate(market, panel, predictions, base_scores, magnitude):
    account = common.Account(market, TEST_START, TEST_END)
    base_book = account.run(account.targets(base_scores))
    base_ic = ml_rolling._ic_series(market, base_scores.to_numpy(dtype=float),
                                    TEST_START, TEST_END)
    rows, daily_frames, ic_frames = [], [], []
    eligible = market.eligible.to_numpy()
    for name in MODEL_ORDER:
        prediction = predictions[name]
        raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                           index=market.open.index, columns=market.open.columns)
        standalone = account.run(account.targets(raw))
        normed = normalize(prediction, eligible, fill=True)
        combined = normalize(base_scores.to_numpy(dtype=float) + magnitude * normed,
                             eligible, fill=True)
        overlay = account.run(account.targets(pd.DataFrame(
            combined, index=market.open.index, columns=market.open.columns)))
        diff = overlay.net_bp - base_book.net_bp
        ic = ml_rolling._ic_series(market, prediction, TEST_START, TEST_END)
        ic_stats = joint_head.block_stats(ic)
        net_stats = joint_head.block_stats(standalone.net_bp)
        diff_stats = joint_head.block_stats(diff)
        monthly = standalone.net_bp.groupby(standalone.net_bp.index.to_period("M")).mean()
        std = standalone.net_bp.std(ddof=1)
        rows.append({
            "model": name, "rank_ic": ic_stats["mean"], "ic_low90": ic_stats["low90"],
            "ic_high90": ic_stats["high90"], "ic_t": ic_stats["t"], "ic_days": ic_stats["days"],
            "standalone_net_bp": net_stats["mean"], "standalone_low90": net_stats["low90"],
            "standalone_high90": net_stats["high90"], "standalone_t": net_stats["t"],
            "total_return_pct": float((np.prod(1 + standalone.net_bp / 1e4) - 1) * 100),
            "sharpe": float(np.sqrt(365) * standalone.net_bp.mean() / std) if std > 0 else np.nan,
            "max_drawdown_pct": ml_nested._drawdown(standalone.net_bp) * 100,
            "turnover": float(standalone.turnover.mean()),
            "price_bp": float(standalone.price_pnl_bp.mean()),
            "funding_bp": float(standalone.funding_bp.mean()),
            "fee_bp": float(standalone.fee_bp.mean()),
            "slip_bp": float(standalone.slip_bp.mean()),
            "positive_months": int((monthly > 0).sum()), "months": len(monthly),
            "worst_month_net_bp": float(monthly.min()),
            "overlay_net_bp": diff_stats["mean"], "overlay_low90": diff_stats["low90"],
            "overlay_high90": diff_stats["high90"], "overlay_t": diff_stats["t"]})
        daily_frames.append(pd.DataFrame({
            "date": standalone.index, "model": name, "standalone_net_bp": standalone.net_bp.to_numpy(),
            "price_bp": standalone.price_pnl_bp.to_numpy(), "funding_bp": standalone.funding_bp.to_numpy(),
            "fee_bp": standalone.fee_bp.to_numpy(), "slip_bp": standalone.slip_bp.to_numpy(),
            "turnover": standalone.turnover.to_numpy(), "overlay_net_bp": overlay.net_bp.to_numpy(),
            "overlay_diff_bp": diff.to_numpy(), "base_net_bp": base_book.net_bp.to_numpy()}))
        ic_frames.append(pd.DataFrame({"date": ic.index, "model": name, "ic": ic.to_numpy(),
                                       "base_ic": base_ic.reindex(ic.index).to_numpy()}))
    return pd.DataFrame(rows), pd.concat(daily_frames, ignore_index=True), pd.concat(
        ic_frames, ignore_index=True)


def monthly_results(daily, daily_ic):
    rows = []
    for (model, month), frame in daily.groupby(["model", daily.date.dt.to_period("M")]):
        ic = daily_ic[(daily_ic.model == model) & (daily_ic.date.dt.to_period("M") == month)].ic
        std = frame.standalone_net_bp.std(ddof=1)
        rows.append({"model": model, "month": str(month), "rank_ic": float(ic.mean()),
                     "standalone_net_bp": float(frame.standalone_net_bp.mean()),
                     "overlay_net_bp": float(frame.overlay_diff_bp.mean()),
                     "turnover": float(frame.turnover.mean()),
                     "sharpe": float(np.sqrt(365) * frame.standalone_net_bp.mean() / std)
                     if std > 0 else np.nan})
    return pd.DataFrame(rows)


def decay_vs_development(out=RUN):
    """Same-window decay: E on 2025 Q1-Q3 (development) vs E on 2026 Q1-Q3."""
    before = ml_nested_2026_eval.period_metrics(
        pd.read_parquet(PRIOR_E / "daily_2025.parquet"),
        pd.read_parquet(PRIOR_E / "daily_ic_2025.parquet"),
        "2025-01-01", "2025-09-30", "y2025q13")
    before = before[before.model == MODEL_NAME]
    after = ml_nested_2026_eval.period_metrics(
        pd.read_parquet(out / "daily_2026Q1Q3.parquet"),
        pd.read_parquet(out / "daily_ic_2026Q1Q3.parquet"),
        TEST_START, TEST_END, "y2026q13")
    frame = before.merge(after, on="model", validate="one_to_one")
    for metric in ("rank_ic", "net_bp", "sharpe"):
        frame[f"{metric}_retention_pct"] = np.where(
            frame[f"y2025q13_{metric}"] > 0,
            frame[f"y2026q13_{metric}"] / frame[f"y2025q13_{metric}"] * 100, np.nan)
        frame[f"{metric}_decay_pct"] = 100.0 - frame[f"{metric}_retention_pct"]
        frame[f"{metric}_decay_ge50"] = frame[f"{metric}_decay_pct"] >= 50.0
    return frame


def paired_vs_references(daily, daily_ic, references=("nested_gbdt_shallow",
                                                      "legacy_static_gbdt")):
    prior_daily = pd.read_parquet(PRIOR_2026 / "daily_2026Q1Q3.parquet")
    prior_ic = pd.read_parquet(PRIOR_2026 / "daily_ic_2026Q1Q3.parquet")
    rows = []
    for reference in references:
        base = prior_daily[prior_daily.model == reference][
            ["date", "standalone_net_bp", "overlay_diff_bp", "turnover", "fee_bp", "slip_bp"]]
        base_ic = prior_ic[prior_ic.model == reference][["date", "ic"]]
        current = daily[daily.model == MODEL_NAME]
        merged = current.merge(base, on="date", suffixes=("", "_ref"), validate="one_to_one")
        net_stats = joint_head.block_stats(merged.standalone_net_bp - merged.standalone_net_bp_ref)
        overlay_stats = joint_head.block_stats(merged.overlay_diff_bp - merged.overlay_diff_bp_ref)
        left_ic = daily_ic[daily_ic.model == MODEL_NAME][["date", "ic"]]
        pair = left_ic.merge(base_ic, on="date", suffixes=("", "_ref"),
                             validate="one_to_one").dropna()
        ic_stats = joint_head.block_stats(pair.ic - pair.ic_ref)
        rows.append({"reference": reference, "model": MODEL_NAME,
                     "delta_rank_ic": ic_stats["mean"], "delta_ic_low90": ic_stats["low90"],
                     "delta_ic_high90": ic_stats["high90"],
                     "delta_net_bp": net_stats["mean"], "delta_net_low90": net_stats["low90"],
                     "delta_net_high90": net_stats["high90"],
                     "delta_overlay_bp": overlay_stats["mean"],
                     "delta_overlay_low90": overlay_stats["low90"],
                     "delta_overlay_high90": overlay_stats["high90"],
                     "delta_turnover": float((merged.turnover - merged.turnover_ref).mean()),
                     "delta_fee_slip_bp": float(((merged.fee_bp + merged.slip_bp)
                                                 - (merged.fee_bp_ref + merged.slip_bp_ref)).mean())})
    return pd.DataFrame(rows)


def run(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    registration(out)
    started = time.perf_counter()
    market = source_panels.data_market("test")
    if market.open.index.max() < TEST_END or market.labels.index.max() < TEST_END:
        raise RuntimeError("test snapshot does not cover 2026 Q1-Q3")
    panel = ceiling.PanelData(market)
    regimes = ml_nested.causal_regimes(market.open)
    shortlist = runner.load(source_panels.RUN / "shortlist.json")
    base = shortlist["base"]
    magnitude = float((shortlist.get("magnitude") or net_eval.magnitude_stats(base))["new"])
    base_scores = source_v4.base_scores(market, base)
    predictions, fits, cv_tables, feature_tables = fit_predictions(panel, regimes)
    result, daily, daily_ic = evaluate(market, panel, predictions, base_scores, magnitude)
    result.to_csv(out / "results_2026Q1Q3.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fits_2026Q1Q3.csv", index=False)
    pd.concat(cv_tables, ignore_index=True).to_csv(out / "inner_cv_scores.csv", index=False)
    pd.concat(feature_tables, ignore_index=True).to_csv(out / "feature_stability.csv", index=False)
    daily.to_parquet(out / "daily_2026Q1Q3.parquet", index=False)
    daily_ic.to_parquet(out / "daily_ic_2026Q1Q3.parquet", index=False)
    monthly_results(daily, daily_ic).to_csv(out / "monthly_2026Q1Q3.csv", index=False)
    decay = decay_vs_development(out)
    decay.to_csv(out / "decay_vs_development.csv", index=False)
    paired_vs_references(daily, daily_ic).to_csv(out / "paired_vs_references.csv", index=False)
    runner.dump(out / "analysis_summary.json", {
        "scope": "forward deployment of frozen scheme E on 2026 Q1-Q3",
        "market_min": str(market.open.index.min().date()),
        "market_max_loaded": str(market.open.index.max().date()),
        "market_max_used_for_scoring": str(TEST_END.date()),
        "prior_e_run": str(PRIOR_E.relative_to(ROOT)),
        "prior_2026_eval": str(PRIOR_2026.relative_to(ROOT)),
        "elapsed_seconds": time.perf_counter() - started,
        "prereg_sha256": runner.digest(out / "prereg.json")})
    print(f"scheme-E 2026 deployment test done in {time.perf_counter() - started:.1f}s",
          flush=True)
    return result, decay


# --------------------------------------------------------------------- report
def write_report(out=RUN):
    out = Path(out)
    result = pd.read_csv(out / "results_2026Q1Q3.csv").iloc[0]
    decay = pd.read_csv(out / "decay_vs_development.csv").iloc[0]
    paired = pd.read_csv(out / "paired_vs_references.csv")
    monthly = pd.read_csv(out / "monthly_2026Q1Q3.csv")
    summary = runner.load(out / "analysis_summary.json")
    paired_table = paired.copy()
    for column in paired_table.columns:
        if column not in ("reference", "model"):
            paired_table[column] = paired_table[column].map(lambda value: f"{value:.3f}")
    monthly_table = monthly[["month", "rank_ic", "standalone_net_bp", "sharpe", "turnover"]].copy()
    for column in monthly_table.columns[1:]:
        monthly_table[column] = monthly_table[column].map(lambda value: f"{value:.3f}")
    lines = [
        "# E 方案（static_sharpe_selection）2026 Q1–Q3 前向部署测试", "",
        "**E 的全部选择依据来自 2024–2025 开发窗（A–F 月度嵌套实验），本测试原样重放其冻结协议：**"
        "static 长窗（2024-01-01 → 测试月前 6 天）逐月重训、前三块特征稳定性筛选、后三折 8 天隔离"
        "前向调参、门控扣成本 Sharpe 选择、4 个浅 GBDT 固定配置。每个 2026 测试月只用其之前的数据。"
        "2026 结果不改变协议的任何部分。", "",
        "## 50% 衰减判定（同窗口：E 的 2025 Q1–Q3 开发表现 → 2026 Q1–Q3）", "",
        f"- Rank IC：{decay.y2025q13_rank_ic:.4f} → {decay.y2026q13_rank_ic:.4f}，"
        f"衰减 {decay.rank_ic_decay_pct:.1f}%（≥50%：**{'是' if decay.rank_ic_decay_ge50 else '否'}**）。",
        f"- 全成本净收益：{decay.y2025q13_net_bp:.3f} → {decay.y2026q13_net_bp:.3f} bp/日，"
        f"衰减 {decay.net_bp_decay_pct:.1f}%（≥50%：**{'是' if decay.net_bp_decay_ge50 else '否'}**）。",
        f"- Sharpe：{decay.y2025q13_sharpe:.3f} → {decay.y2026q13_sharpe:.3f}，"
        f"衰减 {decay.sharpe_decay_pct:.1f}%（≥50%：**{'是' if decay.sharpe_decay_ge50 else '否'}**）。", "",
        "## 2026 Q1–Q3 绝对绩效（全成本单式 + A2 叠加）", "",
        f"- Rank IC **{result.rank_ic:.4f}**（90% CI [{result.ic_low90:.4f}, {result.ic_high90:.4f}]），"
        f"IC>0 天数占比与 t={result.ic_t:.2f} 见 results CSV。",
        f"- 净收益 **{result.standalone_net_bp:.3f} bp/日**，总收益 {result.total_return_pct:.2f}%，"
        f"Sharpe **{result.sharpe:.3f}**，最大回撤 {result.max_drawdown_pct:.2f}%，"
        f"换手 {result.turnover:.3f}。",
        f"- 月度：{result.positive_months}/{int(result.months)} 个月为正，最差月 {result.worst_month_net_bp:.3f} bp/日。",
        f"- A2 叠加增量 {result.overlay_net_bp:.3f} bp/日"
        f"（90% CI [{result.overlay_low90:.3f}, {result.overlay_high90:.3f}]）。", "",
        "## 逐月表现", "", monthly_table.to_markdown(index=False), "",
        "## 相对冻结参照的逐日配对差（同 2026 Q1–Q3 窗口）", "", paired_table.to_markdown(index=False), "",
        "参照来自上一轮 2026 GBDT 评估：`nested_gbdt_shallow`（年度嵌套浅 GBDT 冻结），"
        "`legacy_static_gbdt`（原 static 冻结）。", "",
        "## 时间与泄漏检查", "",
        "- 每个训练窗结束于测试月开始前 6 天；内层调参折间 embargo 8 天；特征筛选只用各窗前半段。",
        "- 内层选择是该协议既定的逐月部署行为，不使用任何测试月之后的数据。",
        f"- 加载数据窗：{summary['market_min']} → {summary['market_max_loaded']}；"
        f"评分截止：{summary['market_max_used_for_scoring']}。", "",
        "## 文件", "",
        "- `results_2026Q1Q3.csv`：全窗口指标；`monthly_2026Q1Q3.csv`：逐月。",
        "- `decay_vs_development.csv`：同窗口 2025→2026 衰减与 ≥50% 判定。",
        "- `paired_vs_references.csv`：相对冻结参照的逐日配对差。",
        "- `inner_cv_scores.csv` / `feature_stability.csv` / `fits_2026Q1Q3.csv`：逐月调参、特征与训练记录。",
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
        run(args.out)
    else:
        write_report(args.out)


if __name__ == "__main__":
    main()
