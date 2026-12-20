"""Frozen GBDT-family forward evaluation on 2026 Q1-Q3.

The models are the ten GBDT variants compared by ``ml_nested.py`` on 2024-2025.
No 2026 result is used for feature selection, hyperparameter selection or
blending.  Static models stay frozen through 2025-12-26.  Extending/rolling
models retain their pre-registered deployment behaviour and are refitted only on
quarters before the quarter being scored.

The output compares the same 2025 Q1-Q3 window with 2026 Q1-Q3 and reports IC,
full-cost net bp/day and Sharpe retention/decay, including explicit >=50%
flags.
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
    ml_rolling,
    net_eval,
    source_panels,
    source_v4,
)
from Reinforcement_Learning.dfq_robustness import common
from Reinforcement_Learning.pool import normalize

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_ml_nested_2026_eval_2026_12_16"
PRIOR_2025 = ml_nested.RUN
PRIOR_ROLLING = ml_nested.PRIOR
START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2026-09-30")
STATIC_TRAIN_END = pd.Timestamp("2025-12-26")
MODEL_ORDER = (
    "legacy_static_gbdt", "baseline_gbdt_extending",
    "nested_gbdt_current", "nested_gbdt_shallow", "nested_gbdt_shallow_bag5",
    "rolling_gbdt_current", "rolling_gbdt_shallow", "rolling_gbdt_shallow_bag5",
    "blend_gbdt_shallow", "blend_gbdt_shallow_bag5",
)


def quarters_2026():
    rows = []
    for quarter in (1, 2, 3):
        start = pd.Timestamp(year=2026, month=3 * (quarter - 1) + 1, day=1)
        end = start + pd.offsets.QuarterEnd(0)
        rows.append({"quarter": f"2026Q{quarter}", "test_start": start, "test_end": end})
    return rows


def train_bounds(test_start, scheme):
    if scheme == "static":
        return START, STATIC_TRAIN_END
    if scheme == "extending":
        return START, pd.Timestamp(test_start) - pd.Timedelta(days=ml_nested.PURGE_DAYS)
    if scheme == "rolling":
        return (pd.Timestamp(test_start) - pd.DateOffset(years=1),
                pd.Timestamp(test_start) - pd.Timedelta(days=ml_nested.PURGE_DAYS))
    raise ValueError(scheme)


def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    if path.exists():
        return runner.load(path)
    files = joint.code_hashes()
    for name in ("ml_nested_2026_eval.py", "ml_nested.py", "ml_rolling.py", "ceiling.py",
                 "source_panels.py", "source_v4.py"):
        file = Path(__file__).resolve().parent / name
        files[str(file.relative_to(ROOT))] = runner.digest(file)
    design = {
        "registered_on": "2026-12-16",
        "scope": "requested historical 2026 Q1-Q3 evaluation of ten frozen GBDT variants; "
                 "2026 is not used for feature/hyperparameter/blend selection",
        "comparison_windows": {"before": ["2025-01-01", "2025-09-30"],
                               "after": ["2026-01-01", "2026-09-30"]},
        "data": {"role": "test", "start": str(TEST_START.date()), "end": str(TEST_END.date()),
                 "snapshot": "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15/inputs/ext_v2_test.h5",
                 "snapshot_sha256": runner.digest(source_panels.INPUTS / "ext_v2_test.h5")},
        "models": list(MODEL_ORDER),
        "training_rule": {
            "legacy_static": "2024-01-01..2025-12-26, one frozen fit",
            "extending": "quarterly expanding fit, current GBDT, all 31 features, no sample weights",
            "nested_static": "2024-01-01..2025-12-26, nested feature/config selection inside that window",
            "rolling": "trailing one calendar year, nested feature/config selection inside the prior window",
            "blend": "fixed 50/50 static/rolling average",
        },
        "decay_rule": "retention = after / before; decay = (1 - retention) * 100; "
                      ">=50 flags are descriptive thresholds, not confirmatory gates",
        "evaluation": {"rank_ic": "daily cross-sectional Spearman",
                       "account": "5-day full-cost standalone and paired A2 overlay",
                       "intervals": "10-day circular block bootstrap, nominal 90%",
                       "multiplicity": "ten descriptive model comparisons, no family-wise correction"},
        "code": files,
    }
    runner.dump(path, design)
    return design


def _assign(prediction, panel, model_prediction, dates):
    indices = np.where(panel.dates.isin(dates))[0]
    prediction[indices] = model_prediction[indices]
    return prediction


def fit_nested_models(panel, regimes, train_dates, prediction_dates, prefix):
    selection_dates, _ = ml_nested.inner_folds(train_dates)
    features, stability = ml_nested.feature_stability(panel, selection_dates)
    feature_names = [panel.names[index] for index in features]
    families = {
        "current": ("gbdt", ({"name": "current80", **ml_nested.CURRENT_GBDT},)),
        "shallow": ("gbdt", ml_nested.SHALLOW_GRID),
    }
    predictions, fits, scores = {}, [], []
    chosen = {}
    for short, (family, grid) in families.items():
        name = f"{prefix}_gbdt_{short}"
        best, table = ml_nested.tune_family(panel, train_dates, selection_dates, features,
                                            family, grid, regimes, "2026Q1Q3", prefix)
        scores.append(table)
        model, prediction, info = ml_nested.fit_predict(panel, train_dates, prediction_dates,
                                                        features, family, best, regimes,
                                                        weighted=True)
        predictions[name] = prediction
        chosen[short] = (best, features)
        row = table.iloc[0]
        fits.append({"model": name, "family": family, "config": best["name"],
                     "feature_count": len(features), "features": ",".join(feature_names),
                     **row.drop(["outer", "scheme", "family", "config"]).to_dict(), **info})
    best, features = chosen["shallow"]
    bag_predictions = []
    for offset in range(ml_nested.BAG_OFFSETS):
        _, prediction, info = ml_nested.fit_predict(panel, train_dates, prediction_dates,
                                                    features, "gbdt", best, regimes,
                                                    weighted=True,
                                                    stride=ml_nested.BAG_OFFSETS, offset=offset)
        bag_predictions.append(prediction)
        fits.append({"model": f"{prefix}_gbdt_shallow_bag5_offset{offset}", "family": "gbdt",
                     "config": best["name"], "feature_count": len(features),
                     "features": ",".join(feature_names), "inner_oof_ic": np.nan, **info})
    predictions[f"{prefix}_gbdt_shallow_bag5"] = ml_nested._average(bag_predictions)
    stability["training_model"] = prefix
    return predictions, fits, scores, stability


def fit_predictions(market, panel, regimes):
    predictions = {name: np.full((panel.T, panel.N), np.nan, dtype=float) for name in MODEL_ORDER}
    all_test_dates = panel.dates[(panel.dates >= TEST_START) & (panel.dates <= TEST_END)]
    fits, cv_tables, stability_tables = [], [], []
    all_features = list(range(len(panel.names)))

    legacy_train = panel.dates[(panel.dates >= START) & (panel.dates <= STATIC_TRAIN_END)]
    _, legacy_prediction, info = ml_nested.fit_predict(panel, legacy_train, all_test_dates,
                                                       all_features, "gbdt",
                                                       ml_nested.CURRENT_GBDT, regimes,
                                                       weighted=False)
    predictions["legacy_static_gbdt"] = legacy_prediction
    fits.append({"model": "legacy_static_gbdt", "family": "gbdt", "config": "current80",
                 "feature_count": len(all_features), "features": ",".join(panel.names),
                 "inner_oof_ic": np.nan, **info})

    for entry in quarters_2026():
        test_start, test_end = entry["test_start"], entry["test_end"]
        test_dates = panel.dates[(panel.dates >= test_start) & (panel.dates <= test_end)]

        # Original expanding-current-GBDT reference, preserved quarter by quarter.
        start, end = train_bounds(test_start, "extending")
        train_dates = panel.dates[(panel.dates >= start) & (panel.dates <= end)]
        _, prediction, info = ml_nested.fit_predict(panel, train_dates, test_dates,
                                                    all_features, "gbdt",
                                                    ml_nested.CURRENT_GBDT, regimes,
                                                    weighted=False)
        _assign(predictions["baseline_gbdt_extending"], panel, prediction, test_dates)
        fits.append({"model": "baseline_gbdt_extending", "quarter": entry["quarter"],
                     "family": "gbdt", "config": "current80", "feature_count": len(all_features),
                     "features": ",".join(panel.names), "inner_oof_ic": np.nan, **info})

        # Rolling protocol: each quarter is fit on the prior trailing year only.
        start, end = train_bounds(test_start, "rolling")
        rolling_train = panel.dates[(panel.dates >= start) & (panel.dates <= end)]
        rolling_predictions, rolling_fits, rolling_scores, stability = fit_nested_models(
            panel, regimes, rolling_train, test_dates, "rolling")
        cv_tables.extend(rolling_scores)
        stability_tables.append(stability)
        for name, prediction in rolling_predictions.items():
            _assign(predictions[name], panel, prediction, test_dates)
        fits.extend({**row, "quarter": entry["quarter"]} for row in rolling_fits)

    # Frozen nested-static models use only 2024-2025 and predict every test quarter.
    static_start, static_end = train_bounds(TEST_START, "static")
    static_train = panel.dates[(panel.dates >= static_start) & (panel.dates <= static_end)]
    static_predictions, static_fits, static_scores, stability = fit_nested_models(
        panel, regimes, static_train, all_test_dates, "nested")
    cv_tables.extend(static_scores)
    stability_tables.append(stability)
    for name, prediction in static_predictions.items():
        predictions[name] = prediction
    fits.extend(static_fits)

    for short, static_name, rolling_name in (
        ("gbdt_shallow", "nested_gbdt_shallow", "rolling_gbdt_shallow"),
        ("gbdt_shallow_bag5", "nested_gbdt_shallow_bag5", "rolling_gbdt_shallow_bag5"),
    ):
        predictions[f"blend_{short}"] = ml_nested._average([
            predictions[static_name], predictions[rolling_name]])
    return predictions, fits, cv_tables, stability_tables


# --------------------------------------------------------------------- evaluation
def _drawdown(net_bp):
    nav = np.r_[1.0, np.cumprod(1.0 + np.asarray(net_bp, dtype=float) / 1e4)]
    return float((nav / np.maximum.accumulate(nav) - 1.0).min()) if len(nav) > 1 else np.nan


def evaluate(market, panel, predictions, base_scores, magnitude):
    account = common.Account(market, TEST_START, TEST_END)
    base_book = account.run(account.targets(base_scores))
    base_ic = ml_rolling._ic_series(market, base_scores.to_numpy(dtype=float), TEST_START, TEST_END)
    rows, daily_frames, ic_frames = [], [], []
    eligible = market.eligible.to_numpy()
    for name in MODEL_ORDER:
        prediction = predictions[name]
        raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                           index=market.open.index, columns=market.open.columns)
        standalone = account.run(account.targets(raw))
        normed = normalize(prediction, eligible, fill=True)
        combined = normalize(base_scores.to_numpy(dtype=float) + magnitude * normed, eligible, fill=True)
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
            "max_drawdown_pct": _drawdown(standalone.net_bp) * 100,
            "price_bp": float(standalone.price_pnl_bp.mean()),
            "funding_bp": float(standalone.funding_bp.mean()),
            "fee_bp": float(standalone.fee_bp.mean()), "slip_bp": float(standalone.slip_bp.mean()),
            "turnover": float(standalone.turnover.mean()),
            "positive_months": int((monthly > 0).sum()), "months": len(monthly),
            "worst_month_net_bp": float(monthly.min()),
            "overlay_net_bp": diff_stats["mean"], "overlay_low90": diff_stats["low90"],
            "overlay_high90": diff_stats["high90"], "overlay_t": diff_stats["t"],
        })
        daily_frames.append(pd.DataFrame({
            "date": standalone.index, "model": name, "standalone_net_bp": standalone.net_bp.to_numpy(),
            "price_bp": standalone.price_pnl_bp.to_numpy(), "funding_bp": standalone.funding_bp.to_numpy(),
            "fee_bp": standalone.fee_bp.to_numpy(), "slip_bp": standalone.slip_bp.to_numpy(),
            "turnover": standalone.turnover.to_numpy(), "overlay_net_bp": overlay.net_bp.to_numpy(),
            "overlay_diff_bp": diff.to_numpy(), "base_net_bp": base_book.net_bp.to_numpy(),
        }))
        ic_frames.append(pd.DataFrame({"date": ic.index, "model": name, "ic": ic.to_numpy(),
                                       "base_ic": base_ic.reindex(ic.index).to_numpy()}))
    return pd.DataFrame(rows), pd.concat(daily_frames, ignore_index=True), pd.concat(ic_frames, ignore_index=True)


def quarterly_results(daily, daily_ic):
    rows = []
    for (model, quarter), frame in daily.groupby(["model", daily.date.dt.to_period("Q")]):
        ic = daily_ic[(daily_ic.model == model) & (daily_ic.date.dt.to_period("Q") == quarter)]
        std = frame.standalone_net_bp.std(ddof=1)
        rows.append({"model": model, "quarter": str(quarter),
                     "rank_ic": float(ic.ic.mean()),
                     "standalone_net_bp": float(frame.standalone_net_bp.mean()),
                     "overlay_net_bp": float(frame.overlay_diff_bp.mean()),
                     "sharpe": float(np.sqrt(365) * frame.standalone_net_bp.mean() / std) if std > 0 else np.nan})
    return pd.DataFrame(rows)


def period_metrics(daily, daily_ic, start, end, label):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    mask = (daily.date >= start) & (daily.date <= end)
    rows = []
    for model, frame in daily[mask].groupby("model"):
        ic = daily_ic[(daily_ic.model == model) & (daily_ic.date >= start) & (daily_ic.date <= end)].ic
        std = frame.standalone_net_bp.std(ddof=1)
        rows.append({
            "model": model, f"{label}_rank_ic": float(ic.mean()),
            f"{label}_net_bp": float(frame.standalone_net_bp.mean()),
            f"{label}_sharpe": float(np.sqrt(365) * frame.standalone_net_bp.mean() / std) if std > 0 else np.nan,
            f"{label}_return_pct": float((np.prod(1 + frame.standalone_net_bp / 1e4) - 1) * 100),
            f"{label}_max_drawdown_pct": _drawdown(frame.standalone_net_bp) * 100,
            f"{label}_turnover": float(frame.turnover.mean()),
            f"{label}_overlay_bp": float(frame.overlay_diff_bp.mean()),
        })
    return pd.DataFrame(rows)


def decay_comparison(out=RUN):
    out = Path(out)
    before = period_metrics(pd.read_parquet(PRIOR_2025 / "daily_2025.parquet"),
                            pd.read_parquet(PRIOR_2025 / "daily_ic_2025.parquet"),
                            "2025-01-01", "2025-09-30", "y2025q13")
    after = period_metrics(pd.read_parquet(out / "daily_2026Q1Q3.parquet"),
                           pd.read_parquet(out / "daily_ic_2026Q1Q3.parquet"),
                           TEST_START, TEST_END, "y2026q13")
    frame = before.merge(after, on="model", validate="one_to_one")
    for metric in ("rank_ic", "net_bp", "sharpe"):
        frame[f"{metric}_retention_pct"] = np.where(frame[f"y2025q13_{metric}"] > 0,
            frame[f"y2026q13_{metric}"] / frame[f"y2025q13_{metric}"] * 100, np.nan)
        frame[f"{metric}_decay_pct"] = 100.0 - frame[f"{metric}_retention_pct"]
        frame[f"{metric}_decay_ge50"] = frame[f"{metric}_decay_pct"] >= 50.0
    order = {name: i for i, name in enumerate(MODEL_ORDER)}
    frame["order"] = frame.model.map(order)
    frame = frame.sort_values("order").drop(columns="order")
    frame.to_csv(out / "decay_2026Q1Q3.csv", index=False)
    return frame


def baseline_checks(daily):
    path = PRIOR_ROLLING / "daily_2026Q1Q3.parquet"
    if not path.is_file():
        return {"available": False}
    prior = pd.read_parquet(path)
    checks = {"available": True}
    for new, old in (("legacy_static_gbdt", "gbdt_static"),
                     ("baseline_gbdt_extending", "gbdt_extending")):
        left = daily[daily.model == new][["date", "standalone_net_bp"]]
        right = prior[(prior.model == old) & (prior.window == "q1q3")][["date", "standalone_net_bp"]]
        merged = left.merge(right, on="date", suffixes=("_new", "_old"), validate="one_to_one")
        delta = float((merged.standalone_net_bp_new - merged.standalone_net_bp_old).abs().max())
        checks[new] = {"days": len(merged), "max_abs_diff": delta, "pass": bool(delta <= 1e-8)}
    return checks


def run(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    registration(out)
    started = time.perf_counter()
    market = source_panels.data_market("test")
    if market.open.index.max() < TEST_END:
        raise RuntimeError("test snapshot does not cover 2026 Q1-Q3")
    panel = ceiling.PanelData(market)
    regimes = ml_nested.causal_regimes(market.open)
    shortlist = runner.load(source_panels.RUN / "shortlist.json")
    base = shortlist["base"]
    magnitude = float((shortlist.get("magnitude") or net_eval.magnitude_stats(base))["new"])
    base_scores = source_v4.base_scores(market, base)
    predictions, fits, cv_tables, stability_tables = fit_predictions(market, panel, regimes)
    result, daily, daily_ic = evaluate(market, panel, predictions, base_scores, magnitude)
    result.to_csv(out / "results_2026Q1Q3.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fits_2026Q1Q3.csv", index=False)
    pd.concat(cv_tables, ignore_index=True).to_csv(out / "inner_cv_scores.csv", index=False)
    pd.concat(stability_tables, ignore_index=True).to_csv(out / "feature_stability.csv", index=False)
    daily.to_parquet(out / "daily_2026Q1Q3.parquet", index=False)
    daily_ic.to_parquet(out / "daily_ic_2026Q1Q3.parquet", index=False)
    quarterly_results(daily, daily_ic).to_csv(out / "quarterly_2026Q1Q3.csv", index=False)
    comparison = decay_comparison(out)
    checks = baseline_checks(daily)
    runner.dump(out / "analysis_summary.json", {
        "scope": "ten frozen GBDT variants; 2026 Q1-Q3 only",
        "market_min": str(market.open.index.min().date()),
        "market_max_used_for_scoring": str(TEST_END.date()),
        "market_max_loaded": str(market.open.index.max().date()),
        "baseline_checks": checks, "elapsed_seconds": time.perf_counter() - started,
        "prereg_sha256": runner.digest(out / "prereg.json")})
    print(f"2026 frozen evaluation done in {time.perf_counter() - started:.1f}s checks={checks}",
          flush=True)
    return result, comparison


# --------------------------------------------------------------------- report
def write_report(out=RUN):
    out = Path(out)
    result = pd.read_csv(out / "results_2026Q1Q3.csv")
    result["order"] = result.model.map({name: i for i, name in enumerate(MODEL_ORDER)})
    result = result.sort_values("order")
    comparison = pd.read_csv(out / "decay_2026Q1Q3.csv")
    checks = runner.load(out / "analysis_summary.json")["baseline_checks"]
    columns = ["model", "rank_ic", "standalone_net_bp", "sharpe", "total_return_pct",
               "max_drawdown_pct", "turnover", "overlay_net_bp"]
    current = result[columns].copy()
    for column in columns[1:]:
        current[column] = current[column].map(lambda value: f"{value:.3f}")
    decay_columns = ["model", "y2025q13_rank_ic", "y2026q13_rank_ic", "rank_ic_decay_pct",
                     "y2025q13_net_bp", "y2026q13_net_bp", "net_bp_decay_pct",
                     "y2025q13_sharpe", "y2026q13_sharpe", "sharpe_decay_pct"]
    decay = comparison[decay_columns].copy()
    for column in decay_columns[1:]:
        decay[column] = decay[column].map(lambda value: f"{value:.3f}")
    counts = {metric: int(comparison[f"{metric}_decay_ge50"].sum()) for metric in
              ("rank_ic", "net_bp", "sharpe")}
    lines = [
        "# 十个冻结 GBDT 模型的 2026 Q1–Q3 前向评估", "",
        "**这是按请求打开的历史 2026 检查；2026 未用于特征、参数或融合选择。与 2025 Q1–Q3 同窗口比较。**", "",
        "## 50% 衰减概览", "",
        f"- Rank IC 衰减 ≥50%：**{counts['rank_ic']}/10** 个模型。",
        f"- 全成本净收益衰减 ≥50%：**{counts['net_bp']}/10** 个模型。",
        f"- Sharpe 衰减 ≥50%：**{counts['sharpe']}/10** 个模型。", "",
        "## 2026 Q1–Q3 绝对绩效", "", current.to_markdown(index=False), "",
        "## 同窗口衰减：2025 Q1–Q3 → 2026 Q1–Q3", "", decay.to_markdown(index=False), "",
        "`decay_pct = 100 × (1 - 2026 / 2025)`；净收益与 Sharpe 为全成本单式，overlay 为相对 A2。", "",
        "## 原季度模型复现", "", f"```json\n{checks}\n```", "",
        "## 文件", "",
        "- `decay_2026Q1Q3.csv`：同窗口衰减表；`quarterly_2026Q1Q3.csv`：2026 分季度绩效。",
        "- `results_2026Q1Q3.csv`：全年前三季度指标；`daily_*.parquet`：日度结果。",
        "- `inner_cv_scores.csv` 与 `feature_stability.csv`：rolling 模型逐季前向筛选/调参记录。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = (("y2025q13_net_bp", "y2026q13_net_bp", "full-cost net bp/day"),
               ("y2025q13_sharpe", "y2026q13_sharpe", "Sharpe"))
    for before, after, label in metrics:
        fig, ax = plt.subplots(figsize=(13, 5))
        x = np.arange(len(comparison))
        ax.bar(x - 0.2, comparison[before], width=0.4, label="2025 Q1-Q3")
        ax.bar(x + 0.2, comparison[after], width=0.4, label="2026 Q1-Q3")
        ax.set_xticks(x, comparison.model, rotation=65)
        ax.set_title(label)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"fig_{'net' if 'net' in before else 'sharpe'}_decay.png", dpi=150)
        plt.close(fig)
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
