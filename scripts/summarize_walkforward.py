"""Add yearly comparisons and execution diagnostics to a saved research run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from factor_common.metrics import summarize_returns


def summarize(directory: Path):
    experiment = json.loads((directory / "experiment.json").read_text())
    strategy = json.loads(Path(experiment["strategy_config"]).read_text())
    metrics = json.loads((directory / "metrics.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    years, activity, fits = [], [], []
    anchor = pd.Timestamp(strategy["anchor_date"])
    period = strategy["rebalance_days"]
    for mode, scenarios in metrics.items():
        for scenario, block in scenarios.items():
            ledger = pd.read_parquet(directory / mode / scenario / "ledger.parquet")
            for year, frame in ledger.groupby(ledger.index.year):
                years.append({"mode": mode, "scenario": scenario, "year": year,
                              "status": block["status"],
                              "scope": "full_year_slice" if block["status"] == "complete" else "known_segment_only",
                              **summarize_returns(frame["return"], periods_per_year=365)})
        diagnostic = pd.read_parquet(directory / mode / "diagnostics.parquet")
        target = pd.read_parquet(directory / mode / "targets.parquet")
        # Diagnostics are signal dated; recurring executions occur one day later.
        scheduled = ((diagnostic.index + pd.Timedelta(days=1) - anchor).days % period == 0)
        signal_end = pd.Timestamp(experiment["search"]["test_end"]) - pd.Timedelta(days=2)
        scheduled &= diagnostic.index <= signal_end
        active = target.abs().sum(axis=1).gt(0)
        count = diagnostic.loc[scheduled & active, "valid_count"]
        positions = pd.read_parquet(directory / mode / "all_costs/positions.parquet")
        held = positions.abs().sum(axis=1).gt(0)
        activity.append({"mode": mode, "scheduled_rebalances": int(scheduled.sum()),
                         "active_rebalances": int((scheduled & active).sum()),
                         "cash_rebalances": int((scheduled & ~active).sum()),
                         "known_ledger_days": len(positions),
                         "active_post_trade_days": int(held.sum()),
                         "cash_post_trade_days": int((~held).sum()),
                         "min_valid_coins_when_active": int(count.min()) if len(count) else None,
                         "median_valid_coins_when_active": float(count.median()) if len(count) else None})
        schedule = json.loads((directory / mode / "schedule.json").read_text())
        for row in schedule:
            desired = pd.Timestamp(row["effective_date"])
            actual = desired + pd.Timedelta(days=int((anchor - desired).days % period))
            first = max(pd.Timestamp(row["train_start"]), anchor)
            dates = pd.date_range(first, row["train_signal_end"])
            panel_dir = directory / "inputs/panel"
            available = None
            for name in row["weights"]:
                mask = pd.read_parquet(panel_dir / f"value_{name}.parquet").loc[dates].notna()
                available = mask if available is None else available | mask
            valid = available.sum(axis=1).ge(strategy["min_valid_instruments"])
            decisions = ((dates + pd.Timedelta(days=1) - anchor).days % period == 0)
            fits.append({"mode": mode, "planned_effective_date": row["effective_date"],
                         "first_anchored_execution": actual.date().isoformat(),
                         "train_start": row["train_start"], "train_ledger_end": row["train_ledger_end"],
                         "valid_daily_signals": int(valid.sum()),
                         "valid_scheduled_decisions": int((valid.to_numpy() & decisions).sum()),
                         "eligible_candidates": sum(c["eligible"] for c in row["candidates"]),
                         "selected_candidate": row["selected_candidate"],
                         "training_sharpe": row["training_sharpe"],
                         "fallback_equal": row["fallback_equal"]})
    yearly = pd.DataFrame(years)
    yearly.to_csv(directory / "yearly_metrics.csv", index=False)
    pd.DataFrame(activity).to_csv(directory / "signal_activity.csv", index=False)
    pd.DataFrame(fits).to_csv(directory / "training_diagnostics.csv", index=False)
    rows = []
    for mode in metrics:
        block = metrics[mode]["all_costs"]
        m = block["full"] or block["known_segment"]
        rows.append(f"| {mode} | {block['status']} | {m['total_return']:.2%} | "
                    f"{m['annual_return']:.2%} | {m['sharpe']:.3f} | {m['max_drawdown']:.2%} |")
    text = ("# 23 因子组合比较\n\n"
            f"比较区间：{experiment['search']['test_start']} 至 {experiment['search']['test_end']}；"
            f"初始训练从 {experiment['search']['train_start']} 开始。\n\n"
            "方向调整后的截面 z-score 加权；每币每日对有值因子重新归一权重，3 日调仓、10 分组，"
            "总敞口 100%，多空各 50%。单边手续费 5bps、滑点 10bps，另计严格资金费。\n\n"
            "| 方案 | 账本状态 | 累计收益 | 年化收益 | Sharpe | 最大回撤 |\n"
            "|---|---|---:|---:|---:|---:|\n" + "\n".join(rows) + "\n\n"
            "expanding 累积训练，rolling 最近 12 个月，季度更新；每季度固定 32 个候选，"
            "权重 1%–15%，以训练全成本净夏普择优。120 个有效日信号的门槛不等于 120 次独立交易。\n\n"
            "2024 年用于初始训练；2026 年仅到 10 月 3 日开盘。期末强制清仓，保留成本，"
            "最后一段持仓可能不足三日。可用分数的币不足时空仓；不沿用过期信号。\n\n"
            "23 个因子已按 2024–2026 年收益筛选，属于 DEVELOPMENT_DIAGNOSTIC，"
            "strict_strategy_oos=false；有限候选最优不等于全局最优。\n\n"
            f"截断审计：{audit['status']}。详见 audit.json；年度拆分、实际季度执行日、"
            "训练样本和空仓次数见 yearly_metrics.csv、training_diagnostics.csv、signal_activity.csv。\n")
    (directory / "summary.md").write_text(text, encoding="utf-8")
    html_path = directory / "report.html"
    html = html_path.read_text()
    marker = "<!-- yearly-execution-summary -->"
    if marker in html:
        html = html.split(marker)[0] + "</html>"
    supplement = (marker + "<h2>自然年拆分（2026 为部分年度）</h2>" + yearly.to_html(index=False)
                  + "<h2>信号与空仓</h2>" + pd.DataFrame(activity).to_html(index=False)
                  + "<h2>实际季度执行日与训练样本</h2><div class='table'>"
                  + pd.DataFrame(fits).to_html(index=False) + "</div>"
                  + "<p>逐币逐日对有值因子重新归一权重；BTC 门控因子缺失时由其余因子补足。净值不在季度或年度边界重置。"
                  "2026 不满一年。期末强制清仓可能缩短最后一段持仓。</p>")
    html_path.write_text(html.replace("</html>", supplement + "</html>"), encoding="utf-8")
    (directory / "summary_provenance.json").write_text(json.dumps({
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "metrics_sha256": hashlib.sha256((directory / "metrics.json").read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256((directory / "audit.json").read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    summarize(parser.parse_args().run_dir.resolve())
