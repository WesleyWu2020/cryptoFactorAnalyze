"""Publish the paired cost audit with explicit descriptive screening rules."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factor_common.loader import load_factor  # noqa: E402
from factor_common.storage import snapshot_source_stats  # noqa: E402
from factor_common.validation import scan_future_leaks  # noqa: E402

OUT = ROOT / "outputs/minute_factor_cost_diagnosis_20261010"
PREFIX = ROOT / "reports/minute_factor_cost_diagnosis_20240101_20261003"


def main():
    data = pd.read_csv(OUT / "cost_comparison.csv")
    meta = json.loads((OUT / "run_metadata.json").read_text())
    if meta["errors"] or not meta["inputs_unchanged"]:
        raise RuntimeError("Cannot publish an incomplete or changed-input audit")
    if data.duplicated(["factor", "period"]).any() or len(data) != 4 * meta["factor_count"]:
        raise RuntimeError("Incomplete/duplicated factor-period rows")
    if set(data.status) != {"complete"}:
        raise RuntimeError("Incomplete scenarios")
    snapshot = meta["input_snapshot_before"]
    if snapshot_source_stats([Path(p) for p in snapshot]) != snapshot:
        raise RuntimeError("Input store changed after replay")
    paths = sorted(p for p in (ROOT / "factor_analyse/minute_factor").glob("*.py")
                   if not p.name.startswith("_"))
    if {p.stem for p in paths} != set(data.factor):
        raise RuntimeError("Factor set differs from audited set")
    for path in paths:
        spec = load_factor(path)
        g = data[data.factor == spec.factor_id]
        cache = json.loads((OUT / "values" / (spec.factor_id + ".json")).read_text())
        if set(g.period.astype(str)) != {"2024", "2025", "2026", "full"}:
            raise RuntimeError(f"Missing periods: {path.stem}")
        if (set(g.source_sha256) != {spec.source_sha256}
                or cache["source_sha256"] != spec.source_sha256
                or cache["input_snapshot"] != snapshot):
            raise RuntimeError(f"Stale source or cache inputs: {path.stem}")
        if scan_future_leaks([path]):
            raise RuntimeError(f"Static future-leak findings: {path.stem}")
        for scenario in ["gross", "fee_only", "trading_net"]:
            for metric in ["total_return", "sharpe", "max_drawdown", "n_periods"]:
                if not np.isfinite(g[scenario + "_" + metric].to_numpy()).all():
                    raise RuntimeError(f"Nonfinite metric: {path.stem}/{scenario}/{metric}")
            years = g[g.period != "full"]
            total = g[g.period == "full"].iloc[0]
            if total[scenario + "_n_periods"] != years[scenario + "_n_periods"].sum():
                raise RuntimeError(f"Calendar mismatch: {path.stem}")
            reconstructed = (1 + years[scenario + "_total_return"]).prod() - 1
            if not np.isclose(reconstructed, total[scenario + "_total_return"], atol=1e-10):
                raise RuntimeError(f"Annual return reconstruction failed: {path.stem}")
        if not np.allclose(g.trading_net_slippage_initial_equity,
                           2 * g.trading_net_fees_initial_equity, atol=1e-12):
            raise RuntimeError(f"Unexpected slippage/fee ratio: {path.stem}")
    data["fee_alone_profit_to_loss"] = (data.gross_total_return > 0) & (data.fee_only_total_return <= 0)
    full = data[data.period == "full"].copy().set_index("factor")
    annual = data[data.period != "full"].copy()
    annual["year"] = annual.period.astype(int)
    for flag in ["gross_profit_to_net_loss", "cost_failed_0p5", "cost_failed_1p0"]:
        full[flag + "_years"] = ""
    for name, g in annual.groupby("factor"):
        full.loc[name, "annual_gross_min_sharpe"] = g.gross_sharpe.min()
        full.loc[name, "annual_net_min_sharpe"] = g.trading_net_sharpe.min()
        full.loc[name, "gross_positive_years"] = int((g.gross_total_return > 0).sum())
        full.loc[name, "net_positive_years"] = int((g.trading_net_total_return > 0).sum())
        for flag in ["gross_profit_to_net_loss", "cost_failed_0p5", "cost_failed_1p0"]:
            full.loc[name, flag + "_years"] = "/".join(map(str, g.loc[g[flag], "year"].sort_values()))
    full["gross_stable_3years_0p5"] = (full.gross_positive_years == 3) & (full.annual_gross_min_sharpe > .5)
    full["cost_breaks_3year_0p5"] = full.gross_stable_3years_0p5 & (
        (full.net_positive_years < 3) | (full.annual_net_min_sharpe <= .5))
    full["fee_cost_drag_pp"] = 100 * (full.gross_total_return - full.fee_only_total_return)
    full["additional_slippage_drag_pp"] = 100 * (full.fee_only_total_return - full.trading_net_total_return)
    full["cost_class_1p0"] = ""
    full.loc[full.fee_alone_failed_1p0, "cost_class_1p0"] = "手续费单独使夏普低于1或收益不正"
    full.loc[full.slippage_decisive_1p0, "cost_class_1p0"] = "仅手续费仍达标，加入滑点后不达标"
    full = full.sort_values("sharpe_drag", ascending=False)
    data.to_csv(str(PREFIX) + "_yearly.csv", index=False, encoding="utf-8-sig")
    full.reset_index().to_csv(str(PREFIX) + "_summary.csv", index=False, encoding="utf-8-sig")
    primary = full[full.cost_failed_1p0]
    half = full[full.cost_failed_0p5]
    stable = full[full.cost_breaks_3year_0p5]
    profit_flip = full[full.gross_profit_to_net_loss]
    any_year = full[full.cost_failed_1p0_years.fillna("").ne("")]
    lines = ["# 分钟因子交易成本诊断", "",
             f"配对重算 {len(full)} 个因子，使用当前本地数据快照，市场区间 2024-01-01 至 2026-10-03，信号截至 2026-10-01。2026 是部分年度。",
             "每日调仓、五组、50/50 多空、总敞口1，D 日信号在 D+1 开盘成交，单边手续费5bp、滑点10bp，未计 funding。三个场景固定同一因子、方向、分组、可得性和执行规则；费用改变净值后的仓位规模由同一引擎独立重算。",
             "本诊断不改动因子公式或交易成本门槛。零成本与仅手续费场景是成本归因对照，不作策略接受依据。全区间收益是复合累计收益，夏普按365天年化。年度指标切片自连续净值，不重置年度仓位。",
             "收益拖累＝毛收益−净收益，是百分点差；它包含复利和仓位规模变化，不能当成实际手续费现金总额。现金费用另列，相对全区间初始权益1计量。", "",
             "## 之前的三年标准被成本破坏的因子", "",
             f"规则：三个年度毛收益均正、毛夏普均大于0.5，但交易成本后至少一年收益不正或夏普不大于0.5。共 {len(stable)} 个。", "",
             "| 因子 | 毛夏普最低年度值 | 净夏普最低年度值 | 毛盈利被扣成亏损的年份 |", "|---|---:|---:|---|"]
    for name, r in stable.iterrows():
        lines.append(f"| {name} | {r.annual_gross_min_sharpe:.2f} | {r.annual_net_min_sharpe:.2f} | {r.gross_profit_to_net_loss_years or '无'} |")
    lines += ["", "### 上述因子各年收益与夏普", "",
              "| 因子 | 年份 | 毛收益 | 仅手续费收益 | 净收益 | 毛夏普 | 仅手续费夏普 | 净夏普 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in annual[annual.factor.isin(stable.index)].sort_values(["factor", "year"]).iterrows():
        lines.append(f"| {r.factor} | {r.year} | {r.gross_total_return:.2%} | {r.fee_only_total_return:.2%} | {r.trading_net_total_return:.2%} | {r.gross_sharpe:.2f} | {r.fee_only_sharpe:.2f} | {r.trading_net_sharpe:.2f} |")
    lines += ["", "## 全区间毛夏普至少1，被成本压到不足1", "",
              f"同时要求毛收益为正，共 {len(primary)} 个。其中 {int(primary.fee_alone_failed_1p0.sum())} 个只扣手续费就不达标；{int(primary.slippage_decisive_1p0.sum())} 个加入滑点才不达标。", "",
              "| 因子 | 毛收益 | 仅手续费收益 | 净收益 | 毛夏普 | 仅手续费夏普 | 净夏普 | 日均换手 | 失效归因（夏普1门槛） |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, r in primary.iterrows():
        cause = "手续费单独已失效" if r.fee_alone_failed_1p0 else "加入滑点才失效"
        lines.append(f"| {name} | {r.gross_total_return:.2%} | {r.fee_only_total_return:.2%} | {r.trading_net_total_return:.2%} | {r.gross_sharpe:.2f} | {r.fee_only_sharpe:.2f} | {r.trading_net_sharpe:.2f} | {r.trading_net_daily_turnover:.2f} | {cause} |")
    lines += ["", "## 全区间毛夏普至少0.5，被成本压到不足0.5", "",
              f"同时要求毛收益为正，共 {len(half)} 个。", "",
              "| 因子 | 毛收益 | 仅手续费收益 | 净收益 | 毛夏普 | 仅手续费夏普 | 净夏普 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in half.iterrows():
        lines.append(f"| {name} | {r.gross_total_return:.2%} | {r.fee_only_total_return:.2%} | {r.trading_net_total_return:.2%} | {r.gross_sharpe:.2f} | {r.fee_only_sharpe:.2f} | {r.trading_net_sharpe:.2f} |")
    lines += ["", "## 全区间毛盈利被扣成亏损", "",
              f"共 {len(profit_flip)} 个。这一组包含毛夏普不足1的弱策略，不能把亏损全部解释为原本有强预测能力。", ""]
    for name, r in profit_flip.iterrows():
        lines.append(f"- {name}：毛收益 {r.gross_total_return:.2%} → 净收益 {r.trading_net_total_return:.2%}，毛/净夏普 {r.gross_sharpe:.2f}/{r.trading_net_sharpe:.2f}。")
    lines += ["", "## 至少一个年度的毛夏普≥1被成本压到不足1", "",
              f"共 {len(any_year)} 个，完整年度数据见 yearly.csv。", ""]
    for name, r in any_year.iterrows():
        lines.append(f"- {name}：{r.cost_failed_1p0_years}。")
    lines += ["", "## 验证与范围", "",
              "三个场景逐因子核对完整状态和相同账本日期；初始权益、分组数、调仓频率、方向保持一致。输入 H5 与5m manifest 的文件统计在运行前后相同。",
              "行读取缓存与原引擎的合成缺价/不可交易场景账本及订单逐值完全一致。真实 main_force_volatility 全区间配对结果也完全一致（max_abs_diff=0）。原始质量面板的完整K线/占位标志用于无 funding 的质量掩码，未使用资金费覆盖状态选择因子或标的。",
              "GP 日窗口循环的纯历史统计缓存与原函数逐值完全一致；发布前重新检查全部因子源码哈希、信号缓存输入快照、四个区间完整性、有限指标、年度复合收益重建和滑点/手续费现金比（2:1）。",
              "因子静态未来模式扫描通过；本次没有补做动态 cutoff 回放，不能视为正式投资门槛验证。RankIC、分层、搜索与样本外证据没有被成本诊断替代。",
              "本次重算使用10月10日的当前数据及源码，和之前年度表的数值可能有差异；表内毛/净对比来自同一次重算，未混用两份结果。", "",
              "执行：`./.venv/bin/python scripts/diagnose_minute_factor_costs.py`，随后 `./.venv/bin/python scripts/report_minute_factor_costs.py`。",
              "变更：scripts/diagnose_minute_factor_costs.py、scripts/report_minute_factor_costs.py；扩展 scripts/summarize_minute_factor_wear_costs.py 的上下文复用，原净回放默认行为保留。"]
    Path(str(PREFIX) + ".md").write_text("\n".join(lines) + "\n")
    print(f"factors={len(full)}, strict_three_year_cost_failure={len(stable)}, full_cost_failed_1={len(primary)}, full_profit_flip={len(profit_flip)}, any_year_failed_1={len(any_year)}")


if __name__ == "__main__":
    main()
