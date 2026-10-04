"""Build a compact, reproducible Markdown/CSV audit summary."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factor_common.data_provider import DataProvider
from factor_common.labels import make_labels

OUT = Path(__file__).resolve().parent


def pct(value):
    return "—" if value is None or pd.isna(value) else f"{value:.1%}"


def main():
    manifest = json.loads((OUT / "input_manifest.json").read_text())
    pairs = pd.read_csv(OUT / "pairs.csv")
    combos = pd.read_csv(OUT / "combination_comparison.csv")
    provider = DataProvider(OUT / "crypto_quant_snapshot.h5")
    opens = provider.get_single_data("open", start="2024-01-01", end="2025-12-31")
    labels = make_labels(opens, 1).loc["2024-01-01":"2025-12-29"]
    rows = []
    for path in sorted((OUT / "results").glob("*.json")):
        d = json.loads(path.read_text())
        name = d["factor"]
        ic = d["ic"]
        net = d["scenarios"]["trading_net"]["full"]
        all_costs = d["scenarios"]["all_costs"]["full"]
        value = pd.read_parquet(OUT / "matrices" / f"{name}.parquet").loc[:"2025-12-29"]
        future = labels.reindex(index=value.index, columns=value.columns)
        eligible = value.notna().sum(axis=1)
        paired = ((value.notna() & future.notna()).sum(axis=1) / eligible.where(eligible > 0)).dropna()
        coverage = d["value_diagnostics"]["valid_count"] / d["value_diagnostics"]["eligible_count"]
        maximum = pairs.loc[(pairs.left == name) | (pairs.right == name), "mean_daily_spearman"].abs().max()
        failures = []
        if ic["rank_ic_mean"] is None or abs(ic["rank_ic_mean"]) < 0.02 or ic["rank_ic_mean"] * d["direction"] <= 0:
            failures.append("RankIC")
        if ic["icir"] is None or abs(ic["icir"]) < 0.10:
            failures.append("ICIR")
        if ic["t_stat"] is None or abs(ic["t_stat"]) < 2:
            failures.append("t")
        if net["annual_return"] is None or net["annual_return"] <= 0:
            failures.append("net收益")
        if net["sharpe"] is None or net["sharpe"] < 1:
            failures.append("Sharpe")
        if net["max_drawdown"] is None or net["max_drawdown"] > 0.25:
            failures.append("回撤")
        if net["turnover"] is None or net["turnover"] > 1:
            failures.append("换手")
        if coverage < 0.6 or paired.mean() < 0.6:
            failures.append("覆盖率")
        if maximum >= 0.85:
            failures.append("GP内相关")
        rows.append({
            "factor": name, "direction": d["direction"],
            "rank_ic": ic["rank_ic_mean"], "icir": ic["icir"], "t_stat": ic["t_stat"],
            "value_coverage": coverage, "paired_label_coverage": float(paired.mean()),
            "framework_label_coverage": d["coverage"]["mean_label_coverage"],
            "net_annual_return": net["annual_return"], "net_sharpe": net["sharpe"],
            "net_max_drawdown": net["max_drawdown"], "net_turnover": net["turnover"],
            "all_costs_annual_return": None if all_costs is None else all_costs["annual_return"],
            "max_gp_abs_mean_daily_spearman": maximum,
            "cutoff_max_abs_diff": max(item["max_abs_diff"] for item in d["cutoff"]["cutoffs"]),
            "screen": "PASS" if not failures else "FAIL", "fail_reasons": ";".join(failures),
        })
    factors = pd.DataFrame(rows)
    factors.to_csv(OUT / "single_factor_is.csv", index=False)
    top = pairs.reindex(pairs.mean_daily_spearman.abs().sort_values(ascending=False).index).head(5)

    lines = [
        "# GP_Factor 统一口径样本内审计（2026-09-30）", "",
        f"- 冻结数据：`crypto_quant_snapshot.h5`，SHA256 `{manifest['h5_sha256']}`。",
        "- 因子值与相关性窗口：2024-01-01～2025-12-31。收益信号窗口：2024-01-01～2025-12-29；次日开盘建仓、再下一日开盘退出，执行数据最晚为 2025-12-31。",
        "- 统一交易口径：历史 Top 50、5 组、每日调仓、手续费 0.0005/边、滑点 0.001/边、资金费 strict 作为第二成本场景，年化 365 天。",
        "- 14/14 个 GP 脚本静态扫描无禁止前视模式；2024-12-31 与 2025-12-30 两处 cutoff 回放全部 verified，最大绝对差 0。",
        "- 单因子筛选按 factor-mine 的 IS 数值门槛；这里只核对 GP_Factor 目录内的相关性，未核对库内其他因子。OOS 未用于本次选择。", "",
        "## 单因子样本内表现", "",
        "| 因子 | 方向 | RankIC | ICIR | 净年化 | Sharpe | 最大回撤 | 日均换手 | 有效值覆盖 | 初筛 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, x in factors.iterrows():
        verdict = x.screen if x.screen == "PASS" else f"FAIL：{x.fail_reasons}"
        lines.append(f"| {x.factor} | {int(x.direction):+d} | {x.rank_ic:+.3f} | {x.icir:+.3f} | {pct(x.net_annual_return)} | {x.net_sharpe:.2f} | {pct(x.net_max_drawdown)} | {pct(x.net_turnover)} | {pct(x.value_coverage)} | {verdict} |")
    lines += ["", f"初筛通过 {int((factors.screen == 'PASS').sum())}/14；6 个未通过。框架原 `mean_label_coverage` 在这份样本可大于 1（按所有标的标签数除以有因子值标的数），本报告另算有效因子值与有效标签的配对覆盖率；各因子配对覆盖率最低为 {factors.paired_label_coverage.min():.2%}。", "",
              "## 因子相关性", "",
              "逐日截面先按各因子的交易方向统一正负，再在当日共同有效标的上计算 Spearman，最后对日期取均值；原始未调方向的矩阵也保留。净收益相关为相同成本下单因子每日收益的 Pearson 相关。", "",
              "| 因子 A | 因子 B | 每日截面 Spearman 均值 | 净收益日相关 | 重叠天数 |",
              "|---|---|---:|---:|---:|",]
    for _, x in top.iterrows():
        lines.append(f"| {x.left} | {x.right} | {x.mean_daily_spearman:+.3f} | {x.trading_net_return_pearson:+.3f} | {int(x.overlap_days)} |")
    lines += ["", f"共 {len(pairs)} 对；最大 `|每日截面 Spearman 均值|` 为 {pairs.mean_daily_spearman.abs().max():.3f}，{int((pairs.mean_daily_spearman.abs() >= .85).sum())} 对达到 0.85 硬门槛，{int(((pairs.mean_daily_spearman.abs() >= .6) & (pairs.mean_daily_spearman.abs() < .85)).sum())} 对位于 0.60～0.85 警戒区；最高净收益日相关为 {pairs.trading_net_return_pearson.abs().max():.3f}。完整矩阵见 `signal_rank_corr.csv`、`raw_signal_rank_corr.csv`、`net_return_corr.csv`。", "",
              "## 与当前 7 因子等权组合比较（同一 IS 窗口）", "",
              "组合采用现行实现：方向调整后逐日截面 z-score，等权加总，再取五分组多空并按现行风险上限缩放。`add_` 为保留原 7 因子再加入 1 个 GP，所有因子重新等权；`drop_` 为移除原组合 1 个 GP 后重新等权。", "",
              "| 组合 | 净年化 | Sharpe | 最大回撤 | 日均换手 | 与原 7 因子收益相关 | 无效信号天数 | 相对原 7 因子净年化差 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|",]
    for _, x in combos.iterrows():
        lines.append(f"| {x['name']} | {pct(x.annual_return)} | {x.sharpe:.2f} | {pct(x.max_drawdown)} | {pct(x.turnover)} | {x.return_corr_to_live7:.3f} | {int(x.invalid_signal_days)} | {pct(x.delta_annual_return)} |")
    lines += ["", "组合账本均已扣交易费与滑点；`combinations.json` 同时保留资金费 `all_costs` 场景。组合间完整净收益相关矩阵见 `combo_net_return_corr.csv`。加入因子后的差值是 IS 诊断，不是独立样本中的预测收益。`gp14_equal` 不含 Retail 因子，且严格交集导致较多无效信号日，不能把与 live7 的差额全归因于新增 alpha。", "",
              "## 复核与限制", "",
              "- `GP_834d26ac35730526` 的完整窗口缓存结果与普通 DataProvider 对 2025-12-20～12-31 的直接重算：坐标和 NaN 掩码一致，最大绝对差 `2.22e-16`。",
              "- 因子来源文件与 H5 快照哈希固定；未修改生产配置或因子源码。",
              "- 本次只分析样本内。多个 GP 公式原本也由历史样本搜索得到，继续在同一 IS 段比较会有选择偏差；需要按既定 OOS 协议一次性验证正式候选。", "",
              "## 复现", "",
              "```bash", "./.venv/bin/python outputs/gp_factor_audit_20260930/evaluate_shared.py", "./.venv/bin/python outputs/gp_factor_audit_20260930/analyze.py", "./.venv/bin/python outputs/gp_factor_audit_20260930/summarize.py", "```", "",
              "当前结果的单因子收益账本实际通过 `reaccount_purged.py` 在已验证因子矩阵上重算；全量复现可直接用上述 `evaluate_shared.py`。",]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(OUT / "report.md")


if __name__ == "__main__":
    main()
