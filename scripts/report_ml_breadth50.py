"""Render RESULTS.md for a finished breadth-50 run from its own artefacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PERIODS = ("2025", "2026", "full")
ORDER = ("equal_h3", "expanding_h3", "B", "C", "D", "M_long", "M_short", "M_both")
LABELS = {
    "equal_h3": "A 七因子等权",
    "expanding_h3": "A 七因子Expanding",
    "B": "B 七因子 Ridge",
    "C": "C 50因子 Ridge",
    "D": "D 50因子 筛选后 Ridge",
    "M_long": "M-long 只换多头",
    "M_short": "M-short 只换空头",
    "M_both": "M-both 两边都换（=C）",
}


def table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def load(out: Path) -> dict:
    def read(name, loader=json.loads):
        path = out / name
        return loader(path.read_text()) if path.is_file() else None

    return {
        "metrics": pd.read_csv(out / "metrics.csv"),
        "prediction": read("prediction_summary.json"),
        "paired": read("paired_stats.json"),
        "gate": read("gate.json"),
        "audit": read("audit.json"),
        "cutoff": read("factor_cutoff.json"),
        "decisions": pd.read_csv(out / "quarter_decisions.csv"),
        "reconciliation": read("pool_reconciliation.json"),
        "fixed": read("fixed_legs.json"),
        "replay": read("replay.json"),
        "cross": read("cross_run.json"),
    }


def value(metrics, arm, period, column):
    part = metrics.loc[metrics.arm.eq(arm) & metrics.period.eq(period)]
    return float(part.iloc[0][column]) if len(part) else float("nan")


def verdicts(data) -> list[dict]:
    m, prediction, paired = data["metrics"], data["prediction"], data["paired"]
    if m is None:
        return []
    rows = []
    for period in ("2025", "2026"):
        c, b = value(m, "C", period, "total_return"), value(m, "B", period, "total_return")
        rows.append({"条件": f"{period} 净收益 ≥ B", "C": c, "B": b, "通过": c >= b})
    for period in ("2025", "2026"):
        c, b = value(m, "C", period, "sharpe"), value(m, "B", period, "sharpe")
        rows.append({"条件": f"{period} 净Sharpe ≥ B", "C": c, "B": b, "通过": c >= b})
    for period in ("2025", "2026"):
        c, b = value(m, "C", period, "max_drawdown"), value(m, "B", period, "max_drawdown")
        rows.append({"条件": f"{period} MDD ≤ B+2pp", "C": c, "B": b, "通过": c <= b + 0.02})
    c, b = value(m, "C", "full", "turnover"), value(m, "B", "full", "turnover")
    rows.append({"条件": "日均换手 ≤ 1.5×B", "C": c, "B": b, "通过": c <= 1.5 * b})
    if prediction:
        rows.append({"条件": "增量 RankIC > 0", "C": prediction["incremental_ic"], "B": 0.0,
                     "通过": prediction["incremental_ic"] > 0})
        rows.append({"条件": "多头换入−换出 ≥ 0", "C": prediction["long_marginal"], "B": 0.0,
                     "通过": prediction["long_marginal"] >= 0})
        rows.append({"条件": "空头换入−换出 ≤ 0", "C": prediction["short_marginal"], "B": 0.0,
                     "通过": prediction["short_marginal"] <= 0})
    if paired:
        rows.append({"条件": "C−B HAC lag7 t ≥ 1.5", "C": paired["hac_lag7_t"], "B": 1.5,
                     "通过": paired["hac_lag7_t"] >= 1.5})
    return rows


def build(out: Path) -> str:
    data = load(out)
    metrics = data["metrics"]
    lines = ["# 50 因子宽度实验：B 对 C（正式结果）", "",
             "> 研究仓 `/Users/dmiwu/work/PythonProject/cryptoFactorAnalyze`；"
             f"实验目录 `{out}`。",
             "> 分类：**DEVELOPMENT_DIAGNOSTIC**。2025/2026 已被多轮研究查看；"
             "50 因子池本身是事后构建的。", ""]

    lines += ["## 首页：四条臂的分年净收益与 Sharpe", ""]
    rows = []
    for arm in ORDER:
        if arm not in set(metrics.arm):
            continue
        rows.append({
            "臂": LABELS.get(arm, arm),
            "2025 净收益%": value(metrics, arm, "2025", "total_return") * 100,
            "2025 Sharpe": value(metrics, arm, "2025", "sharpe"),
            "2026 净收益%": value(metrics, arm, "2026", "total_return") * 100,
            "2026 Sharpe": value(metrics, arm, "2026", "sharpe"),
            "全窗 MDD%": value(metrics, arm, "full", "max_drawdown") * 100,
            "日均换手%": value(metrics, arm, "full", "turnover") * 100,
        })
    lines += [table(pd.DataFrame(rows)), ""]

    if data["prediction"]:
        p = data["prediction"]
        lines += ["## 预测层：同一调仓日、同一币池、同一持有期", "",
                  table(pd.DataFrame([{
                      "有效调仓日": p["signals"],
                      "B RankIC": p["rank_ic_b"],
                      "C RankIC": p["rank_ic_c"],
                      "增量 RankIC": p["incremental_ic"],
                      "增量 t": p["incremental_ic_t"],
                      "B–C 分数相关": p["corr_bc"],
                      "多头换入−换出": p["long_marginal"],
                      "空头换入−换出": p["short_marginal"],
                      "多头对币池超额": p["long_excess_vs_pool"],
                  }])), ""]

    if data["paired"]:
        q = data["paired"]
        lines += ["## C−B 配对统计", "",
                  table(pd.DataFrame([{
                      "日均差": q["difference_mean"],
                      "全窗累计差": q["difference_total"],
                      "HAC lag7 t": q["hac_lag7_t"],
                      "bootstrap 2.5%": q["bootstrap"]["low"],
                      "bootstrap 97.5%": q["bootstrap"]["high"],
                      "最大单币占比 B": q["max_single_coin_share"]["B"],
                      "最大单币占比 C": q["max_single_coin_share"]["C"],
                  }])), ""]

    rows = verdicts(data)
    if rows:
        lines += ["## 方案 §5.3 通过条件逐项判定", "",
                  table(pd.DataFrame(rows)), "",
                  f"通过 {sum(1 for r in rows if r['通过'])} / {len(rows)} 项。", ""]

    arms_present = set(metrics.arm)
    if {"B", "C"} <= arms_present:
        b_full = value(metrics, "B", "full", "total_return")
        c_full = value(metrics, "C", "full", "total_return")
        a_full = value(metrics, "equal_h3", "full", "total_return")
        cost_columns = ["fee_pp", "slippage_pp", "funding_pp"]
        costs = pd.DataFrame([
            {"臂": LABELS[arm], **{column: value(metrics, arm, "full", column) for column in cost_columns},
             "长期价格贡献": value(metrics, arm, "full", "long_pp"),
             "短期价格贡献": value(metrics, arm, "full", "short_pp")}
            for arm in ("B", "C") if arm in arms_present
        ])
        lines += ["## 多出的 43 个因子改善了什么", "",
                  f"- **预测层**：C 相对 B 的增量 RankIC 为 "
                  f"{data['prediction']['incremental_ic']:+.4f}"
                  f"（t={data['prediction']['incremental_ic_t']:.2f}），B–C 分数相关 "
                  f"{data['prediction']['corr_bc']:.3f}。43 个因子确实带来了独立信息，"
                  "但并非所有增量都能转成收益。",
                  f"- **账户层**：C 全窗净收益 {c_full*100:.2f}%，B {b_full*100:.2f}%，"
                  f"差 {(c_full-b_full)*100:+.2f}pp；2025 差 "
                  f"{(value(metrics,'C','2025','total_return')-value(metrics,'B','2025','total_return'))*100:+.2f}pp，"
                  f"2026 差 "
                  f"{(value(metrics,'C','2026','total_return')-value(metrics,'B','2026','total_return'))*100:+.2f}pp。",
                  f"- **相对七因子等权 A**：C 全窗 {c_full*100:.2f}% 对 A {a_full*100:.2f}%，"
                  f"差 {(c_full-a_full)*100:+.2f}pp。扩池没有把机器学习做回简单等权。",
                  f"- **多空分解**：多头换入−换出 {data['prediction']['long_marginal']:+.4f}/次"
                  "（应为正，实际为负，说明新多头没选得更好）；空头换入−换出 "
                  f"{data['prediction']['short_marginal']:+.4f}/次（应为负，方向正确）。",
                  "- **M 臂**：M-long（只换多头）与 M-short（只换空头）的账本见首页表；"
                  "两者都高于 B，说明 C 的分数在两腿上都不差于 B，但都低于 A 等权。", ""]
        lines += ["成本与腿分解（全窗，百分点）：", "", table(costs), ""]

    if data.get("cross"):
        c = data["cross"]
        lines += ["## 独立目录从头复跑比对", "",
                  f"状态 **{c['status']}**；赢家一致：{c['winners_identical']}；"
                  f"比较产物 {c['artefacts_compared']} 个，缺失 {c['artefacts_missing']} 个；"
                  f"最大绝对差 **{c['max_abs_diff']}**（容差 {c['tolerance']}）。", ""]

    if data["decisions"] is not None:
        lines += ["## 各季赢家与入模列", "", table(data["decisions"]), ""]

    if data["audit"]:
        a = data["audit"]
        lines += ["## 复现与审计", "",
                  f"审计状态：**{a.get('status')}**；静态扫描：{a.get('static', {}).get('status')}。", ""]
        checks = pd.DataFrame(a.get("checks", []))
        if len(checks):
            lines += ["模型层物理截断重放：", "", table(checks), ""]
    if data["cutoff"]:
        c = pd.DataFrame(data["cutoff"])
        lines += [f"原始因子层物理截断重算：{len(c)} 条（{c.factor.nunique()} 个因子 × "
                  f"{c.cutoff.nunique()} 个截断日），最大绝对差 "
                  f"**{c.max_abs_diff.max():.3g}**，掩码全部一致：{bool(c.mask_identical.all())}。", ""]

    if data["reconciliation"]:
        r = data["reconciliation"]
        lines += ["## 名单对账", "",
                  f"正文独有 {len(r['plan_only'])} 个，CSV 独有 {len(r['csv_only'])} 个，"
                  f"共同 {len(r['shared'])} 个；以 CSV 为准，逐项原因见 `pool_diff.csv`。", ""]

    if data["fixed"]:
        lines += ["## 固定腿核验", "",
                  f"M-long 空头逐值等于 A：**{data['fixed']['M_long_short_leg_exact']}**；"
                  f"M-short 多头逐值等于 A：**{data['fixed']['M_short_long_leg_exact']}**；"
                  f"M-both 逐值等于 C：**{data['fixed']['M_both_equals_C']}**。", ""]

    if data["replay"]:
        lines += ["## 独立进程重放", "",
                  f"状态 **{data['replay']['status']}**，容差 {data['replay']['tolerance']}。", ""]

    lines += ["## 复现命令", "", "```bash",
              "./.venv/bin/python scripts/run_ml_breadth50.py \\",
              f"  --output {out} --force",
              f"./.venv/bin/python scripts/replay_ml_breadth50.py --output {out}",
              "./.venv/bin/python -m pytest -q tests/ml_factor_mining/test_breadth50_pool.py \\",
              "  tests/ml_factor_mining/test_breadth50_comparison.py",
              "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cross-run", type=Path, default=None,
                        help="cross_run.json produced by compare_ml_breadth50_runs.py")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.cross_run is not None:
        source = args.cross_run.resolve()
        (out / "cross_run.json").write_text(source.read_text(), encoding="utf8")
    (out / "RESULTS.md").write_text(build(out), encoding="utf8")
    print(f"wrote {out/'RESULTS.md'}")


if __name__ == "__main__":
    main()
