"""Summarize the frozen experiment outputs and record artifact hashes."""
from pathlib import Path

import pandas as pd

from Reinforcement_Learning import runner
from .common import ARMS, FOLDS


def report(out):
    dynamic = runner.load(out / "dynamic/results.json")
    contrasts = runner.load(out / "contrasts.json")
    run = [runner.load(out / fold / "generated.json") for fold, *_ in FOLDS]
    frozen = [runner.load(out / fold / "frozen.json") for fold, *_ in FOLDS]
    verified = [runner.load(out / fold / "checks.json") for fold, *_ in FOLDS]
    quarter = pd.read_csv(out / "dynamic/quarterly_contrasts.csv", index_col=0)
    complete = quarter.iloc[:7]
    wins = int(complete["C-A"].gt(0).sum())
    dd = max(dynamic["annual"][role]["A"]["max_drawdown"] - dynamic["annual"][role]["C"]["max_drawdown"]
             for role in ("validation", "test"))
    effect = dynamic["contrasts"]["10"]["C-A"]
    passes = effect["mean"] >= 2 and effect["low90"] > 0 and wins >= 4 and dd <= .02
    lines = ["# DFQ 三项改进的实证对照", "",
             "五日持有 · 2024 至 2026 已曝光历史 · 每边手续费 5 bp、滑点 10 bp，计入资金费", "",
             "## 动态权重", "",
             "| 期间 | 组别 | 净 bp/日 | Pearson IC | RankIC | 最大回撤 | 活跃调仓 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for role, year in (("validation", 2025), ("test", 2026)):
        for arm, summary in dynamic["annual"][role].items():
            lines.append(f"| {year} | {arm} | {summary['net_bp']:+.2f} | {summary['ic']:+.5f} | "
                         f"{summary['rank_ic']:+.5f} | {summary['max_drawdown']:.2%} | {summary['active_targets']} |")
    lines += ["", "A 为初始固定权重，B 为连续缩权，C 另含停用、恢复与集中度约束。"
              " 2026 数据结算至 12 月 12 日。", "",
              "| 净收益比较 | bp/日 | 90% 联合区间 | 去掉最佳月 bp/日 |",
              "|---|---:|---:|---:|"]
    for name, item in dynamic["contrasts"]["10"].items():
        lines.append(f"| {name} | {item['mean']:+.2f} | [{item['low90']:+.2f}, {item['high90']:+.2f}] | "
                     f"{dynamic.get('without_best_month', {}).get(name, float('nan')):+.2f} |")
    lines += ["", f"C−A 在 {wins}/7 个完整季度为正，最大年度回撤恶化幅度为 {max(0, dd):.2%}。"
              f" 预登记晋级结果为 **{'通过' if passes else '未通过'}**。", "",
              "## 滚动筛选与独立池", "",
              "| 折 | 外层信号起点 | 结算截止 | 成熟日 | PPO / 随机完成公式 | 滚动 / 独立检验族 | PPO / 随机滚动入选 | PPO / 随机独立入选 |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for (fold, _, start, end), bank, choice, check in zip(FOLDS, run, frozen, verified, strict=True):
        searches = [sum(b["summary"]["completed_formulas"] for b in bank["banks"] if b["arm"] == arm)
                    for arm in ARMS]
        rolling = [sum(len(v) for key, v in choice["rolling"].items() if key.startswith(arm + "_"))
                   for arm in ARMS]
        independent = [len(choice["independent"][arm]["E"]) for arm in ARMS]
        families = [choice["screening"][key]["family"] for key in ("rolling", "independent")]
        fmt = lambda sequence: " / ".join(map(str, sequence))
        lines.append(f"| {fold} | {start.date()} | {end.date()} | {check['mature_dates']} | {fmt(searches)} | "
                     f"{fmt(families)} | {fmt(rolling)} | {fmt(independent)} |")
    lines += ["", "| 预登记比较 | bp/日 | 90% 联合区间 | 正收益折 | 去掉最佳折 bp/日 | 80% 检出阈值 |",
              "|---|---:|---:|---:|---:|---:|"]
    for family in contrasts.values():
        for name, item in family["intervals"]["10"].items():
            wins = sum(x > 1e-10 for x in family["quarterly"][name].values())
            lines.append(f"| {name} | {item['mean']:+.2f} | [{item['low90']:+.2f}, {item['high90']:+.2f}] | "
                         f"{wins}/6 | {family['without_best_fold'][name]:+.2f} | {item['mde80']:.2f} |")
    roll = contrasts["rolling"]
    ind = contrasts["independent"]
    metrics = pd.read_csv(out / "fold_metrics.csv")
    residual_positive = int(metrics.loc[metrics.arm.eq("dfq_F"), "pearson_on_shared_days"].gt(0).sum())

    def exceeds(family, comparison, floor=0):
        result = family["intervals"]["10"][comparison]
        return result["mean"] >= floor and result["low90"] > 0

    roll_pass = (exceeds(roll, "P2-A", 2) and exceeds(roll, "P2-P1")
                 and sum(x > 0 for x in roll["quarterly"]["P2-A"].values()) >= 4)
    independent_pass = (exceeds(ind, "PPO F-A", 2) and residual_positive >= 4
                        and sum(x > 0 for x in ind["quarterly"]["PPO F-A"].values()) >= 4)
    lines += ["", f"滚动 PPO 筛选晋级 **{'通过' if roll_pass else '未通过'}**。"
              f" 独立 PPO 池晋级 **{'通过' if independent_pass else '未通过'}**，"
              f" 六折中残差 IC 正向 {residual_positive} 折。"
              f" PPO 相对随机的滚动筛选优势 **{'达到门槛' if exceeds(roll, 'P2-R2') else '未达到门槛'}**。"]
    lines += ["", "P1 和 R1 按训练 IC 取每个种子的前十条。P2 和 R2 加入内层多重比较、稳定性与成本门槛。"
              " F 为去重后独立池与五式的风险预算组合。独立池为空的折按五式记账，零差值保留在区间内。"
              " 检出阈值为零且所有折差值为零时，反映两条受检持仓路径相同。", "",
              "逐季账户各自起始与结清。每个对照族同步重采样 10 日块 10,000 次，给出 90% 联合区间。"
              " 另存 5、20 日块敏感性。折内候选按日历月裁切，标签必须在各月内结算。", "",
              "## 验证与复跑", "",
              f"- 逐折复建截断前缀并验证分数缺失位置、数值与目标持仓。"
              f" 六折最大分数偏差为 {max(max(c['max_abs_score_differences'].values()) for c in verified):.3g}，"
              f" 完整账户 {sum(c['accounts'] for c in verified)} 个。",
              "- 动态组在三个日期截断，固定基准的逐日 IC 与日净收益对照原实验。"
              " 分数使用当日可见面板。动态权重仅使用上月末已结算的标签。",
              "- [动态权重明细](dynamic/results.json) · [每折净收益与风险](fold_metrics.csv)"
              " · [全部区间与折内差值](contrasts.json) · [产物哈希](SHA256SUMS)", "",
              "从仓库根目录设定 $RUN 为新的运行目录。", "",
              "```sh",
              "export PYTHONPATH=. VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
              './.venv/bin/python -m Reinforcement_Learning.dfq_robustness.generate "$RUN" --workers 2',
              './.venv/bin/python -m Reinforcement_Learning.dfq_robustness.dynamic "$RUN/dynamic"',
              './.venv/bin/python -m Reinforcement_Learning.dfq_robustness.evaluate "$RUN" --workers 1',
              './.venv/bin/python -m Reinforcement_Learning.dfq_robustness.report "$RUN"',
              "```", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    with (out / "SHA256SUMS").open("w") as manifest:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                manifest.write(f"{runner.digest(path)}  {path.relative_to(out)}\n")


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
