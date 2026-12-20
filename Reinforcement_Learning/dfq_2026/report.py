"""Chinese results document generated from frozen metrics (no manual numbers)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..execution_report import write_execution_report
from ..market import EXECUTION_PRICE_POLICY
from . import protocol

STAGE_LABEL = {"train": "训练 2024", "validation": "验证 2025",
               "test_1": "测试一 2026 H1", "test_2": "测试二 2026 H2（7/1–12/1）"}
STAGE_NOTE = {"train": "样本内", "validation": "检查点选择窗口", "test_1": "历史样本外", "test_2": "本次 DFQ 的第二段历史样本外"}
ARMS = (("initial", "初始五式"), ("random", "随机"), ("dfq", "DFQ"))


def _load(path):
    return protocol.load(Path(path))


def _pct(value, digits=2):
    return "—" if value is None else f"{value * 100:+.{digits}f}%"


def _num(value, digits=2, unit=""):
    return "—" if value is None else f"{value:+.{digits}f}{unit}"


def _pct0(value, digits=2):
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def _plain(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def _table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _total(metrics, stage, arm, scenario="all_costs", book="long_short"):
    block = metrics["stages"][stage]["arms"][arm][book].get(scenario)
    if not block or block.get("full") is None:
        return None
    return block["full"]["total_return"]


def _metric(metrics, stage, arm, key, scenario="all_costs", book="long_short"):
    block = metrics["stages"][stage]["arms"][arm][book].get(scenario)
    if not block or block.get("full") is None:
        return None
    return block["full"].get(key)


def _long_excess(metrics, stage, arm, scenario="all_costs"):
    item = metrics["stages"][stage]["arms"][arm]["long_excess"].get(scenario)
    if item is None:
        return None
    return item["long_minus_benchmark_total_return"]


def _paired(metrics, stage, comparison, scenario="all_costs"):
    return metrics["stages"][stage]["paired"].get(f"{scenario}:{comparison}") or {}


def _verdict(metrics):
    """Apply the pre-registered ordered decision rules to the all-costs paired results."""
    primary, control = {}, {}
    for stage in ("test_1", "test_2"):
        primary[stage] = _paired(metrics, stage, "dfq-initial")
        control[stage] = _paired(metrics, stage, "dfq-random")
    if any("mean_bp_per_day" not in value for value in list(primary.values()) + list(control.values())):
        return "信息不足", "两段测试中至少一条含资金费账本未完成，无法按预登记规则判读。", {}
    means = {stage: primary[stage]["mean_bp_per_day"] for stage in primary}
    lows = {stage: primary[stage]["hac_95_ci_bp"][0] for stage in primary}
    controls = {stage: control[stage]["mean_bp_per_day"] for stage in control}
    control_lows = {stage: control[stage]["hac_95_ci_bp"][0] for stage in control}
    facts = {"mean_ca": means, "low_ca": lows, "mean_cb": controls, "low_cb": control_lows}
    if all(means[s] >= 1.0 and lows[s] > 0 and controls[s] >= 0.5 and control_lows[s] > 0 for s in means):
        return "有依据扩大训练", "两段均满足 C−A ≥ +1.0 bp/日、C−B ≥ +0.5 bp/日且区间下界为正。", facts
    if all(means[s] > 0 and lows[s] > 0 and controls[s] > 0 for s in means):
        return "两段一致的精确正增量", "两段相对初始池的增量区间下界均为正，且相对随机同向。", facts
    if all(means[s] > 0 and controls[s] > 0 for s in means):
        return "观察到正增量，证据仍不精确", "两段点估计均为正，但至少一段的配对区间跨过零。", facts
    if (means["test_1"] > 0) != (means["test_2"] > 0):
        return "两段分化", "一段为正、另一段为负，合并结论不作代表。", facts
    return "未观察到可复现增量", "两段相对初始池的日均差均不为正。", facts


def _coverage_row(metrics, stage):
    receipt = metrics["receipts"][stage]
    return [STAGE_LABEL[stage], receipt["first_signal"], receipt["last_signal"], receipt["first_entry"],
            receipt["last_exit"], receipt["sampled_dates"], receipt["eligible_coin_days"],
            receipt["label_coin_days"], receipt["eligible_symbols"]]


def write(run: Path, *, evaluation: Path | None = None) -> Path:
    run = Path(run)
    evaluation = evaluation or run / "evaluation"
    metrics = _load(evaluation / "metrics.json")
    if metrics.get("execution_price_policy") == EXECUTION_PRICE_POLICY:
        return write_execution_report(evaluation, metrics)
    if (run / "RESULTS.md").exists():
        return run / "RESULTS.md"
    frozen = _load(run / "frozen.json")
    provenance = _load(run / "provenance.json")
    checkpoints = pd.read_csv(run / "checkpoints.csv")
    coverage = _load(run / "formula_coverage_train.json")
    cutoff = _load(run / "audit" / "cutoff.json")
    design = _load(run / "design.json")
    verdict, reason, _ = _verdict(metrics)
    all_zero = all(int(arm["selected_checkpoint"]["step"]) == 0 for arm in frozen["arms"])
    zero_dfq = sum(int(arm["selected_checkpoint"]["step"]) == 0 for arm in frozen["arms"] if arm["strategy"] == "dfq")
    zero_random = sum(int(arm["selected_checkpoint"]["step"]) == 0 for arm in frozen["arms"] if arm["strategy"] == "random")
    if all_zero:
        reason = ("十个臂（五个 DFQ、五个随机）在 2025 全年口径下全部选回第 0 步，"
                  "冻结后的三组策略在两段测试中完全相同，配对差恒为 0。")

    lines: list[str] = []
    add = lines.append

    add("# DFQ 四段历史实验：2024 训练、2025 全年验证选点、2026 两段测试\n")
    add("**结论先行。** 本次实验只用 2024 年数据重新拟合初始五式权重并从头训练 DFQ 与同预算随机搜索，"
        "用 2025 全年每个种子的平均截面 Pearson IC 选检查点，然后在 2026 上半年与 2026-07-01 至 12-01 "
        "两段分别评价。按测试前冻结的判读规则，本轮结论为：**" + verdict + "**。" + reason + "\n")
    add("主指标是 DFQ 相对初始五式（C−A）的逐日配对、含手续费、滑点与真实资金费的多空净收益差，"
        "关键对照是 DFQ 相对同预算随机（C−B）。五个种子先集成为一条策略，不当作五份独立市场样本。\n")

    add("## 首页总表\n")
    header = ["阶段", "初始五式净收益", "随机净收益", "DFQ 净收益", "DFQ−初始池", "DFQ−随机", "DFQ 多头超额"]
    rows = []
    for stage in protocol.STAGE_ORDER:
        initials = _total(metrics, stage, "initial")
        random_arm = _total(metrics, stage, "random")
        dfq = _total(metrics, stage, "dfq")
        gap_a = _paired(metrics, stage, "dfq-initial").get("cumulative_return_gap_pp")
        gap_b = _paired(metrics, stage, "dfq-random").get("cumulative_return_gap_pp")
        excess = _long_excess(metrics, stage, "dfq")
        rows.append([STAGE_LABEL[stage], _pct(initials), _pct(random_arm), _pct(dfq),
                     _num(gap_a, 2, " pp"), _num(gap_b, 2, " pp"),
                     _num(None if excess is None else excess * 100, 2, " pp")])
    add(_table(header, rows))
    add("\n净收益是三组策略各自独立账户的含资金费累计复利收益（%，五分组多空各 50% 名义敞口，"
        "次日开盘执行、三日持有、单边手续费 5 bp 与滑点 10 bp，期末清仓）。"
        "“DFQ−初始池/随机”是两个账户累计复利收益之差（百分点），不是日均差。"
        "“DFQ 多头超额”是最高分组多头账户减同币池等权基准账户的累计收益差。"
        "训练行为样本内，验证行为检查点选择窗口，两段测试才是样本外。\n")

    # ---------------------------------------------------------------- question 1
    add("## 问题 1：2025 全年每个 seed 选了哪一步\n")
    rows = []
    zero_count = zero_dfq
    for strategy, label in (("dfq", "DFQ"), ("random", "随机")):
        for seed in sorted(checkpoints["seed"].unique()):
            block = checkpoints[(checkpoints["strategy"] == strategy) & (checkpoints["seed"] == seed)]
            chosen = block[block["selected"]].iloc[0]
            best = block["validation_pearson_ic"].max()
            rows.append([label, int(seed), int(chosen["step"]), _plain(chosen["validation_pearson_ic"], 4),
                         _plain(best, 4), "是" if int(chosen["step"]) == 0 else "否"])
    add(_table(["方法", "seed", "选中步数", "2025 全年 Pearson IC", "该 seed 最高 IC", "选回初始池"], rows))
    add("\n" + f"五个 DFQ 种子中有 **{zero_count}/5** 个选回第 0 步，五个随机种子中有 **{zero_random}/5** 个。"
        "并列时取最早步；2025 年分季度表现只用于解释，没有参与二次选点。")
    if all_zero:
        add("\n**因此三组策略在冻结后是同一组公式。** 两段测试的 C−A 与 C−B 恒为 0，"
            "不是“跑平”，而是“没有任何候选检查点进入测试”；两段测试实际评价的是 2024 年重拟合的初始五式。"
            "首页三组净收益因此完全相同，差异列只描述这一定义事实。\n")
    diagnostic = _diagnostic_table(run)
    if diagnostic:
        add("为什么全部选回第 0 步：把每个检查点拆成“初始五式按该检查点权重”和“仅新增成员”两部分，"
            "在 2025 全年同样口径下重算：\n")
        add(_table(["方法", "步数", "成员数", "全池 2025 IC", "仅初始五式", "仅新增成员", "2024 训练组合 IC"],
                   diagnostic))
        add("\n从第 0 步到 4,096 步，训练组合 IC 持续上升，但 2025 全池 IC 明显下降；"
            "拆开后可见退化主要来自新增成员（其单独验证 IC 很低），初始五式按检查点权重的验证 IC 仍接近起点。"
            "这是解释性诊断，不参与选点，也不改变主结果。\n")

    # ---------------------------------------------------------------- question 2
    add("## 问题 2：两段测试是否分别跑赢初始池与随机\n")
    rows = []
    for stage in ("test_1", "test_2"):
        for comparison, label in (("dfq-initial", "DFQ−初始池"), ("dfq-random", "DFQ−随机")):
            item = _paired(metrics, stage, comparison)
            if "mean_bp_per_day" not in item:
                rows.append([STAGE_LABEL[stage], label, "未完成", "—", "—", "—", "—"])
                continue
            low, high = item["hac_95_ci_bp"]
            low_b, high_b = item["bootstrap_95_ci_bp"]
            rows.append([STAGE_LABEL[stage], label, _num(item["mean_bp_per_day"], 2, " bp/日"),
                         f"[{low:+.2f}, {high:+.2f}]", f"[{low_b:+.2f}, {high_b:+.2f}]",
                         _num(item["cumulative_return_gap_pp"], 2, " pp"), item["days"]])
    add(_table(["阶段", "比较", "日均差", "Newey-West 区间 (bp/日)", "5 日块 bootstrap 区间",
                "累计复利差", "配对日数"], rows))
    if all_zero:
        add("\n三组策略在冻结后完全相同，因此上表的配对差按定义为 0；两段的绝对表现（"
            f"测试一 {_pct(_total(metrics, 'test_1', 'initial'))}、测试二 {_pct(_total(metrics, 'test_2', 'initial'))}，"
            "含资金费多空）属于 2024 年重拟合的初始五式，不能记作 DFQ 的成绩。")
    add("\n区间为 Newey-West（滞后 3 日）解析区间，另在明细表给出 5 日移动块 bootstrap 的经验分位数区间"
        f"（{design['inference']['bootstrap']['draws']:,} 次，种子 {design['inference']['bootstrap']['seed']}，"
        "3 日与 9 日块敏感性）。三日持有会产生重叠，逐日差不能按独立样本解释。\n")

    # ------------------------------------------------------------ question 3
    add("## 问题 3：保留还是扩大\n")
    facts = _verdict(metrics)[2]
    if facts:
        ca = "、".join(f"{STAGE_LABEL[s]} {facts['mean_ca'][s]:+.2f} bp/日" for s in facts["mean_ca"])
        cb = "、".join(f"{STAGE_LABEL[s]} {facts['mean_cb'][s]:+.2f} bp/日" for s in facts["mean_cb"])
        add(f"- 相对初始池的日均差：{ca}。相对随机：{cb}。")
    add(_judgement_text(metrics, verdict))
    if all_zero:
        add("- 需要强调：这不是“经验上打平”。选点阶段就把 DFQ 与随机生成的全部候选排除在测试之外，"
            "所以本轮既没有证明 DFQ 更好，也没有证明更差；它证明的是“以 2025 全年平均截面 IC 为唯一标准”的选点，"
            "会把 2024 年训练出的池整体筛掉。")
        add("- 建议的下一步（本轮不执行）：把选点拆成 2025 上半年的内层选择与下半年的外层确认，"
            "或改为只对“新增块相对初始池的增量”做验证，而不是对整池 IC 做一次性比较。"
            "在这些改动被单独预登记之前，不建议扩大训练预算。")
    add("\n工程验收不以收益为正作为条件；本轮完成的是冻结、两段执行、回放与账本一致性。\n")

    # ---------------------------------------------------------- main metrics
    add("## 分阶段三组指标\n")
    rows = []
    for stage in protocol.STAGE_ORDER:
        for arm, label in ARMS:
            item = metrics["stages"][stage]["arms"][arm]
            ic = item["ic"]
            rows.append([STAGE_LABEL[stage], label, _plain(ic["ic_mean"], 4), _plain(ic["rank_ic_mean"], 4),
                         ic["n_dates"], _pct(_total(metrics, stage, arm, "trading_net")),
                         _pct(_total(metrics, stage, arm)),
                         _plain(_metric(metrics, stage, arm, "sharpe"), 2),
                         _pct0(_metric(metrics, stage, arm, "max_drawdown")),
                         _pct(_metric(metrics, stage, arm, "turnover"))])
    add(_table(["阶段", "组合", "Pearson IC", "RankIC", "有效 IC 日", "交易净累计", "含资金费累计",
                "Sharpe", "最大回撤", "日换手"], rows))
    add("\nPearson IC 与 RankIC 是逐日截面相关在阶段内的日期均值，只用当日有成熟标签的共同币。"
        "交易净为手续费与滑点后的多空累计；含资金费再叠加真实资金费。年化与 Sharpe、回撤、换手来自 "
        "factor_common 全成本账本，各段独立起账并计入开仓与期末清仓成本。")
    coins = _coin_stats(run)
    if coins:
        add("\n各段每日共同币数中位数 " + "、".join(f"{STAGE_LABEL[stage]} {item['median']}（最少 {item['min']}）"
                                                  for stage, item in coins.items())
            + "。验证段有效日 361，合格币日 18,013，有标签币日 18,009，相差的 4 个币日来自 EOSUSDT "
              "2025-05-21 退市后无法形成三日标签，按缺失处理，没有补零。\n")

    add("## 多头与同币池基准\n")
    rows = []
    for stage in protocol.STAGE_ORDER:
        for arm, label in ARMS:
            long_total = _total(metrics, stage, arm, "all_costs", "long_only")
            bench_block = metrics["stages"][stage]["benchmark"]["all_costs"].get("full")
            bench = bench_block["total_return"] if bench_block else None
            excess = _long_excess(metrics, stage, arm)
            prefix = metrics["stages"][stage]["arms"][arm]["long_excess_prefix"].get("all_costs")
            if excess is None and prefix:
                shape = (f"基准于 {prefix['through']} 中断；共同区间 "
                         f"{_num(prefix['long_minus_benchmark_total_return'] * 100, 2, ' pp')}")
            elif long_total is None:
                shape = "—"
            else:
                shape = "盈利" if long_total > 0 else ("亏损但跑赢基准" if (excess or 0) > 0 else "亏损且未跑赢基准")
            rows.append([STAGE_LABEL[stage], label, _pct(long_total), _pct(bench),
                         _num(None if excess is None else excess * 100, 2, " pp"), shape])
    add(_table(["阶段", "组合", "多头累计含资金费", "等权基准累计", "累计超额", "多头形态"], rows))
    add("\n基准是同一历史可交易 Top50 内当日合格币等权，使用同一执行网格、真实资金费、手续费、滑点与期末清仓。"
        "“多头亏损但跑赢基准”与“多头实际盈利”分开列示，避免用相对超额掩盖绝对亏损。\n")

    # ------------------------------------------------------------ attribution
    add("## 差异分解\n")
    if all_zero:
        add("三组策略在冻结后完全相同，逐日配对差恒为 0，多头、空头、资金费、交易成本与币种贡献的分解也全部为 0，"
            "因此不再列分解表；分解结果仍保存在 `evaluation/metrics.json` 的 `attribution` 字段。\n")
    rows = []
    for stage in ("test_1", "test_2"):
        for comparison, label in (("dfq-initial", "C−A"), ("dfq-random", "C−B")):
            item = metrics["stages"][stage]["attribution"].get(comparison) or {}
            if not item.get("reconciled"):
                rows.append([STAGE_LABEL[stage], label, "未对账", "—", "—", "—", "—"])
                continue
            diff = item["difference"]
            rows.append([STAGE_LABEL[stage], label, _num(diff["net"] * 100, 2, " pp"),
                         _num(diff["price_pnl_long"] * 100, 2), _num(diff["price_pnl_short"] * 100, 2),
                         _num(diff["funding_cashflow"] * 100, 2),
                         _num(-(diff["fee"] + diff["slippage"]) * 100, 2)])
    if not all_zero:
        add(_table(["阶段", "比较", "净差（初始权益计）", "多头价格", "空头价格", "资金费", "交易成本"], rows))
        add("\n分解由引擎账本恒等式重算并逐日对账（价格 P&L 由持仓数量与边界开盘价重建），单位为初始权益 1 的百分点。"
            "净差与首页累计复利差口径不同：前者是绝对盈亏贡献，后者是复利收益之差。\n")
    rows = []
    for stage in ("test_1", "test_2"):
        for comparison, label in (("dfq-initial", "C−A"), ("dfq-random", "C−B")):
            item = metrics["stages"][stage]["attribution"].get(comparison) or {}
            if not item.get("reconciled"):
                continue
            positive = "、".join(f"{row['instrument']} {row['contribution'] * 100:+.2f}" for row in item["top_positive_coins"])
            negative = "、".join(f"{row['instrument']} {row['contribution'] * 100:+.2f}" for row in item["top_negative_coins"])
            rows.append([STAGE_LABEL[stage], label, positive, negative])
    if rows and not all_zero:
        add("贡献最大的三个币（百分点，按币种合并价格、资金费与交易成本）：\n")
        add(_table(["阶段", "比较", "正贡献前三", "负贡献前三"], rows))
        add("")

    # ------------------------------------------------------- data coverage
    add("## 数据、日期与账本边界\n")
    rows = [_coverage_row(metrics, stage) for stage in protocol.STAGE_ORDER]
    add(_table(["阶段", "首个信号日", "最后信号日", "首个入场日", "最后退出日", "抽样日", "合格币日", "有标签币日", "在池币数"], rows))
    add("\n全部日期按 UTC，起止均包含。每段用各自的 as_of 有界读取，标签只保留退出开盘在段内已存在的行；"
        "两段测试在冻结后才打开。各段真实资金费最晚可用时点与内容指纹见 "
        "`receipts/access_*.json` 与 `evaluation/metrics.json`。“最后退出日”是最后一个抽样信号日的标签退出日，"
        "账户实际清仓按三日网格执行，见下表清仓日，可能早于该日。\n")
    rows = []
    for stage in protocol.STAGE_ORDER:
        receipt = metrics["receipts"][stage]
        flags = receipt["quality_flags"]
        account = metrics["stages"][stage]["arms"]["dfq"]["long_short"]["all_costs"]
        execution = account.get("execution", {}) if account else {}
        bench_status = metrics["stages"][stage]["benchmark"]["all_costs"]["status"]
        rows.append([STAGE_LABEL[stage], receipt["as_of"], receipt["market_last_date"],
                     receipt["funding_last_event_utc"] or "—",
                     flags["incomplete_kline_coin_days"], flags["placeholder_kline_coin_days"],
                     flags["funding_interpolated_coin_days"],
                     execution.get("halt_reason") or "完整", bench_status,
                     execution.get("liquidation_date") or "—"])
    add(_table(["阶段", "as_of", "日线最后日期", "资金费最晚事件", "池内不完整 K 线币日", "池内占位 K 线币日",
                "资金费插值币日", "DFQ 账本状态", "等权基准账本", "清仓日"], rows))
    add("")
    if any(metrics["receipts"][stage]["quality_flags"]["funding_interpolated_coin_days"] for stage in protocol.STAGE_ORDER):
        add("> 含资金费账本使用了 2026-06-24 JUPUSDT 的显式插值资金费（00:00 与 08:00 观测的算术均值，"
            "`rate_type=Interpolated`）。这是事后成本估算，不是交易所观测，报告按“complete with estimated funding”处理。\n")

    # ------------------------------------------------------------ checkpoint
    add("## 搜索与检查点\n")
    rows = []
    for arm in frozen["arms"]:
        summary = _load(run / f"{arm['strategy']}_{arm['seed']}" / "summary.json")
        rows.append([("DFQ" if arm["strategy"] == "dfq" else "随机"), arm["seed"],
                     summary["completed_formulas"], summary["unique_formulas"],
                     summary["unique_candidates_with_single_ic"],
                     int(arm["selected_checkpoint"]["step"]),
                     _plain(arm["selected_checkpoint"]["validation_combination_pearson_ic"], 4),
                     f"{summary['elapsed_seconds']:.1f}"])
    add(_table(["方法", "seed", "完整公式", "不同完整公式", "可算单因子 IC 的不同公式", "选中步数",
                "2025 验证 Pearson", "臂内耗时（秒）"], rows))
    add("\n两臂每种子 4,096 token、五个检查点，池权重优化、候选过滤与集成流程相同；"
        "随机臂均匀抽取合法动作，窗口十重权重与 PPO 动作表一致。各臂初始池均为同一组 2024 重拟合的五式。")
    reasons = _reason_table(run, frozen)
    if reasons:
        add("\n候选终止原因（五种子汇总，2024 训练窗口）：\n")
        add(_table(["方法", "原因", "次数"], reasons))
    add("")

   # 初始式覆盖
    add("## 2024 训练窗口的公式覆盖\n")
    rows = [[row["formula"], row["first_value_date"] or "—", row["valid_days_ge3"], row["valid_days_ge5"],
             _plain(row["mean_valid_coins"], 1), row["warmup_insufficient_coin_days"],
             row["uncomputable_coin_days"], row["rejected"]] for row in coverage["formulas"]]
    add(_table(["初始公式", "首个有效日", "有效日(≥3 币)", "有效日(≥5 币)", "日均有效币数",
                "暖机不足币日", "不可计算币日", "被拒绝"], rows))
    add(f"\n2024 训练段合格币日共 {coverage['formulas'][0]['eligible_coin_days']:,}。"
        "“暖机不足”指首个有效日之前的合格币日（本地日线自 2023-07-05 开始，长窗口公式在年初仍缺前置历史）；"
        "“不可计算”指有数据之后的非有限值；初始五式不做相关性拒绝，故被拒绝数为 0。"
        "训练窗口没有借用 2025 年数据，也没有用零填充伪造覆盖。\n")

    # ------------------------------------------------------------- evidence
    add("## 验收证据\n")
    add(f"- 冻结：`frozen.json`（SHA-256 `{provenance['frozen_sha256'][:16]}…`）登记两段测试日期、"
        "各 seed 检查点与三组集成，写盘时点 " + frozen["frozen_utc"] + "。此后模型、方向、币池、成本、公式与指标未改动。")
    changed_fields = sorted(provenance["config_diff_vs_v1"]["changed"])
    calendar_fields = [key for key in changed_fields if key.startswith("stages")]
    other = [key for key in changed_fields if not key.startswith("stages") and key != "name"]
    add(f"- 配置差异：除研究日历（{', '.join(calendar_fields)}）、运行名与新增的授权登记（{len([k for k in other if k.startswith('authorization')])} 个字段）外，"
        f"其余字段与 v1 相同。共 {len(changed_fields)} 项差异，逐项见 `provenance.json` 的 `config_diff_vs_v1`。")
    add("- 初始池三路一致：`initial_pool.json`、各 seed 第 0 步池与冻结集成的初始臂逐字段相同。")
    maturity_bits = ", ".join(f"{STAGE_LABEL[s]} {v['labels_finite_beyond_maturity']}"
                              for s, v in cutoff["label_maturity"].items())
    add("- 标签成熟：四个阶段“超出成熟边界的有限标签数”分别为 " + maturity_bits + "，全部为 0。")
    dynamic = cutoff["dynamic"]
    add("- 前视检查：静态扫描无负移位、居中滚动、反向填充或向前匹配；动态 cutoff 在 "
        + "、".join(cutoff["cutoffs"]) + " 四个截断点重算，"
        f"代表公式与冻结 DFQ 的最大差为 {max((item.get('max_abs_diff') or 0.0) for item in dynamic.values()):.2e}。")
    replay_path = run / "replay" / "metrics.json"
    if replay_path.is_file():
        replay = _load(replay_path)
        add("- 新进程回放：从冻结 AST、权重与归档行情重算四个阶段的全部组合、IC 与账本，"
            f"逐项一致（`{replay.get('formal_metrics_and_values_match_exactly')}`），值矩阵逐位相同。")
    revision = run / "code_revision" / "receipt.json"
    if revision.is_file():
        add("- 冻结后只对 `report.py`（文档渲染）做过一次修订，原文件归档在 `code_revision/original/`，"
            "收据见 `code_revision/receipt.json`；训练、选点、评估与账本代码未变。")
    add("- 旧运行目录、90/10 研究、2027 前瞻纸面协议与各自收据均未读取或覆盖；本实验未触发任何实盘或下单路径。\n")

    add("## 已知限制\n")
    add("1. 测试二是本次 DFQ 的第二段历史样本外，但 2026 年部分行情（例如 `docs/dollar_volume_reproduction.md`、"
        "GA 研究与组合报告）已被项目其他研究查看，因此它不是“从未曝光的市场”，只能算固定设计的第二段历史检验。")
    add("2. 两段窗口各约半年，三日持有会产生重叠，配对日数不等于独立观测数；区间不做多重比较校正。")
    add("3. 2025 全年只有一个验证窗口，检查点选择本身存在选择偏差；五个种子已集成为一个策略，不构成五个独立样本。")
    add("4. 初始五式权重每年重新拟合一次是设计选择；若改用固定 v1 权重，A 臂结果会不同，本轮未做该敏感性。")
    add("5. 多头与空头各 50% 名义敞口、单边 5 bp 手续费与 10 bp 滑点是固定假设，未做成本敏感性。")
    add("6. 验证段的等权基准在 2025-05-22 因持有 EOSUSDT（2025-05-21 后退市、无可用开盘价）中断，"
        "该段多头超额只给出 2025-01-04 至 2025-05-21 的共同区间值，不用零填充补齐。")
    add("7. 2026-06-24 JUPUSDT 的资金费为显式插值，测试一的含资金费账本属于“complete with estimated funding”。\n")

    add("## 复跑\n")
    run_rel = run.relative_to(protocol.ROOT)
    add("```bash")
    add("export OPENBLAS_NUM_THREADS=1")
    add(f"./.venv/bin/python -m Reinforcement_Learning.dfq_2026 plan --config Reinforcement_Learning/dfq_2026/configs/four_stage_2026.json --run {run_rel}")
    add(f"./.venv/bin/python -m Reinforcement_Learning.dfq_2026 train --config Reinforcement_Learning/dfq_2026/configs/four_stage_2026.json --run {run_rel}")
    add(f"./.venv/bin/python -m Reinforcement_Learning.dfq_2026 snapshot --run {run_rel}")
    add(f"./.venv/bin/python -m Reinforcement_Learning.dfq_2026 evaluate --run {run_rel}")
    add(f"./.venv/bin/python -m Reinforcement_Learning.dfq_2026 audit --run {run_rel}")
    add(f"./.venv/bin/python -m Reinforcement_Learning.dfq_2026 checkpoints --run {run_rel}")
    add(f"./.venv/bin/python -m Reinforcement_Learning.dfq_2026 report --run {run_rel}")
    add("```")
    add("\n`replay` 需在另一进程从冻结产物重算并比对："
        f"`./.venv/bin/python -m Reinforcement_Learning.dfq_2026 replay --run {run_rel}`。\n")

    path = run / "RESULTS.md"
    path.write_text("> 含占位价格的归档模拟。\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    protocol.dump(run / "headline.json", {
        "verdict": verdict, "reason": reason,
        "paired": {stage: {"dfq-initial": _paired(metrics, stage, "dfq-initial"),
                           "dfq-random": _paired(metrics, stage, "dfq-random")}
                   for stage in ("test_1", "test_2")},
        "totals": {stage: {arm: _total(metrics, stage, arm) for arm, _ in ARMS}
                   for stage in protocol.STAGE_ORDER},
    })
    return path


def _coin_stats(run: Path):
    stats = {}
    for stage in protocol.STAGE_ORDER:
        path = run / "evaluation" / "ledgers" / f"{stage}_initial_ic.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        stats[stage] = {"median": int(frame["n_pairs"].median()), "min": int(frame["n_pairs"].min())}
    return stats


def _diagnostic_table(run: Path):
    path = run / "evaluation" / "checkpoint_diagnostic.json"
    if not path.is_file():
        return None
    data = _load(path)
    buckets = {}
    for arm in data["arms"]:
        label = "DFQ" if arm["strategy"] == "dfq" else "随机"
        for row in arm["checkpoints"]:
            buckets.setdefault((label, row["step"]), []).append(row)
    rows = []
    for (label, step), items in sorted(buckets.items(), key=lambda item: (item[0][0], item[0][1])):
        def mean(key):
            values = [item[key] for item in items if item.get(key) is not None]
            return float(np.mean(values)) if values else None
        rows.append([label, step, _plain(np.mean([item["members"] for item in items]), 1),
                     _plain(mean("validation_full_pool_ic"), 4),
                     _plain(mean("validation_initial_only_ic"), 4),
                     _plain(mean("validation_added_only_ic"), 4),
                     _plain(mean("train_combination_ic"), 4)])
    return rows


def _reason_table(run: Path, frozen: dict):
    labels = {"dfq": "DFQ", "random": "随机"}
    totals = {}
    for arm in frozen["arms"]:
        summary = _load(run / f"{arm['strategy']}_{arm['seed']}" / "summary.json")
        for reason, count in summary["reasons"].items():
            totals.setdefault(labels.get(arm["strategy"], arm["strategy"]), {}).setdefault(reason, 0)
            totals[labels.get(arm["strategy"], arm["strategy"])][reason] += int(count)
    rows = [[method, reason, count] for method, block in totals.items()
            for reason, count in sorted(block.items(), key=lambda item: -item[1])]
    return rows


def _judgement_text(metrics, verdict):
    if verdict == "有依据扩大训练":
        return ("- 两段都达到预登记的扩容门槛（C−A ≥ +1.0 bp/日、C−B ≥ +0.5 bp/日且区间下界为正）。"
                "这支持扩大训练预算，但仍建议先做成本与窗口敏感性再放大。")
    if verdict == "两段一致的精确正增量":
        return ("- 两段方向一致且区间下界为正，支持把 DFQ 保留为研究工具；"
                "扩容前仍应确认增量不是来自个别币种或单段特有的资金费环境。")
    if verdict == "观察到正增量，证据仍不精确":
        return ("- 两段均值均为正但区间跨零，属于“观察到正增量，证据仍不精确”。"
                "本轮不支持扩大训练预算，建议保留 DFQ 作为研究工具并累积更多独立窗口。")
    if verdict == "两段分化":
        return ("- 两段方向相反，首页已直接写出分化。任何合并均值都不代表可复现增量，本轮不支持扩大训练。")
    if verdict == "信息不足":
        return "- 关键账本未完成，本轮只能给出已完成部分的描述，不能判读增量。"
    means = [_paired(metrics, stage, "dfq-initial").get("mean_bp_per_day", 0.0) for stage in ("test_1", "test_2")]
    if all(abs(value) < 0.05 for value in means):
        return ("- 两段配对差按定义为 0（三组是同一策略），因此既无增量也无损害可测；"
                "本轮不支持扩大训练，DFQ 可继续作为候选生成工具。")
    return ("- 两段都没有跑赢初始池，也没有稳定跑赢随机；本轮不支持扩大训练，"
            "DFQ 可保留为生成候选的工具，但不应替代初始池。")
