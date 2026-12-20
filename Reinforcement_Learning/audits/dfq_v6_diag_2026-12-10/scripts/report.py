"""Render the diagnostic report from the local, zero-query exhibits."""
from Reinforcement_Learning import dfq_v6_diagnose as diag
from Reinforcement_Learning.dfq_v6 import common, flow


def fmt(value, digits=4):
    return "不可估计" if value is None else f"{value:,.{digits}f}"


def ci(entry, digits=4):
    low, high = entry["ci90"]
    return f"[{fmt(low, digits)}, {fmt(high, digits)}]" if low is not None else "不可估计"


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ])


def render():
    output = diag.OUTPUT
    cost, decomp, horizons, breadth = (
        common.load(output / filename) for filename in
        ("cost_attribution.json", "decomposition.json", "horizon.json", "breadth.json")
    )
    frozen = common.load(diag.LEDGER / "ledger.json")
    gross = cost["arms"][flow.CANDIDATE]
    ratio = gross["cost_over_gross"]
    rho = decomp["spearman_candidate_vs_day_only"]
    var = decomp["residual_variance_fraction_pooled_sums_of_squares"]
    planned = breadth["planning"]
    archive = breadth["archive_nominal_symbol_upper_bound_in_window"]
    residual = decomp["rank_ic_h3"]["intraday_residual"]
    day = decomp["rank_ic_h3"]["day_only"]
    residual_lo, residual_hi = residual["ci90"]
    day_lo = day["ci90"][0]
    r1 = (residual_lo >= -.005 and residual_hi <= .005 and day_lo > 0
          if None not in (residual_lo, residual_hi, day_lo) else None)
    r2 = residual_lo >= .01 if residual_lo is not None else None
    c = horizons["arms"][flow.CANDIDATE]
    r3 = (c["peak_net_h"] <= 2 and c["peak_minus_h3_bp_per_day"] >= 5
          if c["peak_net_h"] is not None else None)
    r4 = gross["gross_bp_per_day"] > 0 and ratio is not None and ratio > 1.5
    r5 = planned["required_breadth_exceeds_archive_upper_bound"]
    names = dict(zip((*diag.ARMS, *diag.EXTRA_ARMS),
                     ("原候选", "受约束安慰剂", "收盘–VWAP 差", "流量–价格相关",
                      "Day-only", "日内残差", "跨币置换"), strict=True))
    rows_a = [
        (names[name], fmt(x["gross_bp_per_day"]), fmt(x["cost_bp_per_day"]),
         fmt(x["net_bp_per_day"]), fmt(x["fee_bp_per_day"]), fmt(x["slippage_bp_per_day"]),
         fmt(x["funding_drag_bp_per_day"]), fmt(x["cost_over_gross"], 3),
         fmt(x["gross_paired"]["fold_coverage_mean"]), ci(x["gross_paired"]))
        for name, x in cost["arms"].items()
    ]
    rows_b = [
        (names[name], fmt(x.get("mean"), 5), x.get("valid_days", "—"), ci(x, 5),
         x.get("fold_coverage_days", "—"))
        for name, x in decomp["rank_ic_h3"].items()
    ]
    rows_c = []
    for name, details in horizons["arms"].items():
        row = [names[name]]
        for h in diag.HORIZONS:
            entry = details["horizons"][str(h)]
            if entry["rank_ic"] is None:
                row.append("—")
            else:
                row.append(f'{fmt(entry["rank_ic"]["mean"], 5)} / {fmt(entry["mean_net_bp_per_day"])}')
        rows_c.append(row)
    def metrics(x):
        if x["mean"] is None:
            return "—"
        return f'{fmt(x["mean"])} / {fmt(x["fold_coverage_mean"])} {ci(x)}'

    scenarios = [
        (names[name], bp, metrics(x["all"]), *[metrics(x["liquidity_date_strata"][level])
                                               for level in ("low", "mid", "high")])
        for name in diag.ARMS for bp, x in horizons["arms"][name]["horizons"]["3"]["sensitivity"].items()
    ]
    rows_o = []
    spread = horizons["h3_primary_account_spread"]
    overlap = [(f"{names[name]} Rank-IC",
                horizons["arms"][name]["horizons"]["3"]["rank_ic_overlap"]) for name in diag.ARMS]
    overlap.append(("原候选–最强直接对照，bp/日", spread))
    for name, row in overlap:
        dep = row["dependence"]
        rows_o.append((name, ", ".join(fmt(dep["acf"][str(i)], 3) for i in (1, 2, 3)),
                       dep["valid_days"], fmt(dep["valid_days_over_h"], 1),
                       fmt(dep["autocorrelation_effective_n"], 1),
                       fmt(row["all_dates_block_bootstrap"]["bootstrap_se"], 5),
                       ", ".join(fmt(phase["bootstrap_se"], 5)
                                 for phase in row["nonoverlapping_phases"].values())))
    def status(matched):
        return "未验证" if matched is None else ("命中" if matched else "未命中")

    r6 = not any((r1, r2, r3, r4, r5))
    rules = [
        ("R1", status(r1), "缺日级分数与残差的逐币收益配对。"),
        ("R2", status(r2), "残差 IC 90% 区间不可估计。"),
        ("R3", status(r3), "缺 h=1、2 及其他对照期限的净值。"),
        ("R4", status(r4), f'原候选成本/毛为 {fmt(ratio, 3)}，阈值为 1.5。'),
        ("R5", status(r5) + "（条件规划）", f'{planned["names_needed_ceiling"]:,} 所需名义币数，归档至多 {archive}。'),
        ("R6", status(r6), "机制增量和持有期仍无法判定。"),
    ]
    premise = frozen["primary"]
    null = decomp["shuffle_null"]["empirical"]
    support = breadth["common_support_daily"]
    dates = ", ".join(decomp["lookahead"]["dynamic"])
    max_diff = max(max(v["max_abs_diff"] for v in (*row["daily_inputs"].values(),
                    *(row[key] for key in ("day", "candidate", "residual", "shuffle", "rank_variance_fraction"))))
                   for row in decomp["lookahead"]["dynamic"].values())
    cost_sentence = ("在冻结成本假设下净值为负是成本现象，不是信号为零。"
                     if gross["cost_exceeds_positive_gross"] and gross["net_bp_per_day"] < 0 else
                     "原候选未呈现正毛均值被成本吃掉的关系。")
    text = f"""# DFQ v6 挖掘前置诊断

**2024–2025 开发诊断** · 2024-01-22 至 2025-12-31 · 新增标签查询 0 次

原候选的全部成本账户毛均值为 **{fmt(gross["gross_bp_per_day"])} bp/日**，成本为 **{fmt(gross["cost_bp_per_day"])} bp/日**，净均值为 **{fmt(gross["net_bp_per_day"])} bp/日**。{cost_sentence} 这里的“毛”是同一账户的价格损益均值，正均值本身无法证明存在可重复的增量。

候选与 day-only 的逐日截面 Spearman 均值为 **{fmt(rho["mean"])}**，截面正交化保留 **{fmt(var * 100, 1)}%** 的原排名离差平方和。现有逐日缓存只保留原四臂的 3 日 IC 与账户汇总，**无法判定残差是否有预测增量，也无法判定 3 日是否失配**。为检测 2 bp/日，在乐观的广度缩放假设下需要约 **{planned["names_needed_ceiling"]:,}** 个币，归档在该窗口只有 **{archive}** 个名义覆盖币。

历史参考沿用修复轮记录 `evaluated_not_passed`。原主比较 +1.3441 bp/日，90% 区间 [−8.6002, +12.2452]，SE(块) 7.634，MDE@80% 18.98 bp/日，706 个有效配对日、52 块，检出 +2 bp/日的把握 0.092，四折同向 2/4。[固定账本](../../runs/dfq_v6_fix_2026-12-10/improve2/ledger/ledger.json)

## A · 成本与毛收益

{table(("臂", "同轨毛", "总成本", "账本净", "手续费", "滑点", "资金费拖累", "成本/毛", "四折毛均值", "四折配对 90% 区间"), rows_a)}

金额单位为 bp/日。成本为正表示拖累。净 = 毛 − 手续费 − 滑点 + 资金费流入，分量均除以前一记账日权益，首日权益为 1。另存独立 gross 场景的逐日均值和区间，便于检查不计成本时账户权益和后续仓位变化。成本/毛在毛均值为负时是带符号的分解量。

全窗口点估计和固定四折区间的覆盖范围不同。毛收益区间使用原四折和主比较配对索引，块长 5 日、10,000 次。四折毛均值与同列区间对应，四折和开发窗口共用观测。[逐臂分量](cost_attribution.json)

## B · 日级与日内信息

候选与 day-only 的四折 Spearman 90% 区间为 **{ci(rho)}**，区间覆盖 {rho["fold_coverage_days"]} 日，开发窗口点估计覆盖 {rho["valid_days"]} 日。残差标准差 {fmt(decomp["residual_distribution"]["std"])}，5%/50%/95% 分位为 {fmt(decomp["residual_distribution"]["p05"])} / {fmt(decomp["residual_distribution"]["median"])} / {fmt(decomp["residual_distribution"]["p95"])}。每日残差方差占比中位数为 {fmt(decomp["residual_variance_fraction_daily"]["median"] * 100, 1)}%，与 day-only 排名的最大绝对残差相关为 {decomp["residual_max_abs_pearson_vs_day_rank"]:.2e}。

同日跨币置换保留当日值分布。256 次置换所得候选–置换分数 Spearman 时间均值的零分布，5%/50%/95% 分位为 {fmt(null["p05"], 5)} / {fmt(null["median"], 5)} / {fmt(null["p95"], 5)}。缺少对应的逐币收益，安慰剂 IC 的零分布无法识别。原四臂的缓存 IC 沿用既定开盘端点，无法从汇总追查逐币持有区间内部的缺失。

{table(("臂 · h=3", "全窗口 Rank-IC", "有效日", "原四折 90%", "区间有效日"), rows_b)}

残差 IC 区间是否含 0、是否完全落在 [−0.005, +0.005] 内，均无法验证。Day-only 是预先固定的等日历窗口代理，使用成交方向、日高低价中点相对 VWAP、成交密度与量集中度。残差只针对这个代理的截面线性排名分量，尚未覆盖其他日级函数。[公式、零假设与验证](registration.json) · [分解结果](decomposition.json)

## C · 时间尺度与执行成本

表内为 Rank-IC / 日均全成本净值（bp/日）。缺口保留在登记的六个期限上。毛收益半衰期、净值见顶期限和 h=3 与峰值差均无法从单一期限识别。

{table(("臂", "h=1", "2", "3", "5", "10", "20"), rows_c)}

原四臂的日账户使用单锚点 3 日调仓，净值按日记账。每个相位按 UTC 日历抽取间隔 3 日的信号或记账观测。原轴保留空位，继续使用同样的 v6 抽样计划。有效样本同时报告 N/h 与基于正自相关序列的近似值。

{table(("日度序列", "ACF(1,2,3)", "有效日", "N/h", "自相关有效 N", "全日期块自助 SE", "相位 0/1/2 块自助 SE"), rows_o)}

历史 SE(块) **{fmt(premise["se_block_bp"], 3)} bp/日**是块均值插件估计。相位 SE 使用块自助，同时改变了日期组成与有效样本量，无法量化历史 SE 中有多少由重叠造成。逐臂净值和换手的 ACF 及有效观测数也在明细中。[期限和重叠明细](horizon.json)

### 3 日成本敏感性

单边费滑率静态重定价，固定原记账日持仓、资金费及成交名义。流动性以滞后一期的 PIT 截面成交额中位数按滚动 90 日历史定层。每格依次为全窗口或该层的净均值、原四折内净均值与其 90% 区间，单位 bp/日。现存账户没有逐币订单，逐笔按流动性层重定价不可识别。

{table(("臂", "单边 bp", "  全样本", "低流动性日", "中流动性日", "高流动性日"), scenarios)}

采用任一情景需另起预注册轮次。

## D · 广度与功效规划

- 原共同支持每日中位/最小/最大币数为 **{support["median"]:.0f} / {support["min"]:.0f} / {support["max"]:.0f}**，共同支持曾覆盖 {breadth["common_support_unique_symbols"]} 个不同符号。冻结日频轴上有 {breadth["valid_5m_symbols_in_frozen_axes"]} 个币具备通过日内检查的 5m 日期。归档 {archive} 个币的窗口内分区只代表名义覆盖。逐币首末有效日、连续跨度、实际可用日数及分区深度见明细。
- 时间规划按 `706 × (18.98/2)²` 为 **{planned["days_needed_ceiling"]:,} 个配对日**。符号留出 60/34 可安排最多 34 个名义检验单元，其有效独立数量取决于共同市场波动和横截面依赖。
- 给定原候选档案 3 日 IC 均值 {fmt(planned["archived_candidate_h3_mean_rank_ic"], 5)}，在保持 IC、收益波动及依赖结构并假定可分散方差按 `1/B` 缩放时，`{planned["current_median_names"]:.0f} × (18.98/2)²` 约需 **{planned["names_needed_ceiling"]:,} 个币**。这是规划估算。现存汇总无法识别 IC 到 bp 的映射，或收益方差中可由加币分散的比例。[广度与历史深度](breadth.json)

## 预登记判读

{table(("规则", "结果", "依据"), rules)}

## 下一轮候选族与准入线

1. **日级主动买卖失衡与交易活跃度**。候选可用当日买卖额份额与历史同币成交密度的偏离交互。安慰剂在同日、同流动性层交换方向份额，保留金额与活跃度分布，检验是否只在复述流动性暴露。
2. **成交额时钟下的日内买卖位置**。候选可按固定成交额分位比较两侧 VWAP 或收盘前价格位置。沿用受约束桶内重配，保留币日买卖总额、各桶量及 bar 数，并事前登记不可行率上限。
3. **成交失衡后的价格响应期限**。候选可在预先登记的 1/2/3 日分别测冲击与反转，在同等成交额和波动层做同日符号置换。三个期限与全部公式都算进同一个检验族。

所有家族须事前锁定拟合与未见检验符号、比较族、成本、方向、共同支持、缺失规则及退出边界。以未见符号上相对机制匹配安慰剂的配对全成本净收益为准，预先登记经济门槛（例如 +2 bp/日）与单侧族错误率 5%，对所有登记候选和期限做 Holm 校正。要求在未见符号上击败安慰剂且通过所声明的族错误率，另报同支持直接对照和最低可达效应。本轮不执行这些提案。

## 风险与未验证项

- 标签策略按冻结注册执行。逐日缓存可重建所有成本账户分量。新增真实逐币查询数为 0，归档内无可用于残差、新安慰剂或其它期限的逐币前向标签，也无再定价所需的逐笔成交。
- 两个真实截断日 {dates} 上，PIT 池内新增聚合输入、信号、置换、残差方差占比及残差的最大绝对差为 {max_diff:.2e}，共同支持掩码差异均为 0。静态扫描 0 命中，评价专用前向收益函数以合成数据校验缺口、越界和 IC 截断。历史完整性受 5m 已知质量例外限制。
- 工作区并行更新导致登记后有 {len(decomp["input_provenance"]["source_drift_since_registration"])} 个旧源文件指纹变动。新模块放在包目录之外。本次运行前后核验输入稳定及旧归档未改，重建支持的币日数、覆盖天数和每日中位数与账本一致。详细源代码指纹差异随结果登记。
"""
    report = output / "DIAGNOSIS.md"
    if output.resolve() != output or report.is_symlink():
        raise ValueError("invalid diagnostic report path")
    report.write_text(text, encoding="utf-8")
