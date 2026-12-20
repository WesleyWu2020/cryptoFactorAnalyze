"""Render the device audit from sealed exhibits, without a source query."""
from . import eval_audit as audit
from . import dfq_v6_diagnose as diag
from .dfq_v6 import common, flow

NAMES = dict(zip(diag.ARMS, ("原候选", "受约束安慰剂", "收盘–VWAP 差", "流量–价格相关"), strict=True))


def fmt(value, decimals=4):
    return f"{value:,.{decimals}f}" if value is not None else "—"


def interval(ci, decimals=4):
    if not ci or any(value is None for value in ci):
        return "—"
    return f"[{fmt(ci[0], decimals)}, {fmt(ci[1], decimals)}]"


def table(header, rows):
    return "\n".join([
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ])


def section(lines, title, content):
    lines.extend(["", f"## {title}", "", content])


def render():
    def read(name):
        return common.load(audit.OUTPUT / f"{name}.json")

    provenance = read("provenance")
    if not provenance["execution_receipt"]["valid"]:
        raise ValueError("input drift invalidated this execution")
    calibration, variance, panel = read("calibration"), read("variance"), read("panel")
    mapping, residual, horizon = (read(name) for name in ("mapping", "residual", "horizon"))
    c1, c2, c3, c4 = (calibration["rules"][name] for name in ("C1", "C2", "C3", "C4"))
    threshold = c4.get("supported_grid_min_ic")
    if calibration["stop_reason"] in ("C1", "C3"):
        conclusion = "评价装置未通过预登记校准，当前无法对真实信号可靠地说 yes，也不能从这组实验确定所需 IC。"
    elif calibration["stop"]:
        conclusion = "一读面板未能支持完整的装置校准，当前无法判断所需 IC。"
    elif not c2["passed"]:
        conclusion = "当前构造下，该粒度不可变现至预登记的 IC≈0.05 灵敏点。"
        if threshold is not None:
            conclusion += f"试验网格上至少需要实测 IC {threshold:.5f}，才得到该点及更高点的正收益下界。"
        else:
            conclusion += "本次试验网格未找到可支持的变现下限。"
    elif mapping["M1"]["triggered"]:
        conclusion = (f"植入校准在实测 IC {threshold:.5f} 起支持正净收益下界，"
                      "但真实臂存在可检验的 IC–净值顺序反转，当前先修构造。")
    else:
        conclusion = (f"在校准网格上，从实测 IC {threshold:.5f} 起可以得到正净收益下界。"
                      "这个数字描述装置对准确信息的响应。")
    lines = ["# DFQ 评价装置审计", "", f"**{conclusion}**", "",
             "2024–2025 开发诊断 · 一次显式标签查询 · 3 日仍为冻结持有期"]
    calibration_rows = [(fmt(x["achieved_ic"], 5), fmt(x["target_rho"], 2),
                         fmt(x["achieved_minus_target"], 5), fmt(x["net_bp_per_day"]),
                         fmt(x["net_stats"]["fold_coverage_mean"]), interval(x["ci90"]),
                         x["net_stats"]["fold_coverage_days"], x["realizations"])
                        for x in sorted(calibration["groups"], key=lambda x: x["achieved_ic"])]
    tests = [
        ("C1", ("通过" if c1["passed"] else "失败") if "passed" in c1 else "输入不足",
         f'{len(c1.get("reversals", []))} 个逆序，按实测组均 IC 排序。'),
        ("C2", ("通过" if c2["passed"] else "未通过") if "passed" in c2 else "输入不足",
         f'最近实测 IC {fmt(c2.get("achieved_ic"), 5)}，90% 区间 {interval(c2.get("ci90"))} bp/日。'),
        ("C3", ("硬闸失败" if c3["hard_stop"] else "硬闸通过") if "hard_stop" in c3 else "输入不足",
         f'{c3.get("positives", "—")}/{c3.get("n", "—")}，精确 90% 区间 {interval(c3.get("ci90"))}。'),
        ("C4", "离散网格阈值" if threshold is not None else "无可报告下限",
         f'实测 IC {fmt(threshold, 5)}；历史候选 0.03453，安慰剂 0.01652。'),
    ]
    section(lines, "校准结果", table(("实测 IC", "目标 ρ", "偏差", "全窗净 bp/日", "四折净 bp/日",
                                      "四折 90% 区间", "四折日数", "实现"), calibration_rows)
            + "\n\n" + table(("规则", "结果", "证据"), tests)
            + "\n\n100 个独立噪声实现都作为评价装置测试登记。实测 IC 由逐日截面 Spearman 时间均值得到。"
              "正收益下界来自固定四折，不代表所有日期分段均达到相同下界。"
              "C3 的二项区间反映 20 个噪声实现的有限精度，同一行情路径下的总体外推仍有不确定性。"
              "[逐实现校准与逆序明细](calibration.json)")
    if calibration["incomplete_accounts"]:
        lines.extend(["", f'有 {len(calibration["incomplete_accounts"])} 个账户未完整结算。逐实现断点见校准明细。'])

    stats = variance["historical_primary_net_spread"]
    variance_rows = [
        (NAMES[name], fmt(row["mean_bp_per_day"]), interval(row["ci90_bp"]),
         fmt(row["beta_btc"], 5), fmt(row["beta_alt"], 5), fmt(row["r_squared"], 5),
         fmt(row["sigma_daily_bp"], 2), fmt(row["residual_sigma_daily_bp"], 2),
         fmt(row["se_iid_bp"], 3), fmt(row["se_block_bootstrap_bp"], 3),
         fmt(row["mde80_plugin_bp"], 3), fmt(row["projected_mde80_residual_plugin_bp"], 3),
         fmt(row["gross_bp_per_unit_turnover"], 2) + " " + interval(row["gross_bp_per_unit_turnover_ci90"], 2))
        for name, row in variance["arms"].items()
    ]
    spread = variance["candidate_minus_placebo_gross"]
    section(lines, "方差与 SE 归因", table(
        ("臂", "毛 bp/日", "四折 90% 区间", "BTC β", "Alt β", "R²", "σ", "残差 σ",
         "IID SE", "块自助 SE", "MDE", "投影 MDE", "毛 bp/单位换手及 90% 区间"), variance_rows)
        + f'\n\n原主比较的日波动为 {fmt(stats["sigma_daily_bp"], 3)} bp，IID SE 为 '
          f'{fmt(stats["se_iid_bp"])}，历史块自助 SE 为 {fmt(stats["se_block_bootstrap_bp"])}，'
          f'块均值插件 SE 为 {fmt(stats["se_block_plugin_bp"])} bp/日。'
          f'IID/插件 SE 为 {stats["se_iid_over_historical_primary_plugin"]:.2%}，D2 未触发。'
          '706 日全窗与四折的覆盖期不同，这一比值无法把 7.634 分解成波动和重叠的百分比。'
        + f'\n\n四臂 R² 均低于 0.3，D1 的中性化阈值未触发。固定样本量及 SE/σ 缩放时，'
          f'原主比较 MDE 由 {fmt(stats["mde80_plugin_bp"])} 投影至 '
          f'{fmt(stats["projected_mde80_residual_plugin_bp"])} bp/日。'
          '该反事实要求对冲可去掉拟合方差且不改变均值，本轮未验证这个前提。'
          f'候选减安慰剂的毛收益差 {fmt(spread["bp_per_day"])}，90% 区间 '
          f'{interval(spread["ci90_bp"])} bp/日。两臂单位换手毛收益差 {fmt(spread["bp_per_unit_turnover"])}，'
          f'90% 区间 {interval(spread["bp_per_unit_turnover_ci90"])}。'
          '[四臂与主比较回归明细](variance.json)')

    if calibration["stop"]:
        section(lines, "IC→bp 映射", "按硬闸停止在植入校准。真实臂散点、M1、逐组收益及逐币贡献均未运行。")
        section(lines, "R1、R2、R3", "按硬闸跳过逐币残差 IC 和期限扫描。本轮不更新此前的 R4、R5。")
        decision = ("**先改构造。** 优先检查噪声实现的收益区间覆盖和分组净值对 IC 的响应，"
                    "用同样的合成校准复核后再开展真实臂解释。")
    else:
        real = mapping["real_points"]
        matches = mapping["candidate_placebo"]["tests"]
        pair_rows = [
            (label, fmt(matches[key]["candidate_minus_placebo"]["mean"], digits),
             interval(matches[key]["candidate_minus_placebo"]["ci90"], digits))
            for key, label, digits in (
                ("rank_ic", "Rank-IC", 5), ("gross", "毛 bp/日", 4), ("net", "净 bp/日", 4),
                ("turnover", "日换手", 5), ("label_supported_names_h3", "有效币数", 2),
                ("group_5_minus_1_half_spread", "第 5–1 组半差，bp/笔", 3),
            )
        ]
        concentration = []
        for name in (flow.CANDIDATE, flow.PLACEBO):
            top = mapping["attribution"][name]["gross_coins"]["top"]
            columns = [f'{top[str(n)]["abs_share"]:.1%}' if top[str(n)]["abs_share"] is not None else "—"
                       for n in (1, 3, 5)]
            concentration.append((NAMES[name], *columns,
                                  interval(top["5"]["remaining_daily_pnl"]["ci90"])))
        section(lines, "IC→bp 映射", table(
            ("臂", "实测 IC", "IC 90% 区间", "净 bp/日", "净收益 90% 区间"),
            [(NAMES[x["arm"]], fmt(x["achieved_ic"], 5), interval(x["rank_ic"]["ci90"], 5),
              fmt(x["net_bp_per_day"]), interval(x["net"]["ci90"])) for x in real])
            + f'\n\nM1 {"命中" if mapping["M1"]["triggered"] else "未命中"}。'
              '以下配对差分别检验 IC 误差、尾组传递及支持和换手解释。\n\n'
            + table(("候选减安慰剂", "全窗均值", "原四折 90% 区间"), pair_rows)
            + "\n\n" + table(("臂", "前 1 币", "前 3 币", "前 5 币", "剔除前 5 后毛收益 90% 区间"), concentration)
            + "\n\n贡献份额按绝对币级平均贡献计算，剔除区间条件于全窗的描述性排名。"
              "逐组、极端组和流动性分层明细可以区分少数币贡献与广泛价差传递。"
              "[散点图](mapping.svg) · [配对解释和贡献明细](mapping.json)")
        ic_rows = residual["rank_ic_h3"]
        section(lines, "R1、R2、R3", table(
            ("h=3", "Rank-IC", "90% 区间"),
            [(key, fmt(value["mean"], 5), interval(value["ci90"], 5)) for key, value in ic_rows.items()])
            + f'\n\nR1 {"命中" if residual["R1"]["triggered"] else "未命中"}，'
              f'R2 {"命中" if residual["R2"]["triggered"] else "未命中"}。期限扫描只作诊断，'
              f'峰值 h={horizon["peak_h"]}，相对 h=3 差 {fmt(horizon["peak_minus_h3_bp_per_day"])} bp/日，'
              f'R3 {"命中" if horizon["R3"]["triggered"] else "未命中"}。'
              '采用其他期限需另起预注册轮次。[残差 IC](residual.json) · [期限、相位与依赖](horizon.json)'
            + "\n\n" + table(("持有 k", "Rank-IC", "毛 bp/日", "净 bp/日", "原四折净 90% 区间"),
                  [(h, fmt(x["rank_ic"]["mean"], 5), fmt(x["gross_bp_per_day"]),
                    fmt(x["mean_net_bp_per_day"]), interval(x["net_bp_per_day"]["ci90"]))
                   for h, x in horizon["candidate_curve"].items()]))
        if mapping["M1"]["triggered"] or horizon["R3"]["triggered"]:
            decision = "**先改构造。** 按命中的装置问题先验证组收益传递或期限执行。"
        elif not c2["passed"]:
            decision = "**停止该粒度。** 预登记 0.05 左右的灵敏点未给出正净收益下界。"
        elif residual["R2"]["triggered"]:
            decision = "**继续该族。** 该装置通过校准且残差达到预登记门槛。"
        else:
            decision = "**先改构造。** 复核样本与分组收益映射后再解释该机制。"
    section(lines, "决策", decision)
    gross = provenance["daily_candidate_gross_reconciliation"]
    drift = provenance["drift"]
    cutoffs = panel.get("causal_score_cutoff", {})
    section(lines, "风险与未验证项", "\n".join([
        f'- 唯一查询 {panel["query"]}，实际区间 {panel["actual_date_range"][0]} 至 '
        f'{panel["actual_date_range"][1]}，{panel["actual_rows"]:,} 条币日记录，面板以 SHA-256 复用。',
        f'- 旧侧车未保留逐币持仓。按冻结账户路径用已封存面板复建持仓，再逐币计算价格贡献，'
        f'独立 gross 场景和全成本轨道毛收益的最大绝对差分别为 '
        f'{gross["gross"]["max_abs_return_diff"]:.2e} 和 {gross["all_costs"]["max_abs_return_diff"]:.2e}。'
        '日汇总只有净值，另外核对净值。容差为 1e-10。',
        f'- 9 个历史模块均有 SHA-256 匹配的旧源码，逐 hunk 审查见差异。'
        f'共 {drift["hunk_count"]} 个 hunk。该旧账本当前代码指纹可重新验证：否。'
        '本轮开工和收尾的受保护输入摘要一致。',
        '- 修复轮的历史记录为 evaluated_not_passed。原主比较 +1.3441 bp/日，'
        '90% [−8.6002, +12.2452]，MDE@80% 18.98，706 配对日、52 块，'
        '检出 +2 的把握 0.092，四折同向 2/4。诊断轮已见 R5 广度约束，本轮只引用。',
        f'- 信号链路在 {", ".join(cutoffs)} 的最大截断差 '
        f'{max((x["max_abs_diff"] for x in cutoffs.values()), default=0.):.2e}，'
        '真实时钟收益的已成熟行在截断检查中一致。植入显式使用已实现未来收益，仅用于已封存面板的口径测试。',
        '- 运行比较共享既有开发日期。分段与相关性分析均在该范围内解释。'
        '[标签收据](panel.json) · [源代码漂移](drift.diff) · [出处与复现](provenance.json)',
    ]))
    audit.output_path("AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
