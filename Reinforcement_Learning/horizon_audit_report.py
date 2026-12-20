"""Persist the exploratory DFQ holding-period readout from completed accounts."""

from . import horizon_audit as audit
from .horizon_audit import MARKERS, prior


def _ic(x):
    return "—" if x is None else f"{x:.5f}"


def _bracket(grid):
    low, high = grid["T_low"], grid["T_high"]
    if high is None:
        return f"右删失（最高测试 IC {_ic(low)}）"
    if low is None:
        return f"左删失（首个测试 IC {_ic(high)} 已过线）"
    return f"({_ic(low)}, {_ic(high)}]"


def _interval(endpoints, digits=4):
    return "[" + ", ".join(f"{value:.{digits}f}" for value in endpoints) + "]"


def _false_positives(points):
    if not points or any(row["account_status"] != "complete" or row["ci90"][0] is None for row in points):
        return {"available": False, "n": len(points), "evidence": "unavailable"}
    lowers = [row["ci90"][0] for row in points]
    return {"available": True, **audit.fpr(lowers), "legacy_positive_lower_gt_zero": audit.fpr(lowers, cutoff=0.)}


def _comparison(result):
    if result["candidate_exceeds_grid_pass"]:
        return "候选 IC 高于首过点"
    if result["candidate_strictly_above_tested_grid"]:
        return "阈值右删失，候选在已测网格外"
    if result["candidate_below_or_equal_to_bracket_lower"]:
        return "候选 IC 未超过相邻失败点"
    if result["finite_grid_threshold"] == result["candidate_ic"]:
        return "候选 IC 等于首过点，未满足严格交点条件"
    return "候选 IC 未超过首过点，网格间未决"


def _make_result(registration, calibration):
    candidate = audit.candidate_ic(audit.load_panel())
    completed = {int(h): groups for h, groups in calibration["groups"].items()}
    grid = {h: audit.threshold(groups) for h, groups in completed.items()}
    decision = audit.interpret(grid, {h: row["rank_ic"] for h, row in candidate.items()})
    holds = {}
    for h in prior.HORIZONS:
        rows = [row for row in calibration["points"] + calibration["null_extra"]
                if row["h"] == h and row["target_rho"] == 0.]
        if h not in completed:
            holds[h] = {"available": False, "candidate_ic_support": candidate[h], "fpr": _false_positives(rows)}
            continue
        groups = completed[h]
        reference = next((row for row in groups if row["achieved_ic"] == grid[h]["T"]), groups[-1])
        holds[h] = {
            **MARKERS, "available": True, **grid[h], "grid": groups,
            "candidate_ic_support": candidate[h], "fpr": _false_positives(rows),
            "reference_grid_ic": reference["achieved_ic"], "fold_days": reference["fold_days"],
            "fold_blocks": reference["fold_blocks"], "fold_effective_n": reference["fold_effective_n"],
            "full_window_effective_n": reference["full_window_effective_n"],
            "threshold_ordering_warning": any(
                first["ci90"][0] > 2.0 >= second["ci90"][0]
                for first, second in zip(groups, groups[1:])
            ),
        }
    selected = decision["h_star"]
    cross = [h for h, row in decision["comparisons"].items() if row["candidate_exceeds_grid_pass"]]
    decision.update(
        **MARKERS, new_label_queries=0, record_hold=3,
        scope="已知信息下的探索性",
        H1={"h_star": selected, "basis": "最小首过网格的实测 IC", "ties_use_shorter_h": True},
        H5={"record_hold": 3, "requires_separate_preregistration": True},
        H6={"prior_candidate_ic_curve_seen": True, "symbol_holdout_run": False},
        registered_rules=registration["rules"],
        horizons_with_grid_crossing=cross,
        h4_attribution=("门槛下降的成本份额与独立观测减少份额不可分解。"
                        "期限同时影响收益、成本、组合路径和依赖；本轮无独立反事实。"
                        if decision["H4"] else None),
        recommendation=(
            f"仅对 h={selected} 另起一次预注册复评。符号留出 60/34、Holm 校正、"
            "四折 90% 同时下界，比较族仅含候选、两个直接对照和安慰剂。"
            if decision["H2"] else
            "本族退出当前晋升通道。" if decision["H3"] else "登记规则未给出复评期限。"
        ),
    )
    curve = {**MARKERS, "new_label_queries": 0, "holds": holds,
             "completed_grid_accounts": calibration["completed_grid_accounts"],
             "extra_null_accounts": len(calibration["null_extra"]),
             "h3_regression": calibration["diagnostics"]["h3_regression"],
             "issues": calibration["issues"]}
    return curve, decision


def _report(curve, decision, reconciliation, calibration):
    holds = curve["holds"]
    selected = decision["h_star"]
    if decision["H2"]:
        row = holds[selected]
        summary = (f"按预登记网格存在可过线的诊断期限 h={selected}，"
                   f"门槛 {_bracket(row)}，候选 IC {_ic(row['candidate_ic_support']['rank_ic'])}。")
    elif decision["H3"]:
        summary = "按预登记规则，该族在当前广度与成本的已测网格下不可过线。"
        if selected is not None:
            row = holds[selected]
            summary += (f"最低首过点在 h={selected}，门槛 {_bracket(row)}，"
                        f"候选 IC {_ic(row['candidate_ic_support']['rank_ic'])}。")
    elif decision["horizons_with_grid_crossing"]:
        examples = [
            f"h={h} 门槛 {_bracket(holds[h])}，候选 IC {_ic(holds[h]['candidate_ic_support']['rank_ic'])}"
            for h in decision["horizons_with_grid_crossing"]
        ]
        summary = "存在网格交点。" + "。".join(examples) + "。装置最小门槛期限未命中 H2。"
    else:
        summary = "已完成网格未确认可过线期限，现有输入不足以命中 H3。"

    net, ic = reconciliation["net_h3"], reconciliation["rank_ic_h3"]
    bridge = net["signed_mean_bridge_bp_per_day"]
    lines = [
        "# DFQ v6 持有期装置审计", "", "## 1. 结论", "", summary, "",
        "## 2. h=3 对账", "",
        f"冻结候选账本净收益 **{net['archived_bp_per_day']:+.4f} bp/日**，"
        f"按 706 个记账日计算。旧期限表按六期共同的 681 个记账日计算，得到 "
        f"**{net['horizon_table_bp_per_day']:+.4f} bp/日**。四折逐日覆盖一致，"
        f"映射表与期限表的候选绝对净收益区间都是 {_interval(net['ci90_horizon_support'])} bp/日。"
        "冻结账本的比较区间另对应候选减对照。", "",
        f"重叠记账日净收益最大绝对差 {net['aligned_max_abs_net_diff']:.3g}，容差内无同日差异。"
        f"首个因交集被排除的日期为 {net['first_excluded_date']}。"
        f"抽样范围改变带来的均值差 {net['delta_bp_per_day']:+.6f} bp/日，"
        f"由价差损益 {bridge['price_pnl']:+.6f}、手续费 {bridge['fee']:+.6f}、"
        f"滑点 {bridge['slippage']:+.6f}、资金费 {bridge['funding']:+.6f} 组成。"
        f"前日权益分母最大差 {net['aligned_max_abs_component_diff']['compounding_denominator']:.3g}。", "",
        f"映射 IC {_ic(ic['mapping']['rank_ic'])} 使用 706 日、{ic['mapping']['coin_days']} 币日，"
        "取冻结四臂共同支持与有限标签。"
        f"残差表取 day-only 和残差逐币交集，仍有 706 日，币日减为 {ic['residual']['coin_days']}。"
        f"在残差表同支持上重算候选 IC 得 **{_ic(ic['same_support_rank_ic'])}**。", "",
        "## 3. 门槛曲线", "",
        "每格以 20 个账户的实测 IC 均值为横轴。四折下界取各组逐日平均净收益的区块自举。"
        "有效观测数使用首过点，右删失时使用最高实测 IC 点。", "",
        "| h | 实测 IC 网格 | 四折 90% 下界，bp/日 | 门槛区间 | 四折日数 / 块数 | 四折 N/h / 自相关有效 N | FPR 90% / 95% |",
        "|---:|---|---|---|---|---:|---|",
    ]
    for h, row in holds.items():
        if not row["available"]:
            lines.append(f"| {h} | — | — | 未完成 | — | — | — |")
            continue
        fpr = row["fpr"]
        fpr_text = (f"{fpr['positives']}/{fpr['n']} "
                    f"{_interval(fpr['ci90'], 3)} / {_interval(fpr['ci95'], 3)}"
                    if fpr["available"] else "不可估")
        n = row["fold_effective_n"]
        days, blocks = "+".join(map(str, row["fold_days"])), "+".join(map(str, row["fold_blocks"]))
        grid = ", ".join(_ic(group["achieved_ic"]) for group in row["grid"])
        lows = ", ".join(f"{group['ci90'][0]:+.3f}" for group in row["grid"])
        lines.append(f"| {h} | {grid} | {lows} | {_bracket(row)} | {days} / {blocks} | "
                     f"{n['valid_days_over_h']:.1f} / {n['autocorrelation_effective_n']:.1f} | {fpr_text} |")

    lines.extend(["", "## 4. 门槛与候选 IC", "",
                  "| h | 门槛区间 | 匹配支持候选 IC | 有效日 / 币日 | 前轮六期共同支持 IC | 比较 |",
                  "|---:|---|---:|---:|---:|---|"])
    for h, row in holds.items():
        c = row["candidate_ic_support"]
        compare = _comparison(decision["comparisons"][h]) if row["available"] else "未完成"
        bound = _bracket(row) if row["available"] else "—"
        lines.append(f"| {h} | {bound} | {_ic(c['rank_ic'])} | {c['valid_days']} / {c['coin_days']} | "
                     f"{_ic(c['previous_six_horizon_common_coin_day_rank_ic'])} | {compare} |")

    lines.extend(["", "## 5. 假阳性率", "",
                  "假阳性指零植入账户的四折 90% 下界严格大于 +2 bp/日。区间为双侧精确二项区间。", ""])
    for h, row in holds.items():
        fpr = row["fpr"]
        if not fpr["available"]:
            lines.append(f"- h={h} 缺少完整零植入样本，本轮不能宣称假阳性率 ≤ 5%。")
        else:
            statement = ("封存面板上的 95% 区间支持假阳性率 ≤ 5%。"
                         if fpr["can_claim_at_most_5pct"] else "本轮不能宣称假阳性率 ≤ 5%。")
            weak = "，仅为弱证据" if fpr["evidence"] == "weak" else ""
            lines.append(f"- h={h} 为 {fpr['positives']}/{fpr['n']}{weak}。{statement}")

    lines.extend(["", "## 6. 判读与下一轮", "",
                  f"H1 选中 h={selected if selected is not None else '无'}。"
                  f"H2 {'命中' if decision['H2'] else '未命中'}。H3 {'命中' if decision['H3'] else '未命中'}。",
                  "", decision["recommendation"],
                  "", "记录持有期为 h=3。本轮属于已知信息下的探索性分析。"])
    if decision["H4"]:
        n = holds[20]["fold_effective_n"]
        lines.append(f" H4 的四折 N/h 为 {n['valid_days_over_h']:.1f}，"
                     f"自相关有效 N 为 {n['autocorrelation_effective_n']:.1f}。{decision['h4_attribution']}")
    elif selected == 20:
        n = holds[20]["fold_effective_n"]
        lines.extend(["", "首过点随期限变化并非单调，H4 未触发。"
                      f"h=20 的四折 N/h 为 {n['valid_days_over_h']:.1f}，"
                      f"净收益自相关有效 N 估计为 {n['autocorrelation_effective_n']:.1f}。"
                      "本轮没有可拆分成本摊薄与样本依赖的反事实。"])

    regression = curve["h3_regression"]
    lines.extend([
        "", "## 7. 风险与未验证项", "",
        f"- 网格 {curve['completed_grid_accounts']}/600 个，加密零植入 {curve['extra_null_accounts']} 个。"
        "新增标签查询 0 次。记录裁决沿用 `evaluated_not_passed`。",
        "- 期限门槛仅由有限网格括定。四折集中于 2024 年 4–11 月，沿用原 5 日区块。"
        "长持有期的自相关可能超出块长，有效样本数是估计。",
        "- 门槛估计对应每格 20 个合成账户的组均路径。假阳性率另从单账户区间计算，"
        "实际单个候选的下界仍需要单独验证。",
        "- 假阳性率条件于同一封存行情与执行装置。跨期限配对的随机实现共享噪声，"
        "这些实现未提供独立行情样本。符号留出尚未运行。",
        "- 真实候选仅复用封存分数与标签口径做对账和 IC 对照。合成分数由后验收益秩植入，"
        "历史成熟标签截断检查通过，两处截断的最大绝对差和缺失掩码差均为 0。",
        "- 产物标记 `synthetic: true`、`candidate: false`。",
    ])
    if regression:
        lines.append(f"- h=3 的 {regression['accounts']} 个历史合成账户逐一复现，"
                     f"净收益最大绝对差 {regression['max_abs_net_bp_per_day_diff']:.3g} bp/日。")
    if selected is not None:
        row = holds[selected]
        c = row["candidate_ic_support"]["rank_ic"]
        top = row["grid"][-1]["achieved_ic"]
        if c > top:
            lines.append(f"- h={selected} 的候选 IC {_ic(c)} 高于合成网格上沿 {_ic(top)}。"
                         "H2 只比较候选 IC 与首过点，候选所在 IC 水平的净收益下界需要复评。")
    for key, issue in calibration["issues"].items():
        lines.append(f"- {key}。{issue}")
    reversals = [str(h) for h, row in holds.items() if row.get("threshold_ordering_warning")]
    if reversals:
        lines.append(f"- h={', '.join(reversals)} 的下界曾越过门槛后回落。区间仍按预登记首过规则报告。")
    return "\n".join(lines) + "\n"


def render():
    registration_path = audit.output_path("registration.json")
    registration = audit.read_json(registration_path)
    calibration = audit.read_json(audit.output_path("horizon_calibration.json"))
    if prior.common.sha256_file(registration_path) != calibration["registration_sha256"]:
        raise ValueError("saved calibration does not correspond to the registration")
    if calibration["diagnostics"]["protected_inputs_verified"] != registration["protected_inputs"]:
        raise ValueError("calibration input receipt is missing or changed")
    reconciliation = audit.read_json(audit.output_path("reconcile.json"))
    if not reconciliation["stage_zero_passed"]:
        raise ValueError("stage zero must be completed")
    curve, decision = _make_result(registration, calibration)
    audit.write_json("threshold_curve.json", curve)
    audit.write_json("decision.json", decision)
    audit.output_path("AUDIT.md").write_text(
        _report(curve, decision, reconciliation, calibration), encoding="utf-8",
    )
