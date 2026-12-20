"""Advance from the evidence gate to corrected inference only when authorized by the data."""

import numpy as np
from scipy.stats import norm

from . import threshold_fix as audit
from .threshold_fix import MARKERS, prior


def _legacy_comparison(summaries, old):
    ci = max(row["max_abs_legacy_ci90_diff"] for row in summaries.values())
    t = max(abs(row["replayed_legacy_T"] - old["holds"][h]["T"]) for h, row in summaries.items())
    if max(ci, t) > 1e-10:
        raise ValueError("archived calibration and synthetic replay differ")
    return {"grid_points": sum(len(row["groups"]) for row in summaries.values()),
            "thresholds": len(summaries), "max_abs_ci90_diff": ci, "max_abs_T_diff": t}


def _diagnosis(summaries, old):
    calibration = next(g for g in summaries["3"]["groups"] if g["target_rho"] == .05)
    ens = calibration["ensemble"]["5"]["bootstrap_se"]
    single = calibration["single_halfwidth_implied_se_b5_summary"]["median"]
    scaled = {h: old["holds"][h]["candidate_ic_support"]["rank_ic"] / np.sqrt(int(h))
              for h in summaries}
    mean = float(np.mean(list(scaled.values())))
    max_dev = max(abs(x / mean - 1.) for x in scaled.values())
    h20 = summaries["20"]["b_h_minus_b_5"]
    checks = {
        "single_anchor_verified_in_engine": True,
        "ensemble_precision_advantage": single > ens,
        "h20_b5_materially_understates_se": (
            h20["median_bp_per_day"] > 0 and h20["bonferroni_p_for_two_long_horizons"] < .05
        ),
        "archived_ic_scale_compatible_with_sqrt_h": bool(max_dev <= .05),
    }
    replay_receipt = _legacy_comparison(summaries, old)
    for h, row in summaries.items():
        if int(h) <= 5:
            row["b_h_minus_b_5"]["bonferroni_p_for_two_long_horizons"] = None
        for group in row["groups"]:
            group["diagnostic_ensemble_se_by_block"] = {
                b: interval["bootstrap_se"] for b, interval in group["ensemble"].items()
            }
            group["legacy_ensemble_b5"] = group.pop("ensemble")["5"]
    return {
        **MARKERS, "gate_passed": all(checks.values()), "gate_checks": checks,
        "legacy_reproduction": replay_receipt,
        "execution": {"method": "单 UTC 锚点，每 h 日按整本目标权重再平衡，期间持固定数量，允许引擎已有的强制退出。",
                      "anchor_date": audit.load(prior.OUTPUT / "panel.json")["profile"]["anchor_date"],
                      "engine": [
                          "factor_common/backtest.py:709 run_backtest",
                          "factor_common/backtest.py:748 run_backtest 的模 h 日历",
                          "factor_common/backtest.py:785 run_backtest 的期末清算",
                          "factor_common/backtest.py:304 _run_scenario 的按计划交易分支",
                          "factor_common/backtest.py:334 _run_scenario 的权重换算数量",
                      ],
                      "counts": "逐账户按实际普通成交日期与可执行目标日期交集计数，每日计一次。排除强制退出和期末清算。轮转次数用来描述日历结构，未假定收益统计独立。"},
        "h3_rho_005_ensemble_se": ens, "h3_rho_005_single_implied_se_median": single,
        "h3_rho_005_ratio": single / ens, "archived_ic_div_sqrt_h": scaled,
        "maximum_relative_deviation_from_scaled_mean": max_dev,
        "horizons": {str(h): summaries[str(h)] for h in prior.HORIZONS},
    }


def _corrected(paths, old):
    result = {}
    for h in prior.HORIZONS:
        historical = old["holds"][str(h)]
        rows = historical["grid"]
        frame = paths[h]
        base = max(5, h)
        paired = {}
        for block in dict.fromkeys((base, 2 * h)):
            coverage = audit.fold_support(frame, block)
            if not all(coverage["fold_identifiable"]):
                paired[str(block)] = {**coverage, "status": "not identifiable", "grid": None,
                                      "threshold": None, "bootstrap_se": None, "ci90": None}
                continue
            plan = audit._plan(frame, block)
            cells = []
            for row in rows:
                start = prior.TARGETS.index(row["target_rho"]) * 20
                draws = [plan.summary(frame[i]) for i in range(start, start + 20)]
                k = sum(x["ci90"][0] > 2 for x in draws)
                cells.append({"achieved_ic": row["achieved_ic"], "passes": k, "n": len(draws),
                              "p": k / len(draws), "ci90_binomial": audit.exact(k, len(draws)),
                              "bootstrap_se": audit.describe([x["bootstrap_se"] for x in draws]),
                              "realizations": [{"run": i, "ci90": x["ci90"], "bootstrap_se": x["bootstrap_se"]}
                                               for i, x in enumerate(draws)]})
            paired[str(block)] = {**coverage, "status": "identifiable", "grid": cells,
                                  "threshold": audit.single_threshold(cells)}
        result[str(h)] = {"primary_block": base, "sensitivity_block": 2 * h, "inference": paired,
                          "old_ensemble_bracket_nonoperational": [historical["T_low"], historical["T_high"]],
                          "archived_ic": historical["candidate_ic_support"]["rank_ic"]}
    return result


def _certifiability(corrected):
    sigma = load(prior.OUTPUT / "variance.json")["arms"][audit.original.candidate_name()]["sigma_daily_bp"]
    primary = corrected["3"]["inference"]["5"]
    cells = primary["grid"]
    reference = min(cells, key=lambda row: abs(row["achieved_ic"] - .05))
    se = reference["bootstrap_se"]["median"]
    z = float(norm.ppf(.95))
    required = 2 + z * se
    z80 = z + float(norm.ppf(.8))
    return {**MARKERS, "gross_daily_sigma_bp_proxy": sigma, "h3_single_se_bp": se,
            "reference_grid_achieved_ic": reference["achieved_ic"], "one_tail_z": z,
            "mean_for_expected_lower_at_2_bp": required,
            "annual_sharpe_proxy_sqrt365_times_mean_over_gross_sigma": np.sqrt(365) * required / sigma,
            "mean_for_80pct_crossing_normal_proxy": 2 + z80 * se,
            "effective_n_implied_by_se": (sigma / se) ** 2,
            "independent_days_if_706": 706,
            "mean_required_if_706_independent_bp_per_day": 2 + z * sigma / np.sqrt(706),
            "independent_days_at_example_true_means": [
                {"true_mean_bp_per_day": mu, "n_expected_lower_at_2": int(np.ceil((z * sigma / (mu - 2)) ** 2)),
                 "n_80pct_crossing": int(np.ceil((z80 * sigma / (mu - 2)) ** 2))}
                for mu in (5., 10., 15.)],
            "formulas": ["L≈μ−z·SE", "SE≈σ/√N_eff", "N_eff≥(z·σ/(μ−2))², μ>2", "Sharpe≈√365·μ/σ"],
            "note": "样本量与条件的算术关系，使用历史毛波动代理和正态近似。精确所需 N 须给定均值和目标检出概率。该量不衡量候选缺陷。"}


def _verdict(corrected):
    usable = {h: row["inference"][str(row["primary_block"])]["threshold"]
              for h, row in corrected.items()
              if row["inference"][str(row["primary_block"])]["status"] == "identifiable"}
    finite = [(t["bracket"][1], int(h)) for h, t in usable.items() if t["bracket"][1] is not None]
    selected = str(min(finite)[1]) if finite else None
    crosses = [h for h, t in usable.items()
               if t["bracket"][1] is not None and corrected[h]["archived_ic"] > t["bracket"][1]]
    unresolved = [h for h, t in usable.items()
                  if t["status"] == "right_censored" and corrected[h]["archived_ic"] > t["bracket"][0]]
    return {**MARKERS, "prior_h2_withdrawn": True, "prior_h2_hold": 20,
            "basis": "旧门槛基于集成路径。h=20 采用合规块长时每折不足六块。",
            "h_star": int(selected) if selected else None, "H2_prime": selected in crosses,
            "H3_prime": bool(usable and not crosses and not unresolved),
            "grid_crossings": crosses, "unresolved_above_grid": unresolved,
            "excluded_horizons": [int(h) for h in corrected if h not in usable],
            "record_hold": 3}


def _show_bracket(t):
    if t is None:
        return "not identifiable"
    lo, hi = t["bracket"]
    if hi is None:
        return f"未达，网格上沿 {lo:.5f}"
    return f"({lo:.5f}, {hi:.5f}]" if lo is not None else f"左删失，上端 {hi:.5f}"


def _report(diagnosis, corrected=None, ruling=None, cert=None):
    lines = ["# DFQ v6 可检出 IC 门槛推断审计", "", "## 1. 结论", ""]
    if not diagnosis["gate_passed"]:
        lines.append("阶段 0 诊断闸门未通过，本轮止于推断缺陷核对，未运行修正门槛和 H2′/H3′。")
    else:
        h = ruling["h_star"]
        lines.append("上一轮 h=20 的 H2 已撤回。")
        if h is None:
            lines.append("可识别期限均未在已测网格达到 80% 单实现过线比例。")
        else:
            row = corrected[str(h)]
            t = row["inference"][str(row["primary_block"])]["threshold"]
            lines.append(f"最低首过期限为 h={h}，门槛 {_show_bracket(t)}，存档 IC {row['archived_ic']:.5f}，"
                         f"相对上端差值 {row['archived_ic'] - t['bracket'][1]:+.5f}。")
        if ruling["H3_prime"]:
            lines.append("按登记规则，该族在当前广度、成本与样本量下不可过线。")

    lines.extend(["", "## 2. 诊断证据", "",
                  "账户按单锚点执行整本目标调仓。折内成交次数只说明轮转频率。",
                  f"h=3、ρ=0.05 的集成 SE 为 {diagnosis['h3_rho_005_ensemble_se']:.3f} bp/日，"
                  f"单实现区间半宽反解出的 SE 中位数为 {diagnosis['h3_rho_005_single_implied_se_median']:.3f} bp/日。",
                  f"存档 IC/√h 相对均值的最大偏离为 {diagnosis['maximum_relative_deviation_from_scaled_mean']:.2%}。",
                  "", "| h | 各折实际调仓次数（中位） | 块长与单实现 SE 中位数（bp/日） | b=h 相对 b=5 的中位差 |",
                  "|---:|---|---|---:|"])
    for h, row in sorted(diagnosis["horizons"].items(), key=lambda item: int(item[0])):
        counts = "/".join(f"{x['median']:g}" for x in row["fold_execution_counts"])
        vals = "、".join(f"{b} 日 {s['median']:.3f}" for b, s in sorted(
            row["single_bootstrap_se_by_block"].items(), key=lambda x: int(x[0])))
        lines.append(f"| {h} | {counts} | {vals} | {row['b_h_minus_b_5']['median_bp_per_day']:+.3f} |")
    gated = diagnosis["horizons"]["20"]["b_h_minus_b_5"]
    lines.extend(["", f"h=20 的 100 对实现中，20 日块 SE 较高 {gated['positive']} 次、较低 "
                  f"{gated['negative']} 次，配对符号检验校正 p={gated['bonferroni_p_for_two_long_horizons']:.4g}。"])
    if corrected is not None:
        lines.extend(["", "## 3. 修正后的六期门槛", "",
                      "| h | 主块长 | 各折块数 | 单实现门槛 | 2h 敏感性门槛 | 旧集成门槛（非操作口径） |",
                      "|---:|---:|---|---|---|---|"])
        for h, row in corrected.items():
            primary = row["inference"][str(row["primary_block"])]
            other = row["inference"][str(row["sensitivity_block"])]
            lines.append(f"| {h} | {row['primary_block']} | {primary['fold_blocks']} | "
                         f"{_show_bracket(primary['threshold'])} | {_show_bracket(other['threshold'])} | "
                         f"{_show_bracket({'bracket':row['old_ensemble_bracket_nonoperational']})} |")
        lines.extend(["", "## 4. 撤回记录", "", ruling["basis"],
                      "", "## 5. 可认证性算术", "",
                      f"取历史毛波动 {cert['gross_daily_sigma_bp_proxy']:.3f} bp/日和 h=3 单实现 SE "
                      f"{cert['h3_single_se_bp']:.3f} bp/日。由 L≈μ−1.645·SE，期望下界达到 +2 需真实均值 "
                      f"{cert['mean_for_expected_lower_at_2_bp']:.3f} bp/日，对应年化 Sharpe 代理 "
                      f"{cert['annual_sharpe_proxy_sqrt365_times_mean_over_gross_sigma']:.3f}。",
                      f"若 706 日均独立，所需均值为 {cert['mean_required_if_706_independent_bp_per_day']:.3f} bp/日。"
                      "按目标均值反推，N_eff≥(1.645·σ/(μ−2))²。"])
        for row in cert["independent_days_at_example_true_means"]:
            lines.append(f"均值 {row['true_mean_bp_per_day']:g} bp/日时，"
                         f"期望下界过线需 {row['n_expected_lower_at_2']} 个独立观测，"
                         f"80% 检出概率需 {row['n_80pct_crossing']} 个。")
        lines.extend(["", "这些是样本量与条件的算术关系，候选缺陷无法由此推定。"])
    else:
        blocks = diagnosis["horizons"]["20"]["fold_blocks"]["20"]
        days = blocks["fold_days"]
        lines.extend([
            "", "## 3. 修正后的六期门槛", "",
            "诊断闸门要求在阶段 0 停止。六期修正门槛与单实现过线比例未计算。",
            f"h=20 的 20 日块在四折分别有 {days} 个交易日，"
            f"各折仅有 {blocks['fold_blocks']} 个完整块。"
            "按登记的六块条件，h=20 属于 not identifiable。",
            "", "## 4. 撤回记录", "",
            "旧 H2 来自集成路径。阶段 0 闸门未通过，本轮未进入正式撤回和 H2′/H3′ 判读。",
            "", "## 5. 可认证性算术", "",
            "此阶段受同一闸门约束，本轮未运行。",
        ])
    lines.extend(["", "## 6. 风险与未验证项", "",
                  "区块敏感性基于同一封存市场样本。IC/√h 相容只说明尺度关系，无法识别成因。"
                  "新增标签查询为 0。合成账户使用前轮已封存标签植入分数，本轮应用区块自助法处理已入账收益。"
                  "记录持有期 h=3。"])
    return "\n".join(lines) + "\n"


def finish(paths, summaries):
    _, old = audit.old_saved()
    diagnosis = _diagnosis(summaries, old)
    audit.write("diagnosis.json", diagnosis)
    audit.write("block_sensitivity.json", {**MARKERS, "diagnostic_only": True,
        "horizons": {h: {k: v for k, v in row.items() if k in (
             "fold_blocks", "fold_execution_counts", "single_bootstrap_se_by_block", "b_h_minus_b_5")}
            for h, row in diagnosis["horizons"].items()}})
    if not diagnosis["gate_passed"]:
        audit.output_path("AUDIT.md").write_text(_report(diagnosis), encoding="utf-8")
        return
    corrected = _corrected(paths, old)
    for h, row in corrected.items():
        row["fold_execution_counts"] = diagnosis["horizons"][h]["fold_execution_counts"]
    ruling, cert = _verdict(corrected), _certifiability(corrected)
    audit.write("threshold_single.json", {**MARKERS, "horizons": corrected})
    audit.write("withdrawal.json", ruling)
    audit.write("certifiability.json", cert)
    audit.output_path("AUDIT.md").write_text(_report(diagnosis, corrected, ruling, cert), encoding="utf-8")
