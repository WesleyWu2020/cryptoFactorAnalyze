"""Read-only archive adapter and report for the DFQ advance v2 audit."""

from dataclasses import replace
from hashlib import file_digest, sha256
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from Reinforcement_Learning import advance_v2 as rule

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT / "audits"
OUT = AUDITS / "dfq_v6_advance_v2_2026-12-11"
SEALED = AUDITS / "dfq_v6_eval_audit_2026-12-10"
HORIZON = AUDITS / "dfq_v6_horizon_audit_2026-12-10"
FIX = AUDITS / "dfq_v6_threshold_fix_2026-12-11"
HISTORICAL = ROOT / "runs/dfq_v6_fix_2026-12-10/improve2"
SIGMA_BP = 103.0  # rounded construction input specified in the brief
TARGET_BP = 2.0
YEARS = 2.
HORIZONS = (1, 2, 3, 5, 10, 20)
NORMAL = NormalDist()
ARMS = {
    "placebo": "flow_price_location_placebo_5m_daily_v6",
    "direct_same_formula": "close_vwap_gap_5m_daily",
    "direct_simple_mechanism": "flow_price_corr_5m_daily",
    "candidate": "flow_price_location_5m_daily_v6",
}


def load(path):
    return json.loads(path.read_text())


def _hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify_panel(directory=SEALED):
    digest = _hash(directory / "panel.parquet")
    if digest != load(directory / "panel.json")["sha256"]:
        raise ValueError("sealed panel SHA-256 mismatch")
    return digest


def registration():
    receipt = load(OUT / "registration.json")
    for key, digest_key in (("registration", "sha256"), ("resolved_values", "resolved_values_sha256")):
        raw = json.dumps(receipt[key], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        if sha256(raw).hexdigest() != receipt[digest_key]:
            raise ValueError("registration SHA-256 mismatch")
    if receipt["resolved_values"]["formula_sha256"] != receipt["sha256"]:
        raise ValueError("registered resolution references a different formula")
    return receipt


def _write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _se(archive, hold):
    return archive[str(hold)]["single_bootstrap_se_by_block"]["5"]["median"]


def audit_parameters():
    spec = registration()["registration"]
    horizon = load(HORIZON / "registration.json")
    settings = rule.Thresholds(spec["record_holding_days"], YEARS, 0., seed=spec["seed"],
                               draws=spec["bootstrap_draws"], family_alpha=spec["alpha_family"],
                               family_max=spec["family_max"], anchor=horizon["frozen"]["execution"]["anchor_date"])
    z = rule.critical(settings.family_max, settings)
    archive = load(FIX / "block_sensitivity.json")["horizons"]
    floor = max(TARGET_BP * sqrt(365) / SIGMA_BP, 1.645 / sqrt(YEARS), z / sqrt(YEARS),
                z * _se(archive, 3) * sqrt(365) / SIGMA_BP)
    folds = tuple(rule.Fold(pd.Timestamp(start), pd.Timestamp(end))
                  for start, end in horizon["inference"]["segments"])
    return replace(settings, s_floor=ceil(floor * 100) / 100), SIGMA_BP, folds


def current_condition(se, sigma):
    original_design = load(HISTORICAL / "design.json")["design"]
    original = original_design["inference"]
    alpha = original["alpha"]
    z = NORMAL.inv_cdf(1 - .05)
    required_mean = TARGET_BP + z * se
    return {
        "frozen_code": {
            "design": "Reinforcement_Learning/dfq_v6/flow.py:85",
            "decision": "Reinforcement_Learning/dfq_v6/experiment.py:64",
            "folds_and_support": "Reinforcement_Learning/dfq_v6/experiment.py:71",
            "estimation": "Reinforcement_Learning/dfq_v6/inference.py:105",
            "simultaneous_bound": "Reinforcement_Learning/dfq_v6/inference.py:177",
            "ledger": str((HISTORICAL / "ledger/ledger.json").relative_to(ROOT.parent)),
            "design_artifact": str((HISTORICAL / "design.json").relative_to(ROOT.parent)),
            "mean": "date-paired all-cost long-short candidate minus the strongest direct control; strongest picked by joint-support mean among two controls",
            "comparison_family": 2, "placebo_family": "separate diagnostic",
            "one_sided_family_alpha": alpha, "per_direct_comparison_alpha": alpha / 2,
            "lower_bound_bp_strict": 0, "min_positive_folds_of_four": 3,
            "point_floor_in_boolean": None, "planning_target_bp": TARGET_BP,
            "planning_target_source": "Reinforcement_Learning/dfq_v6/flow.py:86",
            "se": "nonoverlapping block plug-in for planning, moving-block bootstrap SD reported separately; Bonferroni lower percentile for direct comparisons",
            "block_days": original["block_days"], "draws": original["draws"], "seed": original["seed"],
            "fold_segments": load(HORIZON / "registration.json")["inference"]["segments"],
            "archive_decision_text": original_design["primary"]["decision"],
            "archive_calendar_note": original["segments"],
            "current_source_calendar_note": "pooled window for primary inference, separate fold diagnostic",
        },
        "later_capacity_rule": {
            "code": "Reinforcement_Learning/horizon_audit.py:355",
            "artifact": "Reinforcement_Learning/audits/dfq_v6_horizon_audit_2026-12-10/threshold_curve.json",
            "lower_bound_bp_strict": TARGET_BP, "tail_probability": .05,
            "used_ensemble": True, "authorization": "capacity diagnostic, no change to frozen decision",
        },
        "hypothesized_joint_gate_arithmetic": {
            "se_bp": se, "z": z, "sigma_bp": sigma, "target_bp": TARGET_BP,
            "mean_needed_at_observed_boundary_bp": required_mean,
            "annualized_net_sharpe": required_mean / sigma * sqrt(365),
            "mean_needed_if_old_family_correction_applied_to_plus_2_bp": (
                TARGET_BP + NORMAL.inv_cdf(1 - alpha / 2) * se
            ),
            "power_at_true_target_gaussian": .05,
            "true_mean_for_80pct_power_bp": required_mean + NORMAL.inv_cdf(.80) * se,
            "scope": "reconstructs the brief's +2 lower-bound premise with single-account noise, not the historical evaluation Boolean",
        },
    }


def regressions(calibration):
    fits = {}
    for hold in (1, 2, 3, 5):
        rows = calibration["groups"][str(hold)]
        x = [row["achieved_ic"] for row in rows]
        y = [row["net_bp_per_day"] for row in rows]
        slope, intercept = map(float, np.polyfit(x, y, 1))
        if slope <= 0:
            raise ValueError("IC calibration slope must be positive")
        fits[hold] = {"slope": slope, "intercept": intercept, "grid_ic": x,
                      "range_max_ic": max(x)}
    return fits


def derivation(settings, sigma, se, fit, fold_days):
    z = rule.critical(settings.family_max, settings)
    scale = sqrt(365) / sigma
    evidence = z * se
    economic = settings.s_floor / scale
    slope, intercept = fit["slope"], fit["intercept"]
    rows = []
    for floor in (1.645 / sqrt(YEARS), z / sqrt(YEARS), settings.s_floor, settings.s_floor + .50):
        cutoff = floor / scale
        rows.append({"s_floor": floor, "economic_bp": cutoff, "joint_bp": max(cutoff, evidence),
                     "joint_ic": (max(cutoff, evidence) - intercept) / slope,
                     "meets_family_precision_inequality_at_two_years": floor * sqrt(YEARS) >= z})
    return {
        "s_floor": settings.s_floor, "floor_method": registration()["registration"]["economic_formula"],
        "sigma_bp": sigma, "sigma_source": "rounded ex ante construction input fixed in the task",
        "se_h3_bp": se, "nominal_years": YEARS, "nominal_reference_z": 1.645,
        "nominal_reference_s_floor_min": 1.645 / sqrt(YEARS),
        "family_s_floor_min_two_years": z / sqrt(YEARS),
        "observed_fold_days": fold_days, "fold_calendar_years": fold_days / 365,
        "literal_fold_duration_s_floor_min": z / sqrt(fold_days / 365),
        "floor_meets_literal_fold_duration_inequality": settings.s_floor * sqrt(fold_days / 365) >= z,
        "bootstrap_implied_effective_years": (sigma / se) ** 2 / 365,
        "reference_uncorrected_evidence_bp": 1.645 * se,
        "reference_1_16_economic_bp": 1.16 / scale,
        "family_corrected_evidence_bp": evidence, "economic_cutoff_bp": economic,
        "fit": fit, "theoretical_economic_ic": (economic - intercept) / slope,
        "theoretical_joint_ic": (max(economic, evidence) - intercept) / slope,
        "economic_cost_ratio_definition": "full-cost net mean / mean of fee + slippage - signed funding cashflow in daily prior-equity bp; descriptive only",
        "archived_h3_capacity_reference_ic": {"net_zero_approx": .033, "lower_gt_zero_approx": .070,
                                              "lower_gt_2bp_approx": .079},
        "sensitivity": rows,
    }


def certainty(settings, sigma, archive, fits):
    z = rule.critical(settings.family_max, settings)
    power_z = NORMAL.inv_cdf(.80)
    cases = []
    for hold in HORIZONS:
        source = archive[str(hold)]
        counts = [int(fold["min"]) for fold in source["fold_execution_counts"]]
        row = {"h": hold, "rebalances_each_fold_min": counts}
        if min(counts) < 10:
            cases.append({**row, "status": "insufficient"})
            continue
        se = _se(archive, hold)
        effect = (z + power_z) * se
        combined = max(z * se, settings.s_floor * sigma / sqrt(365)) + power_z * se
        slope, intercept = fits[hold]["slope"], fits[hold]["intercept"]
        ic = (effect - intercept) / slope
        cases.append({**row, "status": "identifiable", "single_bootstrap_se_bp": se,
                      "evidence_mde80_bp": effect, "annualized_net_sharpe": effect / sigma * sqrt(365),
                      "required_ic": ic, "outside_archived_grid": ic > fits[hold]["range_max_ic"],
                      "joint_mde80_bp": combined, "joint_required_ic": (combined - intercept) / slope})
    target = .5
    duration = []
    for name, critical in (("nominal", 1.645), ("family", z), ("family_80pct_power", z + power_z)):
        years = (critical / target)**2
        duration.append({"definition": name, "effective_years": years,
                         "independent_daily_observations": ceil(365 * years)})
    return {"rows": cases, "sample_inverse_sharpe_0_5": duration,
            "note": "Gaussian location-shift planning approximation, same rounded sigma reference across holds; IC extrapolations are not measured thresholds"}


def _names(role):
    prefix = HISTORICAL / "ledger" / f"pooled_is_{ARMS[role]}"
    return Path(f"{prefix}_long_short_all_costs.csv"), Path(f"{prefix}_ic.csv")


def read_arm(role, settings, sigma, folds):
    ledger_file, ic_file = _names(role)
    ledger = pd.read_csv(ledger_file, parse_dates=["date"]).set_index("date")
    ic = pd.read_csv(ic_file, parse_dates=["date"]).set_index("date")["rank_ic"]
    normalized = ledger.equity.shift(1, fill_value=1.)
    components = (ledger.price_pnl + ledger.funding_cashflow - ledger.fee - ledger.slippage) / normalized
    if not np.allclose(components, ledger["return"], rtol=0, atol=1e-12):
        raise ValueError("archived ledger fails full-cost reconciliation")
    net = ledger["return"] * 10_000
    scheduled = (ledger.index - pd.Timestamp(settings.anchor)).days % settings.holding_days == 0
    traded = scheduled & (ledger.trade_notional > 0)
    folds = tuple(replace(f, executed_rebalances=int((traded & (ledger.index >= f.start)
                                                      & (ledger.index <= f.end)).sum()))
                  for f in folds)
    result = rule.assess(net, ic, folds, settings.family_max, sigma, settings)
    if result["status"] != "insufficient":
        keep = np.logical_or.reduce([(ledger.index >= f.start) & (ledger.index <= f.end) for f in folds])
        costs = ((ledger.fee + ledger.slippage - ledger.funding_cashflow) / normalized * 10_000)[keep]
        result["net_to_full_costs"] = result["net_mean_bp"] / costs.mean() if costs.mean() > 0 else None
        result["mean_full_costs_bp"] = float(costs.mean())
        result["historical_full_window_mean_rank_ic"] = float(ic.mean())
        result["upper_bp_same_tail"] = result["net_mean_bp"] + result["z"] * result["bootstrap_se_bp"]
        result["economic_floor_excluded_by_upper"] = result["upper_bp_same_tail"] < result["economic_cutoff_bp"]
    if role == "candidate":
        result["status_scope"] = "descriptive application only"
        if result["status"] == "passed":
            result["reverse_fit_flag"] = "反向拟合嫌疑"
            result["independent_recheck"] = rule.independent_hac(net, ic, folds, settings.family_max,
                                                                sigma, settings)
    result["inputs"] = [str(path.relative_to(ROOT.parent)) for path in (ledger_file, ic_file)]
    return result


def validate(calibration, archive, derived, settings, sigma, folds):
    h = settings.holding_days
    fold_days = derived["observed_fold_days"]
    counts = [int(f["min"]) for f in archive[str(h)]["fold_execution_counts"]]
    support = archive[str(h)]["fold_blocks"]["5"]
    blocks = support["fold_blocks"]
    assert sum(support["fold_days"]) == fold_days
    grid = []
    for row in calibration["groups"][str(h)]:
        individuals = []
        for point in calibration["points"]:
            if point["h"] != h or point["target_rho"] != row["target_rho"]:
                continue
            stats = point["net_stats"]
            if (stats["fold_coverage_days"] != fold_days or stats["blocks"] != sum(blocks)
                    or stats["draws_used"] != settings.draws or point["account_status"] != "complete"):
                individuals.append(rule.insufficient("incompatible archived support"))
                continue
            individuals.append(rule.assess_summary(stats["fold_coverage_mean"], stats["bootstrap_se"],
                                                    point["achieved_ic"], counts, blocks,
                                                    settings.family_max, sigma, settings))
        if len(individuals) != 20:
            individuals.append(rule.insufficient("incomplete 20-realization calibration cell"))
        grid.append((row["achieved_ic"], individuals))
    switch = rule.grid_switch(grid, derived["theoretical_economic_ic"])
    switch["archive_seed"] = load(HORIZON / "registration.json")["inference"]["seed"]
    switch["per_grid_status_counts"] = [{status: sum(x["status"] == status for x in results)
                                         for status in ("passed", "not_passed", "insufficient")}
                                        for _, results in grid]
    controls = {role: read_arm(role, settings, sigma, folds) for role in ARMS if role != "candidate"}
    reasons = []
    if not switch["monotone"]:
        reasons.append("植入逐实现通过比例未通过单调检查")
    if switch["first_passing_ic"] is None or switch["last_nonpassing_ic_before_switch"] is None:
        reasons.append("归档格点未括住切换点")
    if switch["relative_deviation"] is not None and switch["relative_deviation"] > .20:
        reasons.append("植入切换点偏离经济筛理论 IC 超过 20%")
    if not all(result["status"] == "not_passed" for result in controls.values()):
        reasons.append("至少一条安慰剂或直接对照未能确认不通过")
    if not controls["placebo"].get("economic_floor_excluded_by_upper"):
        reasons.append("安慰剂未能以同侧显著性排除经济下限")
    if not derived["floor_meets_literal_fold_duration_inequality"]:
        reasons.append("名义两年条件成立，实际折覆盖时长未达到字面时间精度约束")
    candidate = {"status": "skipped", "reason": "触发验证停止规则，候选账本未读取"}
    if not reasons:
        candidate = read_arm("candidate", settings, sigma, folds)
        if candidate["status"] == "passed" and candidate["independent_recheck"]["status"] != "passed":
            reasons.append("候选描述性通过，但独立复算不支持，条件作废")
    return {"grid": switch, "controls": controls, "candidate_descriptive": candidate,
            "status": "unusable" if reasons else "validated",
            "stop_reasons": reasons, "historical_decision_reconsidered": False}


def family_table(settings, sigma, se, fit):
    rows = []
    economic = settings.s_floor * sigma / sqrt(365)
    for m in (3, settings.family_max, 10):
        alpha = settings.family_alpha / m
        z = NORMAL.inv_cdf(1 - alpha)
        cutoff = z * se
        rows.append({"m": m, "one_sided_alpha": alpha, "z": z, "evidence_bp": cutoff,
                     "evidence_ic": (cutoff - fit["intercept"]) / fit["slope"],
                     "joint_ic": (max(economic, cutoff) - fit["intercept"]) / fit["slope"],
                     "valid_at_registered_floor_and_two_years": settings.s_floor * sqrt(YEARS) >= z})
    spec = registration()["registration"]
    return {"method": "Bonferroni", "alpha_family": settings.family_alpha,
            "registered_family_max": settings.family_max,
            "max_promotion_candidates": spec["max_promotion_candidates_with_three_validation_arms"],
            "placebo_and_both_controls_charged": True, "unused_slots_retain_alpha": True,
            "over_budget": spec["family_budget_rule"],
            "sensitivity": rows, "evidence_ic_delta_3_to_10": rows[-1]["evidence_ic"] - rows[0]["evidence_ic"],
            "joint_ic_delta_3_to_10": rows[-1]["joint_ic"] - rows[0]["joint_ic"]}


ADVERSARIAL = """# 这条条件可以怎样被利用

| 利用方式 | 阻断规则 |
|---|---|
| 在多个持有期试到通过 | 一轮登记一个推进用期限。h=3 是冻结记录期限。其余期限只作构造能力诊断，禁止将最优期限带回同一确认样本。 |
| 每次加一个候选来维持小族 | 一轮固定四个槽位，其中候选最多一个。未用名额保留预算。超出登记另起独立轮，同一确认样本的尝试仍累积计数。 |
| 用毛收益或单腿取代净收益 | 入口只允许全成本多空日账。逐日用价格损益、签名资金费、费用和滑点对回净回报，证据和经济指标用同一序列。 |
| 把安慰剂重新划入独立诊断族以稀释校正 | 安慰剂与两个直接对照都占四槽。角色及分母先锁定，禁止重新分组、重复计数调整和退还未用 alpha。 |
| 丢掉不可识别折或填补缺口 | 原四折全部保留。每折必须达到十次独立排期调仓和六个完整块，缺日或统计量缺失直接记 insufficient，无区间。 |
| 事后调 S_floor 或重解切换点 | 公式、数值解析、族规模和停止规则带 SHA-256。敏感性不可用于选阈值，未通过验证就停止。 |
| 用集成平均代替单实现 | 只评单账户净收益序列或相同设计的单实现归档统计量。每个格点先逐实现判读，然后统计通过比例，绝不使用集成 SE。 |
| 跨多个点或多次变更定义挑验证结果 | 既有五个格点和 20 次实现全部计入。严格单调、理论值 ±20% 和安慰剂排除全部预登记。 |
| 候选先通过后再调整经济定义 | 候选读取必须在已知案例验证之后。描述性通过触发「反向拟合嫌疑」与同折独立解析 HAC 复算，复算不支持则条件作废。 |
"""


def _markdown(derived, old, cert, validation, family, panel):
    d = derived
    a = old["hypothesized_joint_gate_arithmetic"]
    lines = [
        "# DFQ 推进条件 v2",
        "",
        "## 1. 结论",
        "",
        f"拟议条件要求全成本配对净收益的族校正单侧下界大于零且年化净 Sharpe ≥ {d['s_floor']:.2f}，"
        f"h=3 对应规划 IC {d['theoretical_joint_ic']:.5f}。本次历史验证触发停止，现有样本未认证这条条件。",
        "",
        "## 2. 现行条件的算术",
        "",
        f"单实现 5 日块 SE 为 {a['se_bp']:.3f} bp/日。以单尾 5% 计，观测均值至少要越过 "
        f"+2 + {a['z']:.5f} × {a['se_bp']:.3f} = {a['mean_needed_at_observed_boundary_bp']:.3f} bp/日，"
        f"折算年化净 Sharpe {a['annualized_net_sharpe']:.3f}。若真效应恰为 +2，"
        f"高斯近似下认证概率只有 5%，达到 80% 功效需 {a['true_mean_for_80pct_power_bp']:.3f} bp/日。"
        "若对两直接对照另按原版 5% 族错误率校正，+2 下界对应的点估计约为 11.61 bp/日。",
        "",
        "冻结 v6 实际用的是相对最强直接对照的全成本日配对差，同时下界 >0 且原四折至少三折为正。"
        "+2 是原版功效规划目标，后续能力曲线另采用 >+2 的装置阈值。"
        "两者的源码、统计量和产物位置见 [current_condition.json](current_condition.json)。",
        "",
        "## 3. 新条件完整定义",
        "",
        "证据门在固定 UTC 折内逐日将全成本多空账户净收益与确定性零净收益参考配对。"
        "按本折日数加权汇总。移动块长取 max(5, h)，仅使用折内连续日，"
        "单次实现的 10,000 次块自助 SD 用于构造正态近似单侧下界。"
        "原四折中任一折少于 10 次独立调仓或少于六个完整块即 insufficient，禁止给区间。",
        "",
        f"经济筛以 σ={d['sigma_bp']:.0f} bp/日为固定尺度，净收益年化 Sharpe ≥ {d['s_floor']:.2f}"
        f"（{d['economic_cutoff_bp']:.3f} bp/日）。另报净收益除以费用、滑点和签名资金费合成的净成本。"
        "经济筛和证据门均用同一折内净均值。族错误率 10%，单比较单侧 2.5%，z=1.95996。"
        "每轮固定四槽，一名候选、一个安慰剂及两个直接对照。以同一确认样本增加槽位或期限均无效。",
        "",
        f"按题设 T=2、z=1.645 独立复算，S_floor 下界为 {d['nominal_reference_s_floor_min']:.5f}，"
        f"使用实际族临界值时为 {d['family_s_floor_min_two_years']:.5f}。"
        f"题设 z 对应证据线 {d['reference_uncorrected_evidence_bp']:.3f} bp/日，"
        f"Sharpe 1.16 对应 {d['reference_1_16_economic_bp']:.3f} bp/日。"
        f"实际校正证据线 {d['family_corrected_evidence_bp']:.3f} bp/日。"
        "S_floor 取经济目标、名义精度和单实现噪声精度三者所需下限的最大值，再向上取两位小数。"
        f"冻结四折覆盖 {d['observed_fold_days']} 日，字面取 T={d['fold_calendar_years']:.3f} 年时"
        f"同一不等式要求 Sharpe ≥ {d['literal_fold_duration_s_floor_min']:.3f}。"
        "两年是构造参考，不能作为四折推断样本的实际时长。",
        "",
        f"构造拟合为净收益 = {d['fit']['intercept']:.3f} + {d['fit']['slope']:.3f} × IC，"
        f"经济筛理论 IC {d['theoretical_economic_ic']:.5f}。拟合使用归档全开发窗的结构映射，"
        "验证使用冻结四折净均值。h=3 旧装置参考为 IC≈0.033 净零、0.070 下界>0、0.079 下界>+2。"
        "这些是校准参照，采用单实现推断后的可认证性以本轮验证为准。",
        "",
        "| S_floor | 经济筛 bp/日 | 两门所需 bp/日 | 理论 IC | 两年族精度不等式 |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in d["sensitivity"]:
        ok = "满足" if row["meets_family_precision_inequality_at_two_years"] else "不满足"
        lines.append(f"| {row['s_floor']:.4f} | {row['economic_bp']:.3f} | {row['joint_bp']:.3f} | "
                     f"{row['joint_ic']:.5f} | {ok} |")
    lines += [
        "",
        f"反事实族规模从 3 到 10，证据门所需 IC 增加 {family['evidence_ic_delta_3_to_10']:.5f}，"
        f"保留固定经济筛时联合 IC 增加 {family['joint_ic_delta_3_to_10']:.5f}。实际登记上限为 4。",
        "",
        "## 4. 可认证性表",
        "",
        "| h | 各折调仓次数 | 单实现 SE bp/日 | 证据门 80% 功效净效应 bp/日 | 年化净 Sharpe | 所需 IC | 两门 80% 功效 bp/日 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in cert["rows"]:
        counts = "/".join(map(str, row["rebalances_each_fold_min"]))
        if row["status"] == "insufficient":
            lines.append(f"| {row['h']} | {counts} | insufficient | — | — | — | — |")
            continue
        extrapolation = "（外推）" if row["outside_archived_grid"] else ""
        lines.append(f"| {row['h']} | {counts} | {row['single_bootstrap_se_bp']:.3f} | "
                     f"{row['evidence_mde80_bp']:.3f} | {row['annualized_net_sharpe']:.3f} | "
                     f"{row['required_ic']:.5f}{extrapolation} | {row['joint_mde80_bp']:.3f} |")
    inv = cert["sample_inverse_sharpe_0_5"]
    lines += [
        "",
        f"Sharpe 0.5 的独立观测算术给出 {inv[0]['effective_years']:.2f} 有效年、"
        f"{inv[0]['independent_daily_observations']:,} 个日等价观测（z=1.645）。"
        f"四槽族校正下是 {inv[1]['effective_years']:.2f} 年、"
        f"{inv[1]['independent_daily_observations']:,} 个日等价观测；若另要求 80% 功效，"
        f"需要 {inv[2]['effective_years']:.2f} 有效年。日等价观测量与实际调仓次数分别计量。",
        "",
        "## 5. 条件自身的验证结果",
        "",
        "推导时已知道候选的历史结果，因此本轮不是盲测。公式是在本轮读取案例产物前登记的。"
        "历史植入 SE 来自同样 5 日块、四折全覆盖的单实现归档，历史抽样种子 20261210，"
        "本轮日账重新抽样使用所登记的 20261211。没有新建账本。",
        "",
        "| 实测格点均值 IC | 逐实现通过数 |",
        "|---:|---:|",
    ]
    for row, counts in zip(validation["grid"]["rows"], validation["grid"]["per_grid_status_counts"]):
        lines.append(f"| {row['ic']:.5f} | {counts['passed']}/{row['realizations']} |")
    grid = validation["grid"]
    switch = grid["first_passing_ic"]
    if switch is not None:
        lines += ["", f"首个超过半数通过的格点 IC 为 {switch:.5f}，与经济筛理论值相差 "
                      f"{grid['relative_deviation']:.2%}。通过比例单调检查结果为 "
                      f"{'满足' if grid['monotone'] else '失败'}。"
                      "每档只有 20 次，单个实现就改变 5 个百分点。"]
    lines += [
        "",
        "| 已知案例 | 历史全窗 RankIC | 净均值 bp/日 | 族校正下界 bp/日 | 条件结果 |",
        "|---|---:|---:|---:|---|",
    ]
    for role, result in validation["controls"].items():
        if result["status"] == "insufficient":
            lines.append(f"| {role} | — | — | — | insufficient |")
        else:
            lines.append(f"| {role} | {result['historical_full_window_mean_rank_ic']:.5f} | "
                         f"{result['net_mean_bp']:.3f} | {result['lower_bp']:.3f} | "
                         f"{result['status']} |")
    placebo = validation["controls"]["placebo"]
    if placebo.get("economic_floor_excluded_by_upper"):
        lines += ["", f"安慰剂的同显著性单侧上界为 {placebo['upper_bp_same_tail']:.3f} bp/日，"
                      f"低于经济筛 {d['economic_cutoff_bp']:.3f} bp/日。两个对照的门控依据为净收益，"
                      "JSON 保留四折和全窗的 RankIC。"]
    candidate = validation["candidate_descriptive"]
    lines += [
        "",
        f"候选仅允许描述性应用，本次状态为 `{candidate['status']}`。"
        f"{candidate.get('reason', '')}。历史 `evaluated_not_passed` 保持原记录。",
        "",
        "停止原因",
        "",
        *[f"- {reason}" for reason in validation["stop_reasons"]],
        "",
        "## 6. 对抗性复核",
        "",
        "[这条条件可以怎样被利用](adversarial.md) 逐项记录现有阻断规则。",
        "",
        "## 7. 生效范围",
        "",
        "本轮条件未生效。通过预登记验证的条件只适用于后续确认轮，历史裁决保留。"
        "本次标签查询 0、新账本 0、2026 标签数据 0。",
        "",
        "功效和下界使用高斯近似。现有格点只能括住切换位置，"
        "超出格点的 IC 属于线性外推，无法用这批归档验证。",
        "",
        f"封存面板 SHA-256 `{panel}`。",
        "",
    ]
    return "\n".join(lines)


def run():
    receipt = registration()
    panel = verify_panel()
    settings, sigma, folds = audit_parameters()
    if settings.s_floor != receipt["resolved_values"]["s_floor"]:
        raise ValueError("economic floor differs from the registered resolution")
    archive = load(FIX / "block_sensitivity.json")["horizons"]
    old = current_condition(_se(archive, 3), sigma)
    _write("current_condition.json", old)
    calibration = load(HORIZON / "horizon_calibration.json")
    fits = regressions(calibration)
    derived = derivation(settings, sigma, _se(archive, 3), fits[3],
                         sum((f.end - f.start).days + 1 for f in folds))
    _write("derivation.json", derived)
    cert = certainty(settings, sigma, archive, fits)
    _write("certifiable.json", cert)
    validation = validate(calibration, archive, derived, settings, sigma, folds)
    _write("validation.json", {**validation, "sealed_panel_sha256": panel, "label_queries": 0,
                               "new_ledgers": 0})
    family = family_table(settings, sigma, _se(archive, 3), fits[3])
    _write("family.json", family)
    (OUT / "adversarial.md").write_text(ADVERSARIAL)
    (OUT / "ADVANCE_V2.md").write_text(_markdown(derived, old, cert, validation, family, panel))
    print(f"{validation['status']} | candidate={validation['candidate_descriptive']['status']} | label_queries=0")
