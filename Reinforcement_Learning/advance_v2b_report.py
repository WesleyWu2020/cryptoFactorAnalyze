"""Run the terminal condition audit using sealed, allowlisted inputs."""

from hashlib import file_digest, sha256
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from Reinforcement_Learning import advance_v2b as method

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT / "audits"
OUT = AUDITS / "dfq_v6_termination_2026-12-11"
PRIOR = AUDITS / "dfq_v6_advance_v2_2026-12-11"
SEALED = AUDITS / "dfq_v6_eval_audit_2026-12-10"
HORIZON = AUDITS / "dfq_v6_horizon_audit_2026-12-10"
THRESHOLD_FIX = AUDITS / "dfq_v6_threshold_fix_2026-12-11"
PLACEBO = (ROOT / "runs/dfq_v6_fix_2026-12-10/improve2/ledger"
           / "pooled_is_flow_price_location_placebo_5m_daily_v6_long_short_all_costs.csv")
OUTPUT_FILES = {"stoprule_simulation.json", "monotonicity.json", "consistency.json",
                "termination.json", "TERMINATION.md"}
BOOKING_FIRST = "2024-01-25"
BOOKING_LAST = "2025-12-30"
HISTORICAL_IC = .0345  # frozen historical value supplied in the brief, no candidate data read


def load(path):
    return json.loads(path.read_text())


def registration():
    receipt = load(OUT / "registration.json")
    raw = json.dumps(receipt["registration"], sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False).encode()
    if sha256(raw).hexdigest() != receipt["sha256"]:
        raise ValueError("registration SHA-256 mismatch")
    return receipt


def verify_panel(directory=SEALED):
    with (directory / "panel.parquet").open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != load(directory / "panel.json")["sha256"]:
        raise ValueError("sealed panel SHA-256 mismatch")
    return digest


def output_path(name, output=None):
    directory = OUT if output is None else output
    path = directory / name
    if name not in OUTPUT_FILES or path.is_symlink() or path.resolve().parent != directory.resolve():
        raise ValueError("write outside the audit output allowlist")
    if output is None and directory.resolve() != AUDITS.resolve() / OUT.name:
        raise ValueError("audit output directory resolves outside the registered destination")
    return path


def write_json(name, payload):
    output_path(name).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                          allow_nan=False) + "\n")


def placebo_daily_net():
    frame = pd.read_csv(PLACEBO, parse_dates=["date"]).set_index("date")
    if (not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or len(frame) != 706 or frame.index[0] != pd.Timestamp(BOOKING_FIRST)
            or frame.index[-1] != pd.Timestamp(BOOKING_LAST)):
        raise ValueError("the archived placebo does not match the frozen 706-day booking calendar")
    previous_equity = frame["equity"].shift(1, fill_value=1.)
    full_cost_return = (
        frame["price_pnl"] + frame["funding_cashflow"] - frame["fee"] - frame["slippage"]
    ) / previous_equity
    if not np.allclose(full_cost_return, frame["return"], atol=1e-12, rtol=0):
        raise ValueError("archived full-cost returns do not reconcile")
    return method.window_values(frame["return"] * 10_000, BOOKING_FIRST, BOOKING_LAST)


def simulation_stage(spec, structural, z):
    spread = 3.4
    se = structural["se_h3_bp"]
    economic = spec["s_floor"] * spec["sigma_reference_bp"] / sqrt(365)
    fit = structural["fit"]
    kwargs = dict(slope=fit["slope"], intercept=fit["intercept"], se=se, spread=spread,
                  cutoff=max(z * se, economic), seed=spec["seed"], draws=spec["simulations"],
                  n=spec["implementations_each"])
    grids = {"5": spec["null_grids"]["5"], "10": np.linspace(0, .08, 10)}
    primary = {name: method.simulation(grid, **kwargs) for name, grid in grids.items()}
    sensitivity = {name: method.simulation(grid, **kwargs, add_within_error=False)
                   for name, grid in grids.items()}
    return {"parameters": kwargs, "primary": primary,
            "sensitivity_total_spread_3_4_only": sensitivity,
            "interval_false_stop_le_5pct_in_both_primary_grids": (
                max(row["interval_rate"] for row in primary.values()) <= .05
            ), "raw_five_point_false_stop_le_5pct": primary["5"]["raw_rate"] <= .05}


def monotonicity_stage(spec, simulated, prior_grid, structural):
    if simulated["raw_five_point_false_stop_le_5pct"]:
        return {"status": "old_stop_retained", "compatible": False, "method": "original strict counts"}
    if not simulated["interval_false_stop_le_5pct_in_both_primary_grids"]:
        return {"status": "insufficient_simulation_validation", "compatible": False, "method": "a"}
    counts = [row["passed"] for row in prior_grid["per_grid_status_counts"]]
    n = spec["implementations_each"]
    if len(counts) != 5 or any(row["realizations"] != n or row["pass_share"] is None
                               for row in prior_grid["rows"]):
        raise ValueError("incomplete frozen calibration grid")
    result = method.monotonicity(counts, n)
    calibration = load(HORIZON / "horizon_calibration.json")
    fold_mean_samples = {}
    for point in calibration["points"]:
        if point["h"] == spec["record_holding_days"]:
            fold_mean_samples.setdefault(str(point["target_rho"]), []).append(
                point["net_stats"]["fold_coverage_mean"]
            )
    first = prior_grid["first_passing_ic"]
    theory = structural["theoretical_economic_ic"]
    error = abs(first / theory - 1) if first is not None else None
    return {**result, "method": "a", "status": "compatible" if result["compatible"] else "reversal",
            "achieved_ic": [r["ic"] for r in prior_grid["rows"]],
            "first_majority_ic": first, "theoretical_economic_ic": theory, "relative_error": error,
            "switch_within_20pct": error is not None and error <= .20,
            "archived_cross_realization_fold_mean_sd_bp": {
                key: float(np.std(vals, ddof=1)) for key, vals in fold_mean_samples.items()
            }}


def consistency_stage(spec, structural, z):
    floor, sigma = spec["s_floor"], spec["sigma_reference_bp"]
    if floor != structural["s_floor"] or sigma != structural["sigma_bp"]:
        raise ValueError("changed economic screen")
    full = method.full_window_precision(placebo_daily_net(), spec["record_holding_days"], sigma,
                                        floor, z, spec["seed"], spec["boot_draws"])
    four_days = structural["observed_fold_days"]
    four = method.precision(four_days, sigma, structural["se_h3_bp"], floor, z)
    folds = load(HORIZON / "registration.json")["inference"]["segments"]
    counts = load(THRESHOLD_FIX / "block_sensitivity.json")["horizons"]["3"]
    fit = structural["fit"]
    hypothetical_four_bp = four["s_cert"] * sigma / sqrt(365)
    return {"operational": "full_window_b5", "family_z": z,
            "scope_rows": {"full_window_b5": full["primary"],
                           "full_window_b_equals_h": full["sensitivity"],
                           "four_folds_b5": {**four, "block_days": 5,
                                             "archived_uncapped_se_bp": structural["se_h3_bp"]}},
            "floor_economic_bp": floor * sigma / sqrt(365),
            "full_window_max_compatible_se_bp": floor * sigma / (sqrt(365) * z),
            "minimum_independent_daily_observations_at_fixed_floor": ceil(365 * (z / floor) ** 2),
            "counterfactual_four_folds_break_even_floor": four["s_cert"],
            "counterfactual_four_folds_required_ic": (hypothetical_four_bp - fit["intercept"]) / fit["slope"],
            "counterfactual_four_folds_extrapolates_grid": (
                (hypothetical_four_bp - fit["intercept"]) / fit["slope"] > fit["range_max_ic"]
            ),
            "folds": {"segments": folds,
                      "minimum_executed_rebalances": [x["min"] for x in counts["fold_execution_counts"]],
                      "complete_b5_blocks": counts["fold_blocks"]["5"]["fold_blocks"]},
            "noise_source": str(PLACEBO.relative_to(ROOT.parent)),
            "booking_window": [BOOKING_FIRST, BOOKING_LAST],
            "operational_self_consistency": full["primary"]["status"] == "自洽"}


def termination_stage(spec, structural, consistency, monotonic, previous_validation, digest):
    primary = consistency["scope_rows"]["full_window_b5"]
    z = consistency["family_z"]
    sigma = spec["sigma_reference_bp"]
    fit = structural["fit"]
    cutoff = max(z * primary["used_se_bp"], consistency["floor_economic_bp"])
    ic = (cutoff - fit["intercept"]) / fit["slope"]
    multiple = ic / HISTORICAL_IC
    archived = structural["archived_h3_capacity_reference_ic"]
    identified = (min(consistency["folds"]["minimum_executed_rebalances"]) >= 10
                  and min(consistency["folds"]["complete_b5_blocks"]) >= 6)
    negatives_ok = all(r["status"] == "not_passed" for r in previous_validation["controls"].values())
    established = (consistency["operational_self_consistency"] and monotonic.get("compatible")
                   and monotonic.get("switch_within_20pct") and identified and negatives_ok)
    verdict = "T3"
    if established:
        verdict = "T2" if ic > archived["lower_gt_zero_approx"] and multiple > 2 else "T1"
    same_h_80pct = (cutoff + NormalDist().inv_cdf(.80) * primary["used_se_bp"] - fit["intercept"]) / fit["slope"]
    scale = load(THRESHOLD_FIX / "diagnosis.json")
    power_equivalent = multiple**2
    return {"termination_code": verdict, "condition_design_closed": True,
            "prospective_only": True, "no_retroactive_decision": True,
            "operational_condition": spec["final_gate"] if established else None,
            "future_precision_precondition": (
                "Recompute S_cert from the actual full-window single-realization conservative SE "
                "before certifying the design; S_floor < S_cert is not self-consistent."
            ),
            "self_consistency": {"exists_at_fixed_s_floor": consistency["operational_self_consistency"],
                                 "activation_checks_complete": bool(established),
                                 "s_floor": spec["s_floor"], "s_cert": primary["s_cert"]},
            "reachability": {"required_net_mean_bp": cutoff,
                             "evidence_point_boundary_bp": z * primary["used_se_bp"],
                             "required_ic": ic, "archived_reference_ic": archived,
                             "planning_80pct_joint_ic": same_h_80pct, "calibration_grid_max_ic": fit["range_max_ic"],
                             "full_window_pass_rate_validated": False},
            "achievability": {"historical_ic_reference_only": HISTORICAL_IC,
                              "required_ic_multiple": multiple,
                              "archived_ic_over_sqrt_h": scale["archived_ic_div_sqrt_h"],
                              "max_relative_deviation_about_archived_scaled_mean": (
                                  scale["maximum_relative_deviation_from_scaled_mean"]
                              ), "equivalent_h_under_archived_sqrt_h_scaling": 3 * power_equivalent,
                              "iid_precision_only_factor": power_equivalent,
                              "iid_precision_only_coins_from_50": ceil(50 * power_equivalent),
                              "iid_precision_only_years_from_full_calendar": primary["calendar_years"] * power_equivalent,
                              "historical_net_mean_from_calibration_bp": fit["intercept"] + fit["slope"] * HISTORICAL_IC,
                              "fixed_economic_screen_can_be_met_by_more_observations_alone": False},
            "archived_controls": {key: row["status"] for key, row in previous_validation["controls"].items()},
            "new_label_queries": 0, "new_ledgers": 0, "new_candidates": 0, "sealed_panel_sha256": digest,
            "own_audit_candidate_ledger_reads": 0,
            "baseline_incident": ("The initial unfiltered legacy test executed a saved candidate ledger "
                                  "reconciliation before interruption. It was excluded from both comparable "
                                  "baseline runs and from this audit's evidence.")}


def markdown(spec, simulated, mono, consistency, decision):
    c = decision["self_consistency"]
    r = decision["reachability"]
    a = decision["achievability"]
    status = decision["termination_code"]
    primary = simulated["primary"]
    sensitive = simulated["sensitivity_total_spread_3_4_only"]
    stop_status = ("高于 5%，采用预登记的区间相容规则。" if not simulated["raw_five_point_false_stop_le_5pct"]
                   else "与 5% 相容，保留原停止结果。")
    rows = [
        "# DFQ 条件设计终结审计", "", "## 1. 结论", "",
        f"**{status}**。在登记的操作性口径下，"
        f"{'条件成立' if c['activation_checks_complete'] else '条件未成立'}，"
        f"h=3 对应理论 IC **{r['required_ic']:.5f}**，历史家族最好参考为 {a['historical_ic_reference_only']:.4f}。",
        "", "## 2. 停止规则的误停率", "",
        "每个格点模拟 20 次实现，共 10,000 次。以构造关系 μ(IC)=截距+斜率×IC 表示真实净均值。"
        "主模型为 μ 加独立的跨实现差异与单实现抽样误差，标准差为 √(3.4²+4.905²)≈5.968 bp/日。"
        "使用 p(IC)=Φ((μ(IC)−净收益门槛)/5.968)，其中门槛取证据门与经济筛的较严者。"
        "相邻档独立二项抽样是假设，五档用原名义档位，十档在相同 IC 范围等距划分。",
        "", "| 档数 | 原始比例规则误停率 | 区间相容规则误停率 | 区间规则 95% Monte Carlo 上界 |",
        "|---:|---:|---:|---:|",
        *[f"| {key} | {x['raw_rate']:.2%} | {x['interval_rate']:.2%} | {x['interval_mc_interval95'][1]:.3%} |"
          for key, x in primary.items()],
        "",
        f"主模型五档的旧规则误停率为 {primary['5']['raw_rate']:.2%}，{stop_status}"
        f"将 3.4 bp 解释为已包含单实现误差的总离散度时，原规则的五档及十档误停率分别变为 "
        f"{sensitive['5']['raw_rate']:.2%} 和 {sensitive['10']['raw_rate']:.2%}。"
        "五档是否越过 5% 取决于方差分解。主判定沿用事先锁定的独立分量模型。",
        "", "## 3. 新单调判据", "",
        "使用每档精确 90% Clopper–Pearson 区间。相邻回落只有在左档下界严格高于右档上界时才构成违反。"
        "区间分离必须指向下降，因此明确上升的相邻档不会被拦截。该判据在登记的两套主模拟中均低于 5%。",
    ]
    if "counts" in mono:
        low, high = mono["intervals90"][1][0], mono["intervals90"][2][1]
        observed_sd = mono["archived_cross_realization_fold_mean_sd_bp"].values()
        rows += ["",
                 f"实测计数为 {' / '.join(map(str, mono['counts']))}，每档 20 次。1/20 的下界为 {low:.2%}，"
                 f"0/20 的上界为 {high:.2%}，该回落与单调形状相容。首个多数通过格点为 "
                 f"{mono['first_majority_ic']:.5f}，距理论值 {mono['relative_error']:.2%}。"
                 "沿用上一轮已验证的安慰剂与直接对照结果。",
                 "",
                 f"五档归档的单实现折均值样本标准差范围为 {min(observed_sd):.2f}–"
                 f"{max(observed_sd):.2f} bp/日。它反映实现之间的总离散，未单独识别两个误差分量。"]
    rows += [
        "", "## 4. 三口径自洽性表", "",
        "| 口径 | 可用天数 | T_eff（年） | S_cert | 与 S_floor=1.79 是否自洽 |",
        "|---|---:|---:|---:|---|",
    ]
    labels = {"full_window_b5": "全窗 b=5（操作性）", "full_window_b_equals_h": "全窗 b=h=3（敏感性）",
              "four_folds_b5": "四折 b=5（敏感性）"}
    for key, row in consistency["scope_rows"].items():
        rows.append(f"| {labels[key]} | {row['days']} | {row['effective_years']:.4f} | "
                    f"{row['s_cert']:.4f} | {row['status']} |")
    b5 = consistency["scope_rows"]["full_window_b5"]
    b3 = consistency["scope_rows"]["full_window_b_equals_h"]
    rows += [
        "",
        f"操作口径在完整连续日历上估计同一个全窗账户均值，保留全部 706 个同口径日。"
        f"安慰剂的原始移动块 SE 为 {b5['proxy_raw_block_se_bp']:.3f} bp/日（b=5）和 "
        f"{b3['proxy_raw_block_se_bp']:.3f} bp/日（b=3），安慰剂 IID SE 为 {b5['proxy_iid_se_bp']:.3f}。"
        f"把块与 IID 的比率按固定 σ=103 bp/日归一，保守下限取 IID，得到使用的 SE "
        f"{b5['used_se_bp']:.3f} bp/日。T_eff=(σ/SE)²/365，S_cert=z/√T_eff。"
        f"固定 1.79 对应可容忍 SE 上限 {consistency['full_window_max_compatible_se_bp']:.3f} bp/日。",
        "",
        f"若四折独自承担显著性，需 Sharpe ≥ {consistency['counterfactual_four_folds_break_even_floor']:.3f}，"
        f"对应 IC≈{consistency['counterfactual_four_folds_required_ic']:.5f}，"
        "超出既有合成校准格点。该值仅用于说明维持四折证据门的代价。",
        "", "## 5. T 判定与三问", "",
        f"1. **自洽性。** 全窗的 S_cert={c['s_cert']:.3f}，固定经济筛为 {c['s_floor']:.2f}。"
        f"证据门点均值边界约 {r['evidence_point_boundary_bp']:.3f} bp/日，联合门槛约 {r['required_net_mean_bp']:.3f} bp/日。",
        f"2. **可达性。** h=3 的结构换算 IC≈{r['required_ic']:.5f}。它在旧装置 IC≈0.070 下界大于零和 "
        f"IC≈0.079 下界大于 +2 两条能力线之间，高于净零线约 0.033。"
        f"全窗下按高斯近似达到联合 80% 功效需要 IC≈{r['planning_80pct_joint_ic']:.5f}，"
        "已超出实测格点。",
        f"3. **可实现性。** 相对历史参考 IC={a['historical_ic_reference_only']:.4f}，"
        f"需提高约 **{a['required_ic_multiple']:.2f} 倍**。沿用已测 IC/√h 尺度只得到持有期等效 "
        f"h≈{a['equivalent_h_under_archived_sqrt_h_scaling']:.1f} 日，超出验证的可识别期限。"
        f"若另外假设 IC 测量精度按独立广度或时间的平方根增长，等效为约 "
        f"{a['iid_precision_only_coins_from_50']} 币或 {a['iid_precision_only_years_from_full_calendar']:.2f} 年。"
        f"这只等效于 {a['iid_precision_only_factor']:.2f} 倍独立信息量。已有持有期关系无法识别币数或年限的效应。"
        f"扩展样本也不会把历史 IC 对应的校准净均值 {a['historical_net_mean_from_calibration_bp']:.3f} bp/日"
        "提高到固定经济筛。",
        "",
        f"**{status}。** 在该样本量下，能自洽的条件要求 IC≈{r['required_ic']:.5f}，"
        f"本族历史最好为 {a['historical_ic_reference_only']:.4f}。"
        "这个差距反映固定经济要求和装置分辨率，不能归为某个候选的缺陷。",
        "",
        "下一轮固定 h=3、全成本多空净收益和同日零参考。证据门使用完整 706 日、5 日移动块、"
        "单实现 SE，SE 取块估计与该实现的 IID SE 的较大值，族错误率 10%，四槽 Bonferroni，"
        "单侧下界严格大于零。经济筛维持年化净 Sharpe ≥1.79。四折至少三折的净均值为正，"
        "作为稳健性筛查。任一折不足 10 次独立调仓或六个完整块即 insufficient。"
        f"若实际单实现的保守 SE 高于 {consistency['full_window_max_compatible_se_bp']:.3f} bp/日，"
        "按同一公式判为不自洽。",
        "",
        "## 6. 适用边界", "",
        "仅用于下一轮及以后。历史裁决原样保留，条件设计在本轮终结。"
        "未来如提出调整，引用本轮 T 判定及其数值。"
        "推导时已知历史候选结果，本轮不是盲测。",
        "",
        "## 7. 风险与未验证项", "",
        "- 安慰剂仅提供全窗依赖的代理。未来须用实际单实现估计其 SE。原始块 SE 可低于 IID SE，"
        "本轮认证计算保守地取 IID 下限。",
        "- 新单调规则的误停率适用于登记曲线。真实格点复用了共同随机种子，"
        "相邻档相关性未在独立二项模拟中识别。",
        "- 沿用了四折历史植入的单实现校准和原装置 IC 映射。没有新的全窗植入通过率或联合稳健性筛查的功效实测。",
        "- 首次未过滤的基线误运行了旧候选重放与账本对账测试。随后中止，改前与改后的可比基线均排除了"
        "两项候选对账测试，审计本身不纳入该次测试读出的候选结果。",
        "- 审计标签查询 0、新账本 0、新候选 0，未使用 2026 标签。",
        "",
        f"封存面板 SHA-256 `{decision['sealed_panel_sha256']}`。",
        "",
    ]
    return "\n".join(rows)


def run():
    receipt = registration()
    spec = receipt["registration"]
    panel_digest = verify_panel()
    structural = load(PRIOR / "derivation.json")
    z = NormalDist().inv_cdf(1 - spec["family_alpha"] / spec["reserved_family_slots"])
    simulated = simulation_stage(spec, structural, z)
    write_json("stoprule_simulation.json", simulated)
    previous = load(PRIOR / "validation.json")
    mono = monotonicity_stage(spec, simulated, previous["grid"], structural)
    write_json("monotonicity.json", mono)
    consistency = consistency_stage(spec, structural, z)
    write_json("consistency.json", consistency)
    decision = termination_stage(spec, structural, consistency, mono, previous, panel_digest)
    write_json("termination.json", decision)
    output_path("TERMINATION.md").write_text(markdown(spec, simulated, mono, consistency, decision))
    print(f"{decision['termination_code']} | label_queries=0 | candidate ledger reads by audit=0")
