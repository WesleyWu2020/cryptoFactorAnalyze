#!/usr/bin/env python3
"""Run the DFQ v6 horizon diagnostic, using only the sealed development panel."""

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from Reinforcement_Learning import horizon_audit as audit
from Reinforcement_Learning.horizon_audit import MARKERS, diag, prior

BASE_RUNS = 20
NULL_RUNS = 120
BUDGET_SECONDS = 5400
RULES = {
    "H1": ("在六个期限已完成时，按首个四折 90% 下界严格大于 +2 bp/日的实测 IC 取 argmin，平手取较短 h。全部右删失则无 h*。",
           "封存面板可运行六期合成账户；选择只依赖装置网格。"),
    "H2": ("仅当 T(h*) < C(h*) 才建议下一轮针对该期限预注册复评，符号留出 60/34、Holm 校正、四折 90% 同时下界，比较族仅候选、两个直接对照和安慰剂。",
           "封存面板含冻结候选分数和六期同支持标签，可与合成网格对照。"),
    "H3": ("若所有期限 T(h) ≥ C(h)，该族在当前广度和成本的已测网格下不可过线，退出晋升通道。右删失期限只有候选未超过最高测试 IC 才能计入 H3；缺期限不判 H3。",
           "六期校准网格和每期匹配支持上的候选 IC；无精确连续阈值。"),
    "H4": ("若有限 T(h) 单调不升且 h*=20，报告 h=20 有效观测。没有成本与依赖的反事实分解时明确报告不可分解。",
           "四折日计可估 N/h 和自相关有效 N，观察到成本分量但没有反事实分解。"),
    "H5": ("记录期限保持 h=3。采用其他期限须另起预注册轮次。",
           "冻结记录由上一轮审计及原始记录引用。"),
    "H6": ("结论标为已知信息下的探索性。期限选择并非盲选，下一轮证据由预注册的符号留出和折条件承担。",
           "候选 IC 期限曲线已在前一轮报告可见。"),
}


def protected_receipt():
    common = prior.common
    candidates = {
        common.ROOT / "factor_common/data_provider.py",
        *(common.ROOT / path for path in common.LEDGER_PATH_FILES),
        *(common.ROOT / "Reinforcement_Learning/dfq_v6").glob("*"),
    }
    for directory in (common.RUNS, common.FIX_RUNS, common.FIX_AUDITS, diag.OUTPUT, prior.OUTPUT):
        candidates.update(directory.rglob("*"))
    files = {str(path.relative_to(ROOT)): common.sha256_file(path)
             for path in sorted(candidates)
             if path.is_file() and "__pycache__" not in path.parts}
    digest = audit.sha256(audit.json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"files_checked": len(files), "sha256": digest}


def preregister(panel, protected, prior_registration):
    current = audit.output_path("registration.json")
    receipt = audit.read_json(prior.OUTPUT / "panel.json")
    if current.exists():
        registration = audit.read_json(current)
        if (registration["panel"]["sha256"] != receipt["sha256"]
                or registration["protected_inputs"] != protected):
            raise ValueError("registered frozen inputs changed")
        return registration

    seconds = audit.benchmark_account(panel)
    workers = min(5, os.cpu_count() or 1) if seconds * 800 > 600 else 1
    registration = {
        **MARKERS, "registered_at_utc": prior.now(), "new_label_queries": 0,
        "stage_zero_sha256": prior.common.sha256_file(audit.output_path("reconcile.json")),
        "panel": {"path": str((prior.OUTPUT / "panel.parquet").relative_to(ROOT)),
                  "sha256": receipt["sha256"], "rows": receipt["actual_rows"],
                  "window": receipt["actual_date_range"], "label_coin_days": receipt["non_null_coin_days"]},
        "protected_inputs": protected,
        "previous_registration_sha256": prior.common.sha256_file(prior.OUTPUT / "registration.json"),
        "previous_calibration_sha256": prior.common.sha256_file(prior.OUTPUT / "calibration.json"),
        "rules": {key: {"input_available": True, "rule": text, "basis": source}
                  for key, (text, source) in RULES.items()},
        "frozen": {"signal_direction": -1, "smoothing": [20, 15], "record_hold": 3,
                   "window": receipt["actual_date_range"], "execution": receipt["profile"],
                   "support": "PIT 冻结四臂共同支持，每期限限成熟信号；每期实测 IC 排除缺失收益。",
                   "direction_note": "封存候选分数已应用 −1 方向，合成分数朝正预测方向走同一账户。"},
        "grid": {"horizons": prior.HORIZONS, "target_rhos": prior.TARGETS,
                 "base_runs_per_cell": BASE_RUNS, "required_accounts": 600,
                 "expanded_null_total_per_selected_h": NULL_RUNS, "expanded_h": ["argmin T", 3],
                 "rank_ic": "逐日截面 Spearman 的时间均值；组横轴为 20 个实现实测 IC 的算术均值。",
                 "group_inference": "先对齐同一 h、ρ 的 20 个逐日净收益并取均值，再运行同一四折区块自举。",
                 "minimum_lower_bound_bp_per_day": 2.0,
                 "fpr": "主口径比较四折下界 > +2；额外报告 >0 的旧装置口径。双侧等尾 Clopper–Pearson 90% 与 95%，以 95% 上界 ≤5% 为报告标准。",
                 "interval": "以相邻失败点及首过点括住门槛，不插值。网格无通过则右删失，首点通过则左删失。",
                 "candidate_ic": "逐期使用与合成实测 IC 同一成熟有限标签支持，附上旧版六期共同币日敏感性数值。"},
        "seeds": {"base": prior.SEED, "noise_rng_key": ["base", "target_rho_index", "run"],
                  "bootstrap": prior_registration["inference"]["seed"]},
        "noise_pairing": ("同一 (ρ, run) 的每个日期×币 ε 完全配对。以 h=3 的已知标签位统一"
                          "截面标准化，h=3 当日至多一个有限标签时改用当日冻结共同支持。"
                          "成熟的缺标签币日按旧规则给噪声分数，标签保持缺失。"),
        "inference": prior_registration["inference"],
        "independent_observations": "同时报告四折和全窗的 N/h 与正序列自相关有效样本数，估计不用于替换四折区间。",
        "budget": {"single_account_wall_seconds": seconds, "workers": workers,
                   "wall_seconds": BUDGET_SECONDS, "maximum_unique_accounts": 800,
                   "single_worker_estimate_seconds": seconds * 800,
                   "sequence": "先单账户计时；预登记；校验 h=3 的 100 个完整原账户；h 升序网格并复用校验账户；最后加密指定期限的 null。"},
    }
    audit.write_json("registration.json", registration, exclusive=True)
    print(f"Registered. Single-account wall time {seconds:.3f}s; workers={workers}.", flush=True)
    return registration


def run_horizon(pool, hold, deadline, *, is_null=False):
    jobs = ([(hold, 0., n) for n in range(BASE_RUNS, NULL_RUNS)] if is_null else
            [(hold, rho, n) for rho in prior.TARGETS for n in range(BASE_RUNS)])
    points = []
    for point in pool.map(audit._point, jobs, timeout=max(0, deadline - perf_counter())):
        points.append(point)
        if len(points) % 20 == 0:
            print(f"h={hold}, {'extra null' if is_null else 'grid'} {len(points)}/{len(jobs)}", flush=True)
    return points


def run():
    protected = protected_receipt()
    panel = audit.load_panel()
    reconciliation = audit.reconcile(panel)
    audit.write_json("reconcile.json", reconciliation)
    print("Stage 0 reconciled both net and rank IC.", flush=True)
    previous = audit.read_json(prior.OUTPUT / "registration.json")
    registration = preregister(panel, protected, previous)
    start = perf_counter()
    deadline = start + registration["budget"]["wall_seconds"]
    points, null_extra, groups, issues = [], [], {}, {}
    diagnostics = {"cutoff": audit.cutoff_checks(panel), "h3_regression": None}
    candidate = {h: record["rank_ic"] for h, record in audit.candidate_ic(panel).items()}
    calibration = {**MARKERS, "new_label_queries": 0, "points": points, "null_extra": null_extra,
                   "groups": groups, "diagnostics": diagnostics, "issues": issues,
                   "registration_sha256": prior.common.sha256_file(audit.output_path("registration.json"))}

    def checkpoint():
        calibration["elapsed_wall_seconds"] = perf_counter() - start
        calibration["completed_grid_accounts"] = len(points)
        audit.write_json("horizon_calibration.json", calibration)

    pool = audit.make_pool(panel, registration["budget"]["workers"], registration)
    try:
        h3 = run_horizon(pool, 3, deadline)
        diagnostics["h3_regression"] = audit.verify_h3(h3)
        print(f"Stage 1 h=3 regression: {diagnostics['h3_regression']}", flush=True)
        checkpoint()
        for h in prior.HORIZONS:
            rows = h3 if h == 3 else run_horizon(pool, h, deadline)
            points.extend(map(audit.public_point, rows))
            try:
                groups[h] = audit.summarize_groups(rows, registration)
            except ValueError as exc:
                issues[str(h)] = str(exc)
            checkpoint()

        thresholds = {h: audit.threshold(rows) for h, rows in groups.items()}
        decision = audit.interpret(thresholds, candidate)
        expanded = {3, decision["h_star"]} - {None}
        for h in sorted(expanded):
            if h in groups:
                null_extra.extend(map(audit.public_point, run_horizon(pool, h, deadline, is_null=True)))
                checkpoint()
    except TimeoutError:
        issues["budget"] = "登记预算耗尽；保留持有期升序完成的完整网格及加密批次。"
        pool.terminate_workers()
    except Exception as exc:
        issues["stop"] = str(exc)
        checkpoint()
        pool.terminate_workers()
        raise
    else:
        pool.shutdown()

    if protected_receipt() != protected:
        raise ValueError("protected inputs changed during the audit")
    diagnostics["protected_inputs_verified"] = protected
    checkpoint()
    from Reinforcement_Learning.horizon_audit_report import render

    render()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Render saved audit accounts without re-running them")
    args = parser.parse_args()
    if args.report_only:
        from Reinforcement_Learning.horizon_audit_report import render

        render()
    else:
        run()
