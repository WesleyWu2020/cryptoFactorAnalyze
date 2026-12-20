"""Inference-only audit of previously registered synthetic accounts."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

from . import eval_audit as prior
from . import horizon_audit as original
from .dfq_v6_diagnose import Resampling
from .dfq_v6 import inference

OUTPUT = original.OUTPUT.parent / "dfq_v6_threshold_fix_2026-12-11"
ARTIFACTS = {"registration.json", "diagnosis.json", "block_sensitivity.json",
             "threshold_single.json", "withdrawal.json", "certifiability.json", "AUDIT.md"}
MARKERS = {"synthetic": True, "candidate": False, "new_label_queries": 0}


def load(path):
    return json.loads(path.read_text())


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"


def output_path(name):
    if (name not in ARTIFACTS or OUTPUT.resolve() != OUTPUT or (OUTPUT / name).is_symlink()
            or OUTPUT.parent.name != "audits" or OUTPUT.name != "dfq_v6_threshold_fix_2026-12-11"
            or "runs" in OUTPUT.parts):
        raise ValueError("write outside the threshold audit is prohibited")
    return OUTPUT / name


def write(name, data):
    original._reject_verdict_fields(data)
    output_path(name).write_text(encode(data), encoding="utf-8")


def load_sealed_panel(directory=None):
    directory = Path(directory) if directory is not None else prior.OUTPUT
    if prior.common.sha256_file(directory / "panel.parquet") != load(directory / "panel.json")["sha256"]:
        raise ValueError("sealed panel SHA-256 mismatch")
    return prior.load_panel()


def spec():
    return load(original.OUTPUT / "registration.json")


def fold_support(frame, block):
    segments = spec()["inference"]["segments"]
    days = [int(frame.loc[start:end].notna().all(axis=1).sum()) for start, end in segments]
    return {"block_days": block, "fold_days": days, "fold_blocks": [n // block for n in days],
            "fold_identifiable": [n / block >= 6 for n in days]}


def _plan(frame, block):
    registration = spec()
    registration["inference"]["block_days"] = block
    return Resampling(frame, registration)


def bootstrap(frame, *, hold, block):
    if block < hold:
        raise ValueError("operational inference requires b >= h")
    support = fold_support(frame, block)
    if not all(support["fold_identifiable"]):
        return {**support, "status": "not identifiable", "ci90": None, "bootstrap_se": None}
    in_fold = pd.concat([frame.loc[start:end] for start, end in spec()["inference"]["segments"]])
    return {**support, **_plan(in_fold, block).summary(in_fold.iloc[:, 0]), "status": "identifiable"}


def exact(k, n):
    return [float(beta.ppf(.05, k, n - k + 1)) if k else 0.,
            float(beta.ppf(.95, k + 1, n - k)) if k < n else 1.]


def single_threshold(groups):
    groups = sorted(groups, key=lambda row: row["achieved_ic"])
    rates = [row["passes"] / row["n"] for row in groups]
    first = next((i for i, p in enumerate(rates) if p >= .80), None)
    low = groups[first - 1] if first else (groups[-1] if first is None else None)
    high = groups[first] if first is not None else None
    def endpoint(row):
        return {"achieved_ic": row["achieved_ic"], "p": row["passes"] / row["n"],
                "ci90_binomial": exact(row["passes"], row["n"])} if row is not None else None
    return {"status": "right_censored" if high is None else ("bracketed" if low else "left_censored"),
            "bracket": [low["achieved_ic"] if low else None, high["achieved_ic"] if high else None],
            "endpoints": [endpoint(low), endpoint(high)],
            "nonmonotone": any(a > b for a, b in zip(rates, rates[1:])),
            "later_recrossing": first is not None and any(p < .80 for p in rates[first + 1:])}


_PANEL = None


def _initialize(panel):
    global _PANEL
    # The frame passed to workers carries only previously archived synthetic inputs.
    _PANEL = panel


def _replay(task):
    h, rho, run = task
    p = _PANEL
    _, scores, _ = original._account_inputs(p, h, rho, run)
    account = original.run_account(scores, p.opens, p.events, p.quality, p.profile, h)
    if account["status"] != "complete":
        raise ValueError(f"synthetic account incomplete: {task}")
    scenario = account["scenarios"]["all_costs"]
    orders = scenario["orders"]
    fills = pd.DatetimeIndex(orders.loc[orders.status.eq("filled") & orders.reason.isna(), "date"].unique())
    usable = pd.DatetimeIndex(account["diagnostics"]["usable_execution_dates"])
    executed = fills.intersection(usable)
    segments = spec()["inference"]["segments"]
    counts = [int(((executed >= start) & (executed <= end)).sum()) for start, end in segments]
    return scenario["ledger"]["return"] * inference.BP, counts


def old_saved():
    return (load(original.OUTPUT / "horizon_calibration.json"),
            load(original.OUTPUT / "threshold_curve.json"))


def describe(x):
    return {"median": float(np.median(x)), "sd": float(np.std(x, ddof=1)),
            "min": float(min(x)), "max": float(max(x))}


def summarize_diagnosis(h, frame, counts, points, old_groups):
    block_lengths = sorted({5, h, 2 * h})
    plans = {b: _plan(frame, b) for b in block_lengths}
    paths = {b: [p.summary(frame[col]) for col in frame] for b, p in plans.items()}
    groups = []
    diffs = []
    for rho in prior.TARGETS:
        idx = [i for i, p in enumerate(points) if p["target_rho"] == rho]
        archived = next(g for g in old_groups if g["target_rho"] == rho)
        avg = frame.iloc[:, idx].mean(axis=1)
        ens = {str(b): plans[b].summary(avg) for b in block_lengths}
        diffs.extend(abs(a - b) for a, b in zip(ens["5"]["ci90"], archived["ci90"], strict=True))
        widths = [(paths[5][i]["ci90"][1] - paths[5][i]["ci90"][0]) / (2 * 1.6448536269514722) for i in idx]
        groups.append({"target_rho": rho, "achieved_ic": archived["achieved_ic"],
                       "mean_net_bp_per_day": float(avg.mean()),
                       "ensemble": ens, "single_halfwidth_implied_se_b5": widths,
                       "single_halfwidth_implied_se_b5_summary": describe(widths),
                       "single_bootstrap_se_by_block": {
                           str(b): describe([paths[b][i]["bootstrap_se"] for i in idx]) for b in block_lengths}})
    np.testing.assert_allclose([frame[col].mean() for col in frame],
                               [p["net_bp_per_day"] for p in points], rtol=0., atol=1e-10)
    np.testing.assert_allclose([paths[5][i]["ci90"] for i in range(len(points))],
                               [p["ci90"] for p in points], rtol=0., atol=1e-10)
    t = min(g["achieved_ic"] for g in groups if g["ensemble"]["5"]["ci90"][0] > 2.)
    delta = np.array([b["bootstrap_se"] - a["bootstrap_se"]
                      for a, b in zip(paths[5], paths[h], strict=True)])
    positive, negative = int((delta > 1e-10).sum()), int((delta < -1e-10).sum())
    sig = float(binomtest(positive, positive + negative).pvalue) if positive + negative else 1.
    return {"groups": groups, "replayed_legacy_T": t, "max_abs_legacy_ci90_diff": max(diffs),
            "fold_execution_counts": [
                {"min": int(min(col)), "max": int(max(col)), "median": float(np.median(col))}
                for col in zip(*counts, strict=True)],
            "fold_blocks": {str(b): fold_support(frame, b) for b in block_lengths},
            "single_bootstrap_se_by_block": {str(b): describe([p["bootstrap_se"] for p in ps])
                                             for b, ps in paths.items()},
            "b_h_minus_b_5": {"median_bp_per_day": float(np.median(delta)), "positive": positive,
                              "negative": negative, "paired_sign_p_two_sided": sig,
                              "bonferroni_p_for_two_long_horizons": min(1., 2 * sig)}}


def replay_all(panel):
    archived, curve = old_saved()
    paths, summaries = {}, {}
    synthetic_panel = replace(panel, scores={})
    del panel
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn"),
                             initializer=_initialize, initargs=(synthetic_panel,)) as pool:
        for h in (20, 10, 1, 2, 3, 5):
            points = [p for p in archived["points"] if p["h"] == h]
            jobs = [(h, p["target_rho"], p["run"]) for p in points]
            replay = []
            for item in pool.map(_replay, jobs):
                replay.append(item)
                if len(replay) % 25 == 0:
                    print(f"Synthetic replay h={h}: {len(replay)}/100", flush=True)
            frame = pd.concat([r[0] for r in replay], axis=1, join="inner", ignore_index=True)
            result = summarize_diagnosis(h, frame, [r[1] for r in replay], points,
                                         curve["holds"][str(h)]["grid"])
            paths[h] = frame
            summaries[str(h)] = result
            print(f"h={h} block diagnostic: {result['b_h_minus_b_5']}", flush=True)
    return paths, summaries


def registration():
    return {**MARKERS, "seeds": {"bootstrap": spec()["inference"]["seed"], "accounts": prior.SEED},
            "inference": spec()["inference"], "operating_block": "max(5,h)", "sensitivity_block": "2h",
            "minimum_days_over_block_per_fold": 6, "single_pass_fraction": .80,
            "single_pass_lower_bound_bp_per_day": 2., "binomial_ci": "two-sided exact 90%",
            "panel_sha256": load(prior.OUTPUT / "panel.json")["sha256"],
            "diagnostic_gate": {"criterion": "在 h=20 复核 5 日块截断是否显著降低单实现 SE，要求差值中位数为正且配对符号检验校正 p<0.05。",
                                "sign_test": "h=10/20 为预先指定的两项长持有期比较，双侧配对符号检验，Bonferroni ×2。块长敏感性为探索性，即便不满足 6 块仍可用于诊断。",
                                "aggregation_check": "只引用存档候选 IC，检查 IC/√h 最大相对偏离是否 ≤5%。该量只检查尺度相容性。",
                                "ensemble_check": "h=3 rho=.05 单实现 SE 中位数大于集成 SE。"},
            "rules": {
                "H1'": {"input_available": True, "basis": "合成网格", "rule": "按最小首过实测 IC 取 h*，相等取较短 h。"},
                "H2'": {"input_available": True, "basis": "已存档匹配支持候选 IC", "rule": "h* 门槛上端严格低于存档候选 IC。"},
                "H3'": {"input_available": True, "basis": "仅在诊断闸门通过后使用可识别网格与存档 IC", "rule": "若所有可识别期限均未满足交点，按登记的当前广度、成本与样本量口径处理。右删失且候选超出网格的情形记作未确定。"},
                "H4'": {"input_available": True, "basis": "交易日、块长与成交日", "rule": "排除低于每折六块的期限，不用较短块替补。"},
                "H5'": {"input_available": True, "basis": "上一轮集成口径及可识别性核对", "rule": "诊断闸门通过后撤回上一轮 H2，旧产物保留。"},
                "H6'": {"input_available": True, "basis": "原推进门槛与历史账本摘要", "rule": "只量化条件，不修改推进条件。"},
            }}
