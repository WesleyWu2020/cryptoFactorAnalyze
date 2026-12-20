"""Synthetic horizon audit of the sealed DFQ v6 evaluation apparatus."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from multiprocessing import get_context
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from factor_common.backtest import run_backtest

from . import dfq_v6_diagnose as diag
from . import eval_audit as prior
from .eval_audit_mapping import _coverage, _paired

OUTPUT = prior.OUTPUT.parent / "dfq_v6_horizon_audit_2026-12-10"
ARTIFACTS = {
    "registration.json", "reconcile.json", "horizon_calibration.json",
    "threshold_curve.json", "decision.json", "AUDIT.md",
}
MARKERS = {"synthetic": True, "candidate": False}
TOL = 1e-10


def read_json(path):
    return json.loads(path.read_text())


def output_path(name):
    path = OUTPUT / name
    if (name not in ARTIFACTS or OUTPUT.resolve() != OUTPUT or path.is_symlink()
            or "runs" in OUTPUT.parts):
        raise ValueError(f"outside the writable audit artifacts: {name}")
    return path


def _reject_verdict_fields(data):
    if isinstance(data, dict):
        if {"advanced", "verdict_kind"} & data.keys():
            raise ValueError("candidate verdicts are outside the audit")
        for child in data.values():
            _reject_verdict_fields(child)
    elif isinstance(data, (list, tuple)):
        for child in data:
            _reject_verdict_fields(child)


def write_json(name, data, *, exclusive=False):
    _reject_verdict_fields(data)
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path = output_path(name)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def load_panel(directory=None):
    directory = Path(directory) if directory is not None else prior.OUTPUT
    file = directory / "panel.parquet"
    receipt = read_json(directory / "panel.json")
    if receipt["state"] != "complete" or sha256(file.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("sealed panel SHA-256 does not match panel.json")
    if directory != prior.OUTPUT:
        raise ValueError("only the registered sealed panel is accepted")
    return prior.load_panel()


def candidate_name():
    return diag.ARMS[0]


def _account_ledger(panel, hold):
    rebuilt = prior.account(panel, panel.scores[candidate_name()], hold=hold)
    if rebuilt["status"] != "complete":
        raise ValueError(f"archived candidate account failed to reconcile at h={hold}")
    return rebuilt["scenarios"]["all_costs"]["ledger"]


def _net_reconciliation(panel):
    name = candidate_name()
    archived = pd.read_csv(
        diag.LEDGER / f"{prior.common.STAGE}_{name}_long_short_all_costs.csv",
        parse_dates=["date"], index_col="date",
    )
    aggregate = pd.read_csv(
        diag.LEDGER / "daily_all_costs.csv", parse_dates=["date"], index_col="date",
    )[name]
    historical = read_json(diag.LEDGER / "ledger.json")["means_bp"][name]
    horizon = read_json(prior.OUTPUT / "horizon.json")
    old_h3 = horizon["candidate_curve"]["3"]
    mapping = read_json(prior.OUTPUT / "mapping.json")
    old_mapping = next(row for row in mapping["real_points"] if row["arm"] == name)

    daily = {h: _account_ledger(panel, h) for h in prior.HORIZONS}
    values = _paired(pd.DataFrame({h: frame["return"] for h, frame in daily.items()}))
    short = values.index.tz_localize(None)
    if _coverage(values) != horizon["valuation_date_support"]:
        raise ValueError("reconstructed valuation support differs from the prior horizon table")
    rb = daily[3]
    if not (rb.index.equals(archived.index) and archived.index.equals(aggregate.index)):
        raise ValueError("archived h=3 account axes differ")
    archive_components = diag.account_components(archived)
    rebuilt_components = diag.account_components(rb)
    diff = (aggregate - rebuilt_components.net).abs()
    first = diff[diff > TOL].first_valid_index()
    first_unpaired = aggregate.index.difference(short)[0]
    components = {
        "price_pnl": (archive_components.gross, rebuilt_components.gross),
        "fee": (-archive_components.fee, -rebuilt_components.fee),
        "slippage": (-archive_components.slippage, -rebuilt_components.slippage),
        "funding": (archive_components.funding, rebuilt_components.funding),
    }
    denominator = archived.equity.shift(1, fill_value=1.)
    rebuilt_denominator = rb.equity.shift(1, fill_value=1.)
    max_comp = {key: float((actual - expected).abs().max())
                for key, (expected, actual) in components.items()}
    max_comp["compounding_denominator"] = float((rebuilt_denominator - denominator).abs().max())
    avg_contrib = {key: float((actual.reindex(short).mean() - expected.mean()) * diag.BP)
                   for key, (expected, actual) in components.items()}
    account_mean = float(aggregate.mean() * diag.BP)
    horizon_mean = float(rebuilt_components.net.reindex(short).mean() * diag.BP)
    bridge_residual = horizon_mean - account_mean - sum(avg_contrib.values())
    plan = diag.Resampling(values, read_json(prior.OUTPUT / "registration.json"))
    short_net = rebuilt_components.net.reindex(short) * diag.BP
    full_net = rebuilt_components.net * diag.BP
    intervals = [plan.summary(series)["ci90"] for series in (short_net, full_net)]
    np.testing.assert_allclose(intervals, [old_h3["net_bp_per_day"]["ci90"], old_mapping["net"]["ci90"]],
                               rtol=0., atol=TOL)
    np.testing.assert_allclose([account_mean, horizon_mean, bridge_residual],
                               [historical, old_h3["mean_net_bp_per_day"], 0.], atol=TOL, rtol=0.)
    if first is not None or max(max_comp.values()) > TOL:
        raise ValueError("unexplained h=3 daily return or component drift")
    return {
        "archived_bp_per_day": account_mean, "horizon_table_bp_per_day": horizon_mean,
        "delta_bp_per_day": horizon_mean - account_mean,
        "full_window": _coverage(archived), "six_horizon_intersection": _coverage(values),
        "excluded_dates": aggregate.index.difference(short).strftime("%Y-%m-%d").tolist(),
        "aligned_max_abs_net_diff": float(diff.reindex(short).max()),
        "replayed_full_max_abs_net_diff": float(diff.max()),
        "first_value_difference_date": None, "first_excluded_date": first_unpaired.date().isoformat(),
        "aligned_max_abs_component_diff": max_comp,
        "signed_mean_bridge_bp_per_day": avg_contrib,
        "bridge_residual_bp_per_day": bridge_residual,
        "ci90_archive_support": intervals[1], "ci90_horizon_support": intervals[0],
        "confidence_interval_scope": "相同四折的逐日覆盖完全相同，均值的窗口范围不同。",
        "explanation": "候选路径净均值用 706 个原记账日。期限表取六期共同的 681 日；同日净值与具名分量一致，均值差由被排除日期的价差损益和成本贡献解释。",
    }


def _ic_reconciliation(panel):
    name = candidate_name()
    scores = {key: panel.scores[key].where(panel.support)
              for key in (*diag.ARMS, "day_only", "intraday_residual")}
    label = panel.labels[3].where(panel.support)
    residual_names = (name, "day_only", "intraday_residual")
    residual_label = label.where(np.logical_and.reduce([scores[k].notna() for k in residual_names]))
    mapping = _paired(pd.DataFrame({key: diag.rank_ic(scores[key], label) for key in diag.ARMS}))
    residual = _paired(pd.DataFrame({key: diag.rank_ic(scores[key], residual_label) for key in residual_names}))
    restricted = diag.rank_ic(scores[name], residual_label)
    common_days = mapping.index.intersection(residual.index)
    matched = restricted.reindex(common_days)
    np.testing.assert_allclose(matched, residual[name].reindex(common_days), atol=TOL, rtol=0.)

    previous_mapping = read_json(prior.OUTPUT / "mapping.json")["real_points"]
    previous_ic = next(row["achieved_ic"] for row in previous_mapping if row["arm"] == name)
    previous_residual = read_json(prior.OUTPUT / "residual.json")["rank_ic_h3"][name]["mean"]
    np.testing.assert_allclose([mapping[name].mean(), residual[name].mean()],
                               [previous_ic, previous_residual], atol=TOL, rtol=0.)

    def scope(frame, target, with_day_only, description):
        eligible = target.reindex(frame.index.tz_localize(None)).notna()
        return {**_coverage(frame), "valid_days": len(frame), "coin_days": int(eligible.to_numpy().sum()),
                "intersects_day_only": with_day_only, "support": description, "rank_ic": float(frame[name].mean())}

    return {
        "mapping": scope(mapping, label, False, "PIT 冻结四臂共同支持 ∩ 有限 h=3 标签，各臂共同有效日"),
        "residual": scope(residual, residual_label, True, "映射的逐币支持再交 day-only 与残差有限位，三臂共同有效日"),
        "same_support_rank_ic": float(matched.mean()),
        "same_support_valid_days": int(matched.count()),
        "full_support_h3_rank_ic": float(mapping[name].mean()),
    }


def reconcile(panel):
    return {**MARKERS, "new_label_queries": 0, "net_h3": _net_reconciliation(panel),
            "rank_ic_h3": _ic_reconciliation(panel), "stage_zero_passed": True}


def forward_returns(opens, signals, hold, *, maturity=prior.END):
    return prior.forward_returns(opens, signals, hold, maturity=maturity)


def raw_noise(grid, rho, run):
    rng = np.random.default_rng([prior.SEED, prior.TARGETS.index(rho), run])
    return rng.standard_normal(grid.shape)


def paired_epsilon(support, h3_labels, rho, run):
    """Freeze the h=3 normalizer once per cell, independently of the target horizon."""
    noise = pd.DataFrame(raw_noise(support, rho, run), index=support.index, columns=support.columns)
    reference = noise.where(support & h3_labels.notna())
    reference = reference.where(reference.count(axis=1).ge(2), noise.where(support), axis=0)
    scale = reference.std(axis=1, ddof=0).replace(0., np.nan)
    return noise.sub(reference.mean(axis=1), axis=0).div(scale, axis=0).where(support)


def implant(labels, eligible, epsilon, rho):
    """Evaluation-only future-outcome injection. Missing labels get noise on common support."""
    epsilon = epsilon.where(eligible)
    if rho == 0:
        return epsilon
    masked = labels.where(eligible)
    z = prior.standardize(masked.rank(axis=1))
    return (rho * z + np.sqrt(1 - rho * rho) * epsilon).where(masked.notna(), epsilon)


def run_account(scores, opens, events, quality, profile, hold, *, start=prior.START, end=prior.END):
    profile = replace(profile, rebalance_days=hold)
    mature_end = end - pd.Timedelta(days=profile.signal_delay_days + hold)
    return run_backtest(scores.reindex_like(opens), opens, events, quality, profile,
                        signal_start=start, signal_end=mature_end, strict_execution_prices=False)


def eligible_at(panel, hold):
    return panel.support & np.asarray(
        panel.support.index <= prior.END - pd.Timedelta(days=panel.profile.signal_delay_days + hold)
    )[:, None]


def _account_inputs(panel, hold, rho, run):
    eligible = eligible_at(panel, hold)
    labels = panel.labels[hold]
    epsilon = paired_epsilon(panel.support, panel.labels[3], rho, run)
    scores = implant(labels, eligible, epsilon, rho)
    if not scores.notna().equals(eligible):
        raise ValueError(f"synthetic support changed at h={hold}, rho={rho}, implementation={run}")
    return labels, scores, eligible


def benchmark_account(panel):
    from time import perf_counter

    begin = perf_counter()
    _, scores, _ = _account_inputs(panel, 3, 0., 0)
    result = run_account(scores, panel.opens, panel.events, panel.quality, panel.profile, 3)
    if result["status"] != "complete":
        raise ValueError("the single-account timing did not complete")
    return perf_counter() - begin


_WORKER = None


def _init_worker(panel, registration):
    archive = pd.read_csv(diag.LEDGER / "daily_all_costs.csv", index_col="date", parse_dates=["date"])
    anchor = archive[[candidate_name()]].dropna()
    global _WORKER
    _WORKER = panel, diag.Resampling(anchor, registration)


def _point(task):
    hold, rho, run = task
    panel, plan = _WORKER
    labels, scores, eligible = _account_inputs(panel, hold, rho, run)
    ic = diag.rank_ic(scores, labels)
    account = run_account(scores, panel.opens, panel.events, panel.quality, panel.profile, hold)
    scenario = account["scenarios"]["all_costs"]
    ledger = scenario["ledger"]
    returns = ledger["return"] * diag.BP
    stats = plan.summary(returns)
    components = diag.account_components(ledger) if len(ledger) else None
    return {
        **MARKERS, "h": hold, "target_rho": rho, "run": run,
        "achieved_ic": diag.number(ic.mean()), "rank_ic_days": int(ic.count()),
        "rank_ic_coin_days": int((eligible & labels.notna()).to_numpy().sum()),
        "missing_label_coin_days": int((eligible & labels.isna()).to_numpy().sum()),
        "net_bp_per_day": stats["mean"], "net_stats": stats, "ci90": stats["ci90"],
        "account_status": account["status"], "halt_reason": scenario["diagnostics"].get("halt_reason"),
        "halt_date": scenario["diagnostics"].get("halt_date"),
        "average_components_bp_per_day": (
            {key: float(components[key].mean() * diag.BP)
             for key in ("gross", "fee", "slippage", "funding")} if components is not None else None
        ),
        "turnover_mean": float(components.turnover.mean()) if components is not None else None,
        "_daily_net": returns,
    }


def make_pool(panel, workers, registration):
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                               initializer=_init_worker, initargs=(panel, registration))


def parallel_points(panel, jobs, *, workers):
    registration = read_json(prior.OUTPUT / "registration.json")
    with make_pool(panel, workers, registration) as pool:
        return list(pool.map(_point, jobs))


def verify_h3(points):
    old = read_json(prior.OUTPUT / "calibration.json")["points"]
    historical = {(row["target_rho"], row["run"]): row for row in old}
    current = {(row["target_rho"], row["run"]): row for row in points}
    if (len(points) != 100 or current.keys() != historical.keys()
            or any(row["h"] != 3 or row["account_status"] != "complete" for row in points)):
        raise ValueError("h=3 regression needs all 100 complete accounts with original identifiers")
    check = [abs(row["net_bp_per_day"] - historical[key]["net_bp_per_day"]) for key, row in current.items()]
    if not np.isfinite(check).all() or max(check) > TOL:
        raise ValueError(f"h=3 account regression drifted: max difference {max(check)} bp/day")
    old_ics = [abs(row["achieved_ic"] - historical[key]["achieved_ic"]) for key, row in current.items()]
    return {"accounts": len(points), "max_abs_net_bp_per_day_diff": max(check),
            "max_abs_achieved_ic_diff": max(old_ics), "net_bp_per_day_tolerance": TOL}


def public_point(point):
    return {key: value for key, value in point.items() if key != "_daily_net"}


def summarize_groups(points, registration):
    anchor = pd.read_csv(diag.LEDGER / "daily_all_costs.csv", index_col="date", parse_dates=["date"])
    plan = diag.Resampling(anchor[[candidate_name()]].dropna(), registration)
    groups = []
    hold = points[0]["h"]
    for rho in prior.TARGETS:
        rows = [point for point in points if point["target_rho"] == rho]
        if len(rows) != 20 or any(point["account_status"] != "complete" for point in rows):
            raise ValueError(f"h={hold}, rho={rho} needs 20 complete all-cost accounts")
        net = pd.concat([row["_daily_net"] for row in rows], axis=1, join="inner")
        if not len(net) or net.isna().any().any():
            raise ValueError("same-horizon account aggregation requires common daily booking support")
        average = net.mean(axis=1)
        stats = plan.summary(average)
        if stats["ci90"][0] is None:
            raise ValueError(f"h={hold}, rho={rho} lacks four-fold coverage")
        fold_days = [int(average.loc[start:end].count()) for start, end in plan.segments]
        fold_net = pd.concat([average.loc[start:end] for start, end in plan.segments])
        groups.append({
            **MARKERS, "h": hold, "target_rho": rho, "realizations": len(rows),
            "achieved_ic": float(np.mean([row["achieved_ic"] for row in rows])),
            "net_bp_per_day": stats["mean"], "net_stats": stats, "ci90": stats["ci90"],
            "fold_days": fold_days, "fold_blocks": [n // plan.block for n in fold_days],
            "fold_effective_n": diag.dependence(fold_net, hold),
            "full_window_effective_n": diag.dependence(average, hold),
            "mean_components_bp_per_day": {
                key: float(np.mean([row["average_components_bp_per_day"][key] for row in rows]))
                for key in ("gross", "fee", "slippage", "funding")
            },
        })
    return sorted(groups, key=lambda row: row["achieved_ic"])


def threshold(groups):
    rows = sorted(groups, key=lambda row: row["achieved_ic"])
    for index, row in enumerate(rows):
        if row["ci90"][0] > 2.0:
            high = row["achieved_ic"]
            low = rows[index - 1]["achieved_ic"] if index else None
            return {"T": high, "T_low": low, "T_high": high,
                    "status": "bracketed" if index else "left_censored"}
    return {"T": None, "T_low": rows[-1]["achieved_ic"], "T_high": None, "status": "right_censored"}


def interpret(curve, candidate):
    finite = [(row["T"], h) for h, row in curve.items() if row["T"] is not None]
    h_star = min(finite)[1] if finite else None
    complete = set(curve) == set(candidate)
    comparison = {}
    for h, row in curve.items():
        bound = row["T"] if row["T"] is not None else row["T_low"]
        comparison[h] = {
            "candidate_ic": candidate[h], "finite_grid_threshold": row["T"],
            "candidate_exceeds_grid_pass": row["T"] is not None and candidate[h] > bound,
            "candidate_strictly_above_tested_grid": row["T"] is None and candidate[h] > bound,
            "candidate_below_or_equal_to_bracket_lower": (
                candidate[h] <= row["T_low"] if row["T_low"] is not None else None
            ),
        }
    h2 = complete and h_star is not None and comparison[h_star]["candidate_exceeds_grid_pass"]
    h3 = complete and all(
        not row["candidate_exceeds_grid_pass"] and not row["candidate_strictly_above_tested_grid"]
        for row in comparison.values()
    )
    descending = (
        complete and len(finite) == len(curve) and 20 in curve and h_star == 20
        and all(curve[a]["T"] >= curve[b]["T"] for a, b in zip(sorted(curve), sorted(curve)[1:]))
    )
    return {
        "h_star": h_star if complete else None, "H2": h2, "H3": h3, "H4": descending,
        "all_horizons_available": complete, "comparisons": comparison,
    }


def fpr(lowers, *, cutoff=2.0):
    if not len(lowers) or not np.isfinite(lowers).all():
        raise ValueError("false-positive rate requires finite lower bounds")
    n = len(lowers)
    k = int(np.count_nonzero(np.asarray(lowers) > cutoff))

    def interval(tail):
        return [float(beta.ppf(tail, k, n - k + 1)) if k else 0.,
                float(beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.]

    ci90, ci95 = interval(.05), interval(.025)
    return {"positives": k, "n": n, "rate": k / n, "ci90": ci90, "ci95": ci95,
            "positive_if_lower_gt_bp_per_day": cutoff,
            "can_claim_at_most_5pct": ci95[1] <= .05,
            "evidence": "expanded" if n >= 100 else "weak"}


def candidate_ic(panel):
    old = read_json(prior.OUTPUT / "horizon.json")["candidate_curve"]
    scores = panel.scores[candidate_name()]
    rows = {}
    for hold in prior.HORIZONS:
        support = eligible_at(panel, hold)
        labels = panel.labels[hold].where(support)
        series = diag.rank_ic(scores.where(support), labels).dropna()
        rows[hold] = {
            "rank_ic": float(series.mean()), "valid_days": len(series),
            "coin_days": int(labels.notna().to_numpy().sum()),
            "previous_six_horizon_common_coin_day_rank_ic": old[str(hold)]["rank_ic"]["mean"],
        }
    return rows


def cutoff_checks(panel):
    checks = {}
    for cutoff in map(pd.Timestamp, ["2024-06-15", "2025-06-30"]):
        by_hold = {}
        for hold in prior.HORIZONS:
            days = panel.opens.index[panel.opens.index <= cutoff - pd.Timedelta(days=hold + 1)]
            short = forward_returns(panel.opens.loc[:cutoff], days, hold, maturity=cutoff)
            full = forward_returns(panel.opens, days, hold).where(panel.support.loc[days])
            sealed = panel.labels[hold].loc[days].rename_axis(index=full.index.name)
            pd.testing.assert_frame_equal(short.where(panel.support.loc[days]), full, check_exact=True)
            pd.testing.assert_frame_equal(full, sealed, check_exact=True)
            by_hold[str(hold)] = {"mature_dates": len(days), "max_abs_diff": 0., "missing_mask_diff": 0}
        checks[cutoff.date().isoformat()] = by_hold
    return checks
