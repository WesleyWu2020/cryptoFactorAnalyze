"""Measure matched support for sell-pressure timing without return labels."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from audit_ga_multiday_pressure import CUTOFF, FIELDS, pressure_scores
from audit_ga_pair_queue import (
    ROOT, _inventory, _manifest_payload, check_prefix, cost_profile, digest,
    experiment_config, load_stage, read_verified_manifest, scheduled_signals,
    target_weights, verify_inputs, verify_runtime_snapshot, write_artifact,
)

CONTROLS = ("cumulative_sell", "balance", "past_return", "last_sell")
CALIPER = .25
MIN_PAIRS = 5
MIN_DAYS = 60
MIN_QUARTER_DAYS = 10


def load_measures(h5, stage):
    data = load_stage(h5, stage, 0, (*FIELDS, "close"))
    quote, buy = (data.features[field] for field in FIELDS)
    pressure = pressure_scores(quote, buy, data.quality_eligible)
    sell = quote - 2 * buy
    total_quote = quote.rolling(3).sum()
    close = data.features["close"]
    close = close.where(data.quality_eligible & np.isfinite(close) & close.gt(0))
    mask = pressure["control"].lt(0) & pressure["balance"].gt(0)
    mask &= close.rolling(4).count().eq(4)
    measures = {
        "path": (sell.shift(2) - sell) / total_quote,
        "cumulative_sell": -pressure["control"],
        "balance": pressure["balance"],
        "past_return": close / close.shift(3) - 1,
        "last_sell": sell / total_quote,
    }
    return data, {key: value.where(mask) for key, value in measures.items()}


def assign(front, back):
    if front.empty or back.empty:
        return []
    distances = np.abs(front.to_numpy()[:, None, :] - back.to_numpy()[None, :, :]).max(axis=2)
    valid = distances <= CALIPER
    # An infeasible edge costs more than all feasible edges combined.
    penalty = min(len(front), len(back)) + 1
    rows, columns = linear_sum_assignment(np.where(valid, distances, penalty))
    return [(front.index[i], back.index[j], float(distances[i, j]))
            for i, j in zip(rows, columns, strict=True) if valid[i, j]]


def match_day(measures, date):
    rows = pd.DataFrame({name: matrix.loc[date] for name, matrix in measures.items()})
    rows = rows.dropna().sort_index()
    ranks = rows[list(CONTROLS)].rank(pct=True)
    return assign(ranks.loc[rows["path"].gt(0)], ranks.loc[rows["path"].lt(0)])


def target_difference(measures, profile, signals):
    targets = {name: target_weights(measures[name], profile)["long_short"]
               for name in ("path", "cumulative_sell", "last_sell")}
    diagnostics = {}
    path = targets["path"].loc[signals]
    for name in ("cumulative_sell", "last_sell"):
        baseline = targets[name].loc[signals]
        valid = path.notna().all(axis=1) & baseline.notna().all(axis=1)
        valid &= path.abs().sum(axis=1).gt(0) & baseline.abs().sum(axis=1).gt(0)
        difference = (path.loc[valid] - baseline.loc[valid]).abs()
        rank_corr = measures["path"].loc[signals].rank(axis=1).corrwith(
            measures[name].loc[signals].rank(axis=1), axis=1).dropna()
        diagnostics[name] = {
            "common_target_days": int(valid.sum()),
            "changed_target_days": int(difference.gt(1e-12).any(axis=1).sum()),
            "mean_half_l1_distance": float(difference.sum(axis=1).mean() / 2) if valid.any() else None,
            "mean_daily_rank_correlation": float(rank_corr.mean()) if not rank_corr.empty else None,
        }
    return targets, diagnostics


def audit(output, preflight_path, aggregation_path):
    preflight = read_verified_manifest(preflight_path)
    aggregation = read_verified_manifest(aggregation_path)
    aggregation_design = read_verified_manifest(aggregation_path.with_name("design.json"))
    runtime = verify_runtime_snapshot(preflight["runtime"])
    config = experiment_config(ROOT)
    if (not preflight["training_only"] or aggregation["status"] != "completed_data_audit"
            or aggregation["design_sha256"] != aggregation_design["sha256"]
            or aggregation_design["source_snapshot_sha256"] != preflight["snapshot_sha256"]
            or runtime["sha256"] != preflight["runtime_sha256"] or _inventory(ROOT) != runtime["files"]
            or _manifest_payload(asdict(config)) != read_verified_manifest(Path(preflight["runtime"]) / "launch_config.json")):
        raise ValueError("preflight or frozen identity mismatch")
    stage = config.research_stage_plan.training_stage
    scripts = {name: digest(Path(__file__).with_name(name)) for name in (
        Path(__file__).name, "audit_ga_multiday_pressure.py", "audit_ga_pair_queue.py")}
    design = write_artifact(output / "design.json", {
        "hypothesis": "front-heavy net sell has higher next-open three-day return than back-heavy net sell at comparable controls",
        "scope": "feature-only preflight, use previous training snapshot; no labels or accounts",
        "path": "(sell[t-2]-sell[t])/sum(quote[t-2:t]); require three strict net-sell days and four valid closes",
        "matching": "same date, disjoint, maximize cardinality then minimize total max control rank distance; symbols sorted",
        "controls": CONTROLS,
        "control_scale": "average percentile rank within all eligible strict three-day net sellers on same signal date",
        "per_control_caliper": CALIPER,
        "min_pairs": MIN_PAIRS, "min_days": MIN_DAYS, "min_quarter_days": MIN_QUARTER_DAYS,
        "portfolio_proxy": "five-group signed targets at fixed +1 direction, separately for path and controls on same mask",
        "cutoff": CUTOFF.date().isoformat(), "stage": asdict(stage),
        "snapshot_sha256": preflight["snapshot_sha256"], "runtime_sha256": runtime["sha256"],
        "aggregation_sha256": aggregation["sha256"], "script_sha256s": scripts,
        "market_label_query_cap": 0, "physical_backtest_cap": 0,
    }, immutable=True)
    inputs = Path(preflight["inputs"])
    verify_inputs(inputs, preflight["snapshot_sha256"])
    h5 = inputs / "crypto_quant.h5"
    full, measures = load_measures(h5, stage)
    short, prefix_measures = load_measures(h5, replace(stage, end=CUTOFF))
    extra = full.eligible.columns.difference(short.eligible.columns)
    if full.eligible.loc[:CUTOFF, extra].to_numpy().any():
        raise ValueError("cutoff omitted a historical PIT member")
    pd.testing.assert_frame_equal(full.quality_eligible.loc[:CUTOFF, short.eligible.columns], short.quality_eligible)
    diffs = {name: check_prefix(value, prefix_measures[name]) for name, value in measures.items()}
    profile = cost_profile(config, 1)
    signals = scheduled_signals(full, config, profile)
    prefix_dates = signals[signals <= CUTOFF]
    matches = {date: match_day(measures, date) for date in signals}
    if any(matches[date] != match_day(prefix_measures, date) for date in prefix_dates):
        raise ValueError("matching changed after independent cutoff")
    targets, diagnostic = target_difference(measures, profile, signals)
    prefix_targets, _ = target_difference(prefix_measures, profile, prefix_dates)
    for name, weight in targets.items():
        diffs[f"{name}_target"] = check_prefix(weight, prefix_targets[name], zero_for_inactive=True)
    counts = pd.Series({day: len(pairs) for day, pairs in matches.items()})
    supported = counts.ge(MIN_PAIRS)
    path = measures["path"].loc[signals]
    raw_support = path.gt(0).sum(axis=1).ge(MIN_PAIRS) & path.lt(0).sum(axis=1).ge(MIN_PAIRS)
    quarters = {str(q): int(n) for q, n in supported.groupby(signals.to_period("Q")).sum().items()}
    assets = Counter(symbol for day, pairs in matches.items() if supported[day]
                     for front, back, _ in pairs for symbol in (front, back))
    gates = {
        "matching_support": int(supported.sum()) >= MIN_DAYS and min(quarters.values()) >= MIN_QUARTER_DAYS,
        "targets_distinct": all(row["changed_target_days"] > 0 for row in diagnostic.values()),
    }
    verify_inputs(inputs, preflight["snapshot_sha256"])
    if (_inventory(ROOT) != runtime["files"] or verify_runtime_snapshot(preflight["runtime"]) != runtime
            or any(digest(Path(__file__).with_name(name)) != value for name, value in scripts.items())):
        raise ValueError("source changed during preflight")
    write_artifact(output / "summary.json", {
        "status": "passed_feature_preflight" if all(gates.values()) else "failed_feature_preflight",
        "design_sha256": read_verified_manifest(design)["sha256"], "gates": gates,
        "scheduled_days": len(signals), "prefix_matching_days": len(prefix_dates),
        "unmatched_support_days": int(raw_support.sum()), "matched_support_days": int(supported.sum()),
        "matched_support_by_quarter": quarters, "matched_pairs_on_supported_days": int(counts.loc[supported].sum()),
        "max_pairs_in_one_day": int(counts.max()), "matched_asset_participation": dict(assets.most_common()),
        "target_differences": diagnostic, "cutoff_max_abs_diff": diffs,
        "matched_pairs_by_date": {day.date().isoformat(): pairs for day, pairs in matches.items()},
        "market_label_queries": 0, "physical_backtests": 0,
    }, immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--aggregation", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        audit(args.output, args.preflight, args.aggregation)
    except Exception as error:
        write_artifact(args.output / "failure.json", {"error": str(error)}, immutable=True)
        raise


if __name__ == "__main__":
    main()
