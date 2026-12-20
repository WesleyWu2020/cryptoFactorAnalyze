"""Preflight a funding-persistence hypothesis using historical features only."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from audit_ga_multiday_pressure import CUTOFF
from audit_ga_pair_queue import (
    ROOT, _inventory, _manifest_payload, check_prefix, cost_profile, digest,
    experiment_config, load_stage, read_verified_manifest, scheduled_signals,
    target_weights, verify_inputs, verify_runtime_snapshot, write_artifact,
)
from audit_ga_sell_path import CALIPER, MIN_DAYS, MIN_PAIRS, MIN_QUARTER_DAYS, assign

CONTROLS = ("magnitude", "aligned_last", "price_move")
COMPARATORS = ("carry_level", "carry_last")
RANK_LIMIT = .85
MIN_CHANGED_SHARE = .25
MIN_QUARTER_COVERAGE = .60


def daily_funding(events, complete):
    event = events.copy()
    event["time"] = pd.to_datetime(event["funding_time"], utc=True).dt.tz_localize(None)
    event["date"] = event["time"].dt.normalize()
    rate = pd.to_numeric(event["funding_rate"], errors="coerce")
    event["valid"] = (np.isfinite(rate) & event["rate_type"].notna()
                      & ~event["rate_type"].eq("Interpolated")
                      & ~event.duplicated(["time", "instrument"], keep=False))
    event["rate"] = rate
    days = event.groupby(["date", "instrument"], sort=True)
    total = days["rate"].sum(min_count=1).where(days["valid"].all())
    return total.unstack("instrument").reindex_like(complete).where(complete)


def measure(daily, close, quality):
    funding = daily.where(quality & np.isfinite(daily))
    close = close.where(quality & np.isfinite(close) & close.gt(0))
    level = funding.rolling(3, min_periods=3).sum()
    direction = np.sign(level)
    agree = sum(funding.shift(lag).mul(direction).gt(0).astype(int) for lag in range(3))
    price_move = (close / close.shift(3) - 1).where(close.rolling(4).count().eq(4))
    mask = level.notna() & price_move.notna()
    return {key: value.where(mask) for key, value in {
        "candidate": -level * agree / 3,
        "carry_level": -level,
        "carry_last": -funding,
        "direction": direction,
        "agreement": agree,
        "magnitude": level.abs(),
        "aligned_last": funding * direction,
        "price_move": price_move,
    }.items()}


def load_measures(h5, stage):
    data = load_stage(h5, stage, 0, ("close",), include_accounting=True)
    complete = data.accounting_quality["funding_coverage_status"].eq("complete").unstack("instrument")
    complete = complete.reindex_like(data.quality_eligible).eq(True)
    funding = daily_funding(data.funding_events, complete)
    return data, measure(funding, data.features["close"], data.quality_eligible)


def match_day(measures, date):
    rows = pd.DataFrame({name: matrix.loc[date] for name, matrix in measures.items()}).dropna().sort_index()
    pairs = []
    for sign in (-1, 1):
        side = rows.loc[rows["direction"].eq(sign)]
        ranks = side[list(CONTROLS)].rank(pct=True)
        stable = side["agreement"].eq(3)
        pairs.extend((sign, left, right, distance)
                     for left, right, distance in assign(ranks.loc[stable], ranks.loc[~stable]))
    return pairs


def compare(measures, profile, signals):
    names = ("candidate", *COMPARATORS)
    targets = {name: target_weights(measures[name], profile)["long_short"] for name in names}
    candidate = targets["candidate"].loc[signals]
    diagnostics = {}
    for name in COMPARATORS:
        control = targets[name].loc[signals]
        valid = candidate.gt(0).any(axis=1) & candidate.lt(0).any(axis=1)
        valid &= control.gt(0).any(axis=1) & control.lt(0).any(axis=1)
        difference = (candidate.loc[valid] - control.loc[valid]).abs()
        correlations = measures["candidate"].loc[signals].rank(axis=1).corrwith(
            measures[name].loc[signals].rank(axis=1), axis=1).dropna()
        diagnostics[name] = {
            "common_target_days": int(valid.sum()),
            "changed_target_days": int(difference.gt(1e-12).any(axis=1).sum()),
            "mean_half_l1_distance": float(difference.sum(axis=1).mean() / 2) if valid.any() else None,
            "mean_abs_daily_rank_rho": float(correlations.abs().mean()) if len(correlations) else None,
        }
    return targets, diagnostics


def audit(output, preflight_path):
    preflight = read_verified_manifest(preflight_path)
    runtime = verify_runtime_snapshot(preflight["runtime"])
    config = experiment_config(ROOT)
    if (not preflight["training_only"] or runtime["sha256"] != preflight["runtime_sha256"]
            or _inventory(ROOT) != runtime["files"]
            or _manifest_payload(asdict(config)) != read_verified_manifest(Path(preflight["runtime"]) / "launch_config.json")):
        raise ValueError("current runtime does not match the frozen training input")
    stage = config.research_stage_plan.training_stage
    scripts = {name: digest(Path(__file__).with_name(name)) for name in (
        Path(__file__).name, "audit_ga_multiday_pressure.py", "audit_ga_pair_queue.py", "audit_ga_sell_path.py")}
    design_path = write_artifact(output / "design.json", {
        "hypothesis": "At comparable same-sign funding levels, stable signs forecast a larger aligned settlement-rate sum over the next-open three-day holding window",
        "iter_note": {
            "op_type": "add_factor",
            "hypothesis": "Persistent same-sign payments may indicate a funding regime that lasts through entry",
            "change": "Weight three-day signed funding sum by agreement across complete UTC event days",
            "expected": "At comparable levels and price moves, stable funding improves carry-side ordering",
        },
        "scope": "zero-label GA feature diagnostic; one formula, no formal IS, no execution or labels",
        "timing": "UTC dates t-2 through t inclusive; next-day open, hold 3, five groups; features through t",
        "daily_funding": "sum observed settlement rates, complete accounting status, reject duplicate timestamps, nonfinite or interpolated rates; require three consecutive quality days and four valid closes",
        "formula": "-sum(F[t-2:t]) * count(sign(F[d]) == sign(sum) and F[d] != 0)/3; zero total has zero score and cannot match",
        "matching": "within date and total sign, stable (3 aligned days) vs unstable (1 or 2); maximize disjoint feasible pairs then minimize distance",
        "matching_controls": CONTROLS, "rank_scope": "same-date same-sign eligible assets",
        "controls_definition": "absolute three-day total, last-day funding aligned to total sign, three-day close return",
        "caliper": CALIPER, "min_pairs": MIN_PAIRS, "min_days": MIN_DAYS, "min_quarter_days": MIN_QUARTER_DAYS,
        "comparators": COMPARATORS, "max_mean_abs_daily_rank_rho_exclusive": RANK_LIMIT,
        "min_changed_share_of_common_targets": MIN_CHANGED_SHARE,
        "min_quarter_coverage": MIN_QUARTER_COVERAGE,
        "cutoff": CUTOFF.date().isoformat(), "stage": asdict(stage),
        "snapshot_sha256": preflight["snapshot_sha256"], "runtime_sha256": runtime["sha256"], "script_sha256s": scripts,
        "market_label_query_cap": 0, "physical_backtest_cap": 0,
    }, immutable=True)
    inputs = Path(preflight["inputs"])
    verify_inputs(inputs, preflight["snapshot_sha256"])
    h5 = inputs / "crypto_quant.h5"
    full, measures = load_measures(h5, stage)
    short, prefix = load_measures(h5, replace(stage, end=CUTOFF))
    extra = full.eligible.columns.difference(short.eligible.columns)
    if full.eligible.loc[:CUTOFF, extra].to_numpy().any():
        raise ValueError("cutoff omitted a historical PIT member")
    pd.testing.assert_frame_equal(full.quality_eligible.loc[:CUTOFF, short.eligible.columns], short.quality_eligible)
    diffs = {name: check_prefix(matrix, prefix[name]) for name, matrix in measures.items()}
    profile = cost_profile(config, 1)
    signals = scheduled_signals(full, config, profile)
    prefix_signals = signals[signals <= CUTOFF]
    matches = {date: match_day(measures, date) for date in signals}
    if any(matches[date] != match_day(prefix, date) for date in prefix_signals):
        raise ValueError("matched pairs changed after cutoff")
    targets, diagnostics = compare(measures, profile, signals)
    short_targets, _ = compare(prefix, profile, prefix_signals)
    for name, weight in targets.items():
        diffs[f"{name}_target"] = check_prefix(weight, short_targets[name], zero_for_inactive=True)
    counts = pd.Series({day: len(pairs) for day, pairs in matches.items()})
    supported = counts.ge(MIN_PAIRS)
    quarters = signals.to_period("Q")
    support_by_quarter = {str(q): int(n) for q, n in supported.groupby(quarters).sum().items()}
    available = measures["candidate"].loc[signals].notna().sum(axis=1).groupby(quarters).sum()
    pit = full.quality_eligible.loc[signals].sum(axis=1).groupby(quarters).sum()
    coverage = {str(q): float(available[q] / pit[q]) for q in available.index}
    signs = Counter(sign for date, pairs in matches.items() if supported[date] for sign, *_ in pairs)
    gates = {
        "coverage": min(coverage.values()) >= MIN_QUARTER_COVERAGE,
        "matching_support": int(supported.sum()) >= MIN_DAYS and min(support_by_quarter.values()) >= MIN_QUARTER_DAYS,
        "ranking_distinct": all(row["mean_abs_daily_rank_rho"] is not None and row["mean_abs_daily_rank_rho"] < RANK_LIMIT
                                for row in diagnostics.values()),
        "targets_distinct": all(row["common_target_days"] >= MIN_DAYS
                                and row["changed_target_days"] >= MIN_CHANGED_SHARE * row["common_target_days"]
                                for row in diagnostics.values()),
    }
    verify_inputs(inputs, preflight["snapshot_sha256"])
    if (_inventory(ROOT) != runtime["files"] or verify_runtime_snapshot(preflight["runtime"]) != runtime
            or any(digest(Path(__file__).with_name(name)) != sha for name, sha in scripts.items())):
        raise ValueError("source changed during preflight")
    write_artifact(output / "summary.json", {
        "status": "passed_feature_preflight" if all(gates.values()) else "failed_feature_preflight",
        "design_sha256": digest(design_path), "gates": gates, "scheduled_days": len(signals),
        "prefix_matching_days": len(prefix_signals), "coverage_by_quarter": coverage,
        "matched_support_days": int(supported.sum()), "matched_support_by_quarter": support_by_quarter,
        "matched_pairs_on_supported_days": int(counts.loc[supported].sum()),
        "matched_pairs_by_sign_on_supported_days": {str(key): value for key, value in signs.items()},
        "matched_pairs_by_date": {date.date().isoformat(): pairs for date, pairs in matches.items()},
        "comparator_diagnostics": diagnostics, "cutoff_max_abs_diff": diffs,
        "market_label_queries": 0, "physical_backtests": 0, "ga_searches": 0,
    }, immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        audit(args.output, args.preflight)
    except Exception as error:
        write_artifact(args.output / "failure.json", {"error": str(error)}, immutable=True)
        raise


if __name__ == "__main__":
    main()
