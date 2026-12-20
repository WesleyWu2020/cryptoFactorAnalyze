"""Reconcile daily and five-minute taker amounts without querying returns."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_ga_pair_queue import (
    ROOT, _inventory, _manifest_payload, cost_profile, digest, experiment_config,
    load_stage, read_verified_manifest, scheduled_signals, verify_inputs,
    verify_runtime_snapshot, write_artifact,
)
from audit_ga_multiday_pressure import FIELDS, MIN_STATE_ASSETS, pressure_scores, state_support

# Match the repository's intraday validator for aggregated amount fields.
RTOL = ATOL = 1e-8
BAR = pd.Timedelta(minutes=5)
BARS_PER_DAY = 288


def aggregate_partition(bars):
    if bars.empty:
        return pd.DataFrame(columns=list(FIELDS)), []
    bars = bars.sort_values("date")
    stamps = bars["date"]
    day = stamps.dt.normalize()
    quote, buy = (bars[field] for field in FIELDS)
    valid = stamps.eq(stamps.dt.floor("5min"))
    valid &= bars["close_time"].eq(stamps + BAR - pd.Timedelta(milliseconds=1))
    valid &= ~stamps.duplicated(keep=False)
    valid &= np.isfinite(quote) & np.isfinite(buy) & quote.ge(0) & buy.ge(0) & buy.le(quote + ATOL)
    groups = bars[list(FIELDS)].groupby(day)
    aggregate = groups.sum(min_count=BARS_PER_DAY)
    good = groups.size().eq(BARS_PER_DAY) & valid.groupby(day).all() & aggregate[FIELDS[0]].gt(0)
    return aggregate.loc[good], list(good.index[~good])


def minute_aggregates(inputs, manifest, data):
    directory = inputs / "crypto_quant_5m"
    first, last = data.opens.index[[0, -1]]
    parts = {f"{month}.parquet" for month in pd.period_range(first, last, freq="M")}
    allowed = set(data.quality_eligible.columns[data.quality_eligible.any()])
    dates = data.opens.index
    matrices = {field: pd.DataFrame(np.nan, index=dates, columns=data.opens.columns) for field in FIELDS}
    rejected = []
    partitions = 0
    for item in manifest["files"]:
        path = inputs / item["path"]
        symbol = path.parent.name
        if (path.parent.parent != directory / "klines" or path.name not in parts or symbol not in allowed):
            continue
        partitions += 1
        bars = pd.read_parquet(path, columns=["date", "close_time", "symbol", *FIELDS],
                               filters=[("date", ">=", first), ("date", "<", last + pd.Timedelta(days=1))])
        if not bars["symbol"].eq(symbol).all():
            raise ValueError(f"symbol mismatch: {path}")
        aggregate, bad_days = aggregate_partition(bars)
        if not aggregate.empty:
            for field, matrix in matrices.items():
                if matrix.loc[aggregate.index, symbol].notna().any():
                    raise ValueError(f"multiple minute aggregates for a day: {path}")
                matrix.loc[aggregate.index, symbol] = aggregate[field]
        rejected.extend((date, symbol) for date in bad_days)
    exclusion_path = directory / "quality_exclusions.json"
    excluded = [(pd.Timestamp(item["date"]).normalize(), item["symbol"])
                for item in json.loads(exclusion_path.read_text())]
    return matrices, rejected, excluded, partitions


def side_masks(scores):
    control, balance = scores["control"], scores["balance"]
    return {
        "persistent_buy": control.gt(0) & balance.gt(0),
        "other_net_buy": control.gt(0) & balance.eq(0),
        "persistent_sell": control.lt(0) & balance.gt(0),
        "other_net_sell": control.lt(0) & balance.eq(0),
    }


def distribution(share, scores, signals):
    masks = {name: mask.loc[signals] for name, mask in side_masks(scores).items()}
    rows = {}
    for name in share.columns:
        values = share[name].dropna()
        if values.empty:
            continue
        rows[name] = {
            "daily_valid": len(values),
            "daily_buy_share": float(values.median()),
            "daily_net_buy": int(values.gt(.5).sum()),
            "daily_net_sell": int(values.lt(.5).sum()),
            "scheduled_valid": int(scores["control"].loc[signals, name].notna().sum()),
            **{key: int(mask[name].sum()) for key, mask in masks.items()},
        }
    quarters = {}
    for quarter in signals.to_period("Q").unique():
        values = share.loc[share.index.to_period("Q") == quarter].stack().dropna()
        quarters[str(quarter)] = {
            "daily_valid": len(values),
            "daily_median_buy_share": float(values.median()),
            "daily_net_buy": int(values.gt(.5).sum()),
            "daily_net_sell": int(values.lt(.5).sum()),
            "daily_neutral": int(values.eq(.5).sum()),
            **{key: int(mask.loc[signals.to_period("Q") == quarter].to_numpy().sum())
               for key, mask in masks.items()},
        }
    return rows, quarters


def cells(mask):
    return [[date.date().isoformat(), symbol] for date, symbol in mask.stack().loc[lambda x: x].index]


def audit(output, preflight_path, prior_path):
    preflight = read_verified_manifest(preflight_path)
    prior = read_verified_manifest(prior_path / "summary.json")
    prior_design = read_verified_manifest(prior_path / "design.json")
    if (preflight["status"] != "input_preflight_complete" or not preflight["training_only"]
            or prior["status"] != "failed_feature_preflight"
            or prior["design_sha256"] != prior_design["sha256"]
            or prior_design["input_sha256"] != preflight["snapshot_sha256"]):
        raise ValueError("expected matching frozen training inputs and prior failed preflight")
    runtime = verify_runtime_snapshot(preflight["runtime"])
    config = experiment_config(ROOT)
    if (_inventory(ROOT) != runtime["files"] or runtime["sha256"] != prior_design["runtime_sha256"]
            or _manifest_payload(asdict(config)) != read_verified_manifest(Path(preflight["runtime"]) / "launch_config.json")):
        raise ValueError("runtime/configuration differs from frozen preflight")
    stage = config.research_stage_plan.training_stage
    hashes = {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("audit_ga_multiday_pressure.py"),
                                         Path(__file__).with_name("audit_ga_pair_queue.py"))}
    if hashes["audit_ga_multiday_pressure.py"] != prior_design["script_sha256"] or hashes["audit_ga_pair_queue.py"] != prior_design["scheduling_script_sha256"]:
        raise ValueError("prior pressure or scheduling code changed")
    design = write_artifact(output / "design.json", {
        "scope": "data consistency and scheduled support; no new factor or economic test",
        "source_snapshot_sha256": preflight["snapshot_sha256"], "prior_preflight_sha256": prior["sha256"],
        "runtime_sha256": runtime["sha256"], "script_sha256s": hashes, "training_stage": asdict(stage),
        "minute_amount_tolerance": {"rtol": RTOL, "atol": ATOL},
        "minute_policy": "288 unique closed UTC grid bars, finite nonnegative amounts, taker buy at most quote + atol; honor stored exclusions",
        "market_label_queries": 0, "physical_backtests": 0,
    }, immutable=True)
    inputs = Path(preflight["inputs"])
    manifest = verify_inputs(inputs, preflight["snapshot_sha256"])
    print("Loading frozen daily data and summing five-minute amount fields", flush=True)
    data = load_stage(inputs / "crypto_quant.h5", stage, 0, FIELDS)
    if data.fingerprint != prior["full_feature_fingerprint"]:
        raise ValueError("daily data differs from prior run")
    daily = data.features
    quality = data.quality_eligible
    minute, rejected, excluded, partitions = minute_aggregates(inputs, manifest, data)
    excluded_mask = pd.DataFrame(False, index=quality.index, columns=quality.columns)
    for date, symbol in excluded:
        if date in quality.index and symbol in quality.columns:
            excluded_mask.loc[date, symbol] = True
    quote, buy = (daily[field] for field in FIELDS)
    daily_valid = quality & np.isfinite(quote) & np.isfinite(buy) & quote.gt(0) & buy.ge(0) & buy.le(quote)
    raw_minute_valid = minute[FIELDS[0]].notna() & minute[FIELDS[1]].notna()
    common = daily_valid & raw_minute_valid & ~excluded_mask
    mismatch = {}
    max_rel = {}
    for field in FIELDS:
        match = np.isclose(minute[field], daily[field], rtol=RTOL, atol=ATOL)
        mismatch[field] = cells(common & ~match)
        max_rel[field] = float(((minute[field] - daily[field]).abs() / daily[field].abs().clip(lower=ATOL))
                               .where(common).max().max())
    shares = (buy / quote).where(daily_valid)
    minute_share = (minute[FIELDS[1]] / minute[FIELDS[0]]).where(common)
    day_flips = cells(common & np.sign(2 * buy - quote).ne(np.sign(2 * minute[FIELDS[1]] - minute[FIELDS[0]])))
    original = pressure_scores(quote, buy, quality)
    signals = scheduled_signals(data, config, cost_profile(config, 1))
    support = state_support(original["control"].loc[signals], original["balance"].loc[signals])
    if len(signals) != prior["scheduled_signal_days"] or support != prior["state_support"]:
        raise ValueError("original state support did not reproduce")
    common_daily = pressure_scores(quote, buy, common)
    common_minute = pressure_scores(*(minute[field] for field in FIELDS), common)
    if not common_daily["control"].isna().equals(common_minute["control"].isna()):
        raise ValueError("common complete windows have different valid masks")
    masks = side_masks(common_daily)
    minute_masks = side_masks(common_minute)
    state_flips = {name: cells((mask != minute_masks[name]).loc[signals]) for name, mask in masks.items()}
    assets, quarters = distribution(shares, original, signals)
    buy_daily = original["control"].loc[signals]
    balance = original["balance"].loc[signals]
    persistent = (buy_daily.gt(0) & balance.gt(0)).sum(axis=1)
    other = (buy_daily.gt(0) & balance.eq(0)).sum(axis=1)
    enough_persistent = persistent.ge(MIN_STATE_ASSETS)
    enough_other = other.ge(MIN_STATE_ASSETS)
    buy_day_counts = {
        "both_enough": int((enough_persistent & enough_other).sum()),
        "persistent_only_enough": int((enough_persistent & ~enough_other).sum()),
        "other_only_enough": int((~enough_persistent & enough_other).sum()),
        "neither_enough": int((~enough_persistent & ~enough_other).sum()),
    }
    verify_inputs(inputs, preflight["snapshot_sha256"])
    if _inventory(ROOT) != runtime["files"] or any(digest(Path(__file__).with_name(p)) != h for p, h in hashes.items()):
        raise ValueError("source changed during audit")
    summary = {
        "status": "completed_data_audit",
        "design_sha256": read_verified_manifest(design)["sha256"],
        "daily_valid_cells": int(daily_valid.to_numpy().sum()),
        "daily_valid_cells_excluded_by_minute_policy": cells(daily_valid & excluded_mask),
        "daily_valid_nonexcluded_cells_without_valid_minutes": cells(daily_valid & ~excluded_mask & ~raw_minute_valid),
        "compared_cells": int(common.to_numpy().sum()),
        "minute_partitions": partitions, "rejected_observed_minute_days": len(rejected),
        "amount_mismatches": mismatch, "maximum_relative_amount_difference": max_rel,
        "maximum_absolute_buy_share_difference": float((shares - minute_share).abs().max().max()),
        "daily_pressure_sign_disagreements": day_flips,
        "scheduled_state_disagreements": state_flips,
        "original_daily_support": support,
        "common_daily_support": state_support(common_daily["control"].loc[signals], common_daily["balance"].loc[signals]),
        "common_minute_support": state_support(common_minute["control"].loc[signals], common_minute["balance"].loc[signals]),
        "original_buy_day_support_breakdown": buy_day_counts,
        "by_asset": assets, "by_quarter": quarters,
        "market_label_queries": 0, "physical_backtests": 0,
    }
    write_artifact(output / "summary.json", summary, immutable=True)
    print(f"Compared {summary['compared_cells']} cells across {partitions} partitions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        audit(args.output, args.preflight, args.prior)
    except Exception as error:
        write_artifact(args.output / "failure.json", {"error": str(error)}, immutable=True)
        raise


if __name__ == "__main__":
    main()
