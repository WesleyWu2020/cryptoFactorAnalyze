"""Frozen feature-only preflight for multi-day signed-flow persistence."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

from audit_ga_pair_queue import (
    ROOT, _inventory, _manifest_payload, check_prefix, cost_profile, digest,
    experiment_config, load_stage, np, pd, read_verified_manifest, scheduled_signals,
    target_weights, verify_inputs, verify_runtime_snapshot, write_artifact,
)
from Genetic_Algorithm.cost_fitness import signal_breadth_evidence

FIELDS = ("quote_volume", "taker_buy_quote_volume")
WINDOW = 3
CUTOFF = pd.Timestamp("2024-12-31")
MIN_STATE_ASSETS = 5
MIN_STATE_DATES = 60
MIN_STATE_DATES_PER_QUARTER = 10
MIN_CHANGED_DATE_FRACTION = .5


def pressure_scores(quote, buy, eligible):
    usable = eligible & np.isfinite(quote) & np.isfinite(buy)
    usable &= quote.gt(0) & buy.ge(0) & buy.le(quote)
    quote = quote.where(usable)
    flow = 2 * buy.where(usable) - quote
    total = flow.rolling(WINDOW).sum()
    control = total / quote.rolling(WINDOW).sum()
    positive_min = flow.rolling(WINDOW).min().clip(lower=0)
    negative_min = (-flow.rolling(WINDOW).max()).clip(lower=0)
    directional_min = positive_min + negative_min
    mass = flow.abs().rolling(WINDOW).sum()
    balance = WINDOW * directional_min / mass.where(mass.gt(0))
    balance = balance.mask(mass.eq(0), 0).where(control.notna())
    return {"control": control, "balance": balance, "candidate": control * (1 + balance)}


def synthetic_checks():
    quote = pd.DataFrame(100., index=range(3), columns=list("abcdefg"))
    flow = pd.DataFrame([[10., 0., -10., 40., 0., 10., 1.],
                         [10., 0., -10., -20., 0., 10., 1.],
                         [10., 30., -10., 10., 0., 10., 102.]], columns=quote.columns)
    buy = (quote + flow) / 2
    eligible = quote.notna()
    eligible.loc[1, "f"] = False
    scores = pressure_scores(quote, buy, eligible)
    expected = {"control": [.1, .1, -.1, .1, 0., np.nan, np.nan],
                "balance": [1., 0., 1., 0., 0., np.nan, np.nan],
                "candidate": [.2, .1, -.2, .1, 0., np.nan, np.nan]}
    for name, values in expected.items():
        np.testing.assert_allclose(scores[name].iloc[-1], values, rtol=0, atol=1e-12)
        assert scores[name].iloc[:2].isna().all().all()
    swapped = pressure_scores(quote, quote - buy, eligible)
    for name in ("control", "candidate"):
        np.testing.assert_allclose(swapped[name], -scores[name], rtol=0, atol=1e-12)
    np.testing.assert_allclose(swapped["balance"], scores["balance"], rtol=0, atol=1e-12)


def load_scores(h5, stage):
    data = load_stage(h5, stage, 0, FIELDS)
    scores = pressure_scores(*(data.features[field] for field in FIELDS), data.quality_eligible)
    assert scores["candidate"].isna().equals(scores["control"].isna())
    return data, scores


def state_support(control, balance):
    results = {}
    for name, side in (("buy", control.gt(0)), ("sell", control.lt(0))):
        persistent = (side & balance.gt(0)).sum(axis=1)
        concentrated_or_mixed = (side & balance.eq(0)).sum(axis=1)
        paired = persistent.ge(MIN_STATE_ASSETS) & concentrated_or_mixed.ge(MIN_STATE_ASSETS)
        results[name] = {
            "persistent_asset_dates": int(persistent.sum()),
            "concentrated_or_mixed_asset_dates": int(concentrated_or_mixed.sum()),
            "joint_support_days": int(paired.sum()),
            "joint_support_by_quarter": {
                str(quarter): int(count)
                for quarter, count in paired.groupby(paired.index.to_period("Q")).sum().items()
            },
        }
    return results


def audit(output, preflight_path):
    preflight = read_verified_manifest(preflight_path)
    if preflight["status"] != "input_preflight_complete" or not preflight["training_only"]:
        raise ValueError("expected verified bounded inputs")
    runtime = verify_runtime_snapshot(preflight["runtime"])
    config = experiment_config(ROOT)
    frozen_config = read_verified_manifest(Path(preflight["runtime"]) / "launch_config.json")
    if (_inventory(ROOT) != runtime["files"] or runtime["sha256"] != preflight["runtime_sha256"]
            or _manifest_payload(asdict(config)) != frozen_config):
        raise ValueError("runtime/configuration differs from input preflight")
    stage = config.research_stage_plan.training_stage
    script_hash = digest(__file__)
    scheduling_script = Path(__file__).with_name("audit_ga_pair_queue.py")
    scheduling_hash = digest(scheduling_script)
    design = write_artifact(output / "design.json", {
        "relation": "incremental three-day continuation from distributed same-side taker pressure",
        "historical_exposure": "post-result design; no new label access",
        "competing_explanation": "offsetting liquidity or exhaustion removes continuation",
        "control": "sum(2*buy-quote,3)/sum(quote,3)",
        "candidate": "control*(1+balance); balance=3*min(abs(daily_flow))/sum(abs(daily_flow)) for strictly same sign, else 0",
        "mask": "three consecutive complete PIT daily records with finite quote>0 and 0<=buy<=quote",
        "fields": FIELDS,
        "window_days": WINDOW, "factor_direction": 1, "hold_days": config.hold_days,
        "cutoff": CUTOFF.date().isoformat(), "training_stage": asdict(stage),
        "input_sha256": preflight["snapshot_sha256"], "runtime_sha256": runtime["sha256"],
        "script_sha256": script_hash, "scheduling_script_sha256": scheduling_hash,
        "gates": {"min_day_coverage_per_quarter": config.min_day_coverage,
                  "min_joint_state_assets_per_side_and_regime": MIN_STATE_ASSETS,
                  "min_joint_state_days_each_side": MIN_STATE_DATES,
                  "min_joint_state_days_each_quarter_each_side": MIN_STATE_DATES_PER_QUARTER,
                  "min_signed_target_changed_date_fraction": MIN_CHANGED_DATE_FRACTION},
        "market_label_query_cap": 0, "physical_backtest_cap": 0,
    }, immutable=True)
    synthetic_checks()
    inputs = Path(preflight["inputs"])
    verify_inputs(inputs, preflight["snapshot_sha256"])
    h5 = inputs / "crypto_quant.h5"
    full, scores = load_scores(h5, stage)
    short, prefix_scores = load_scores(h5, replace(stage, end=CUTOFF))
    extra = full.eligible.columns.difference(short.eligible.columns)
    if full.eligible.loc[:CUTOFF, extra].to_numpy().any():
        raise ValueError("cutoff omitted a historical PIT member")
    pd.testing.assert_frame_equal(full.quality_eligible.loc[:CUTOFF, short.eligible.columns],
                                  short.quality_eligible)
    diffs = {name: check_prefix(value, prefix_scores[name]) for name, value in scores.items()}
    profile = cost_profile(config, 1)
    signals = scheduled_signals(full, config, profile)
    targets, breadth, coverage = {}, {}, {}
    for name in ("control", "candidate"):
        signal = scores[name].loc[signals]
        breadth[name] = signal_breadth_evidence(signal, config, 1)
        usable = signal.notna().sum(axis=1).ge(config.min_pairs)
        coverage[name] = {str(q): float(value) for q, value in usable.groupby(signals.to_period("Q")).mean().items()}
        weight = target_weights(scores[name], profile)["long_short"]
        prefix = target_weights(prefix_scores[name], profile)["long_short"]
        diffs[f"{name}_target"] = check_prefix(weight, prefix, zero_for_inactive=True)
        targets[name] = weight.loc[signals]
    left, right = (targets[name].to_numpy() for name in ("control", "candidate"))
    joint = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    joint &= (np.abs(left).sum(axis=1) > 0) & (np.abs(right).sum(axis=1) > 0)
    changed = (np.abs(left[joint] - right[joint]) > 1e-12).any(axis=1)
    change_fraction = float(changed.mean()) if len(changed) else 0.
    support = state_support(scores["control"].loc[signals], scores["balance"].loc[signals])
    gates = {
        "coverage": all(value >= config.min_day_coverage for row in coverage.values() for value in row.values()),
        "breadth": all(row["passed"] for row in breadth.values()),
        "scheduled_targets_distinct": change_fraction >= MIN_CHANGED_DATE_FRACTION,
        "state_support": all(row["joint_support_days"] >= MIN_STATE_DATES
                             and min(row["joint_support_by_quarter"].values()) >= MIN_STATE_DATES_PER_QUARTER
                             for row in support.values()),
    }
    verify_inputs(inputs, preflight["snapshot_sha256"])
    if (_inventory(ROOT) != runtime["files"] or verify_runtime_snapshot(preflight["runtime"]) != runtime
            or digest(__file__) != script_hash or digest(scheduling_script) != scheduling_hash):
        raise ValueError("code changed during preflight")
    write_artifact(output / "summary.json", {
        "status": "passed_feature_preflight" if all(gates.values()) else "failed_feature_preflight",
        "design_sha256": read_verified_manifest(design)["sha256"],
        "gates": gates, "synthetic_checks": "passed", "cutoff_max_abs_diff": diffs,
        "full_feature_fingerprint": full.fingerprint, "cutoff_feature_fingerprint": short.fingerprint,
        "scheduled_signal_days": len(signals), "joint_target_days": int(joint.sum()),
        "changed_target_days": int(changed.sum()), "changed_target_fraction": change_fraction,
        "mean_half_l1_target_distance": float(np.abs(left[joint] - right[joint]).sum(axis=1).mean() / 2) if joint.any() else None,
        "coverage_by_quarter": coverage, "breadth": breadth, "state_support": support,
        "market_label_queries": 0, "physical_backtests": 0,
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
