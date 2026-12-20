"""Compare two proposal orders using frozen inputs and target weights only."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Genetic_Algorithm.artifacts import _manifest_payload, read_verified_manifest, write_artifact
from Genetic_Algorithm.baselines import fixed_baselines
from Genetic_Algorithm.cost_fitness import cost_profile
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import expression_hash
from Genetic_Algorithm.daily_intraday.features import stage_fields
from Genetic_Algorithm.data import CLOSED_BAR_SIGNAL_ELIGIBILITY, load_stage
from Genetic_Algorithm.evaluator import _frame_fingerprint
from Genetic_Algorithm.evolution import pair_discovery_templates
from Genetic_Algorithm.preparation_reuse_experiment import digest, experiment_config, verify_inputs
from Genetic_Algorithm.runtime_snapshot import _inventory, verify_runtime_snapshot
from factor_common.grouping import target_weights


def scheduled_signals(data, config, profile):
    plan = config.research_stage_plan
    entries = data.opens.index
    signals = entries - pd.Timedelta(days=profile.signal_delay_days)
    scheduled = (entries - pd.Timestamp(profile.anchor_date)).days % profile.rebalance_days == 0
    first = pd.Timestamp(plan.scoring_start)
    last = pd.Timestamp(plan.scoring_end) - pd.Timedelta(days=1 + config.hold_days)
    return signals[scheduled & signals.isin(entries) & (signals >= first) & (signals <= last)]


def values_and_weights(tree, data, signals, profile):
    values = evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index]
    signal = values.where(data.quality_eligible).replace([np.inf, -np.inf], np.nan)
    return values, target_weights(signal, profile)['long_short'].loc[signals]


def absolute_weights(weights):
    signed = weights.to_numpy()
    valid = np.isfinite(signed).all(axis=1) & (signed > 0).any(axis=1) & (signed < 0).any(axis=1)
    return np.abs(signed), valid


def overlap(candidate, reference):
    left, left_valid = candidate
    right, right_valid = reference
    common = left_valid & right_valid
    if not common.any():
        return None, 0
    lo = np.minimum(left[common], right[common]).sum(axis=1)
    hi = np.maximum(left[common], right[common]).sum(axis=1)
    return float(np.mean(lo / hi)), int(common.sum())


def order_key(row):
    if row['comparable']:
        return (0, -row['coverage'], row['max_overlap'], row['original_index'])
    return (1, 0, 0, row['original_index'])


def check_prefix(full, truncated, *, zero_for_inactive=False):
    prefix = full.loc[:truncated.index[-1]]
    pd.testing.assert_index_equal(prefix.index, truncated.index)
    extra = prefix.columns.difference(truncated.columns)
    inactive = prefix.loc[:, extra].to_numpy()
    empty = np.isnan(inactive)
    if zero_for_inactive:
        empty |= inactive == 0
    if not empty.all():
        raise ValueError('a post-cutoff asset has historical factor values or target weights')
    prefix = prefix.drop(columns=extra)
    pd.testing.assert_index_equal(prefix.columns, truncated.columns)
    a, b = prefix.to_numpy(), truncated.to_numpy()
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite] - b[finite]), initial=0.))


def summarize(rows):
    compared = [row['max_overlap'] for row in rows if row['comparable']]
    return {
        'proposals': len(rows), 'comparable': len(compared),
        'mean_coverage': float(np.mean([row['coverage'] for row in rows])),
        'mean_max_overlap': float(np.mean(compared)) if compared else None,
        'unique_absolute_weight_ids': len({row['absolute_weight_id'] for row in rows}),
    }


def audit(output, preflight_path):
    preflight = read_verified_manifest(preflight_path)
    if preflight['status'] != 'input_preflight_complete' or not preflight['training_only']:
        raise ValueError('expected a completed training input preflight')
    config = experiment_config(ROOT)
    runtime = verify_runtime_snapshot(preflight['runtime'])
    frozen_config = read_verified_manifest(Path(preflight['runtime']) / 'launch_config.json')
    if (_inventory(ROOT) != runtime['files'] or runtime['sha256'] != preflight['runtime_sha256']
            or _manifest_payload(asdict(config)) != frozen_config):
        raise ValueError('runtime or configuration differs from the input preflight')
    inputs = Path(preflight['inputs'])
    verify_inputs(inputs, preflight['snapshot_sha256'])
    stage = config.research_stage_plan.training_stage
    cutoff = pd.Timestamp('2024-12-31')
    top_n = 12
    queue, baselines = pair_discovery_templates(config), fixed_baselines(config)
    queue_ids = [expression_hash(tree) for tree in queue]
    baseline_ids = [expression_hash(tree) for tree in baselines]
    if not baselines or len(queue) < top_n or len(set(queue_ids)) != len(queue):
        raise ValueError('expected a distinct fixed queue and fixed baseline bank')
    script_hash = digest(__file__)
    write_artifact(output / 'design.json', {
        'preflight_sha256': preflight['sha256'], 'input_sha256': preflight['snapshot_sha256'],
        'runtime_sha256': runtime['sha256'], 'script_sha256': script_hash,
        'seed': config.seed, 'cutoff': str(cutoff.date()), 'top_n': top_n,
        'coverage_floor': config.min_day_coverage, 'common_date_floor': config.min_day_coverage,
        'baseline_support_rule': 'only baselines meeting coverage floor; require common support with every such baseline',
        'order': 'comparable first, coverage descending, maximum absolute overlap ascending, original index',
        'queue_ids': queue_ids, 'fixed_baseline_ids': baseline_ids,
    }, immutable=True)

    h5 = inputs / 'crypto_quant.h5'
    fields = stage_fields(config)
    print('Loading bounded training features and independent cutoff features', flush=True)
    full = load_stage(h5, stage, config.max_history, fields, bounded_intraday=True,
                      signal_eligibility=CLOSED_BAR_SIGNAL_ELIGIBILITY)
    if full.fingerprint != preflight['feature_fingerprint']:
        raise ValueError('training feature fingerprint differs from the input preflight')
    truncated = load_stage(h5, replace(stage, end=cutoff), config.max_history, fields,
                           bounded_intraday=True, signal_eligibility=CLOSED_BAR_SIGNAL_ELIGIBILITY)
    extra = full.market_membership.columns.difference(truncated.market_membership.columns)
    if full.market_membership.loc[:cutoff, extra].to_numpy().any():
        raise ValueError('truncated provider omitted a historical PIT member')
    pd.testing.assert_frame_equal(
        full.market_membership.loc[:cutoff, truncated.market_membership.columns],
        truncated.market_membership,
    )
    pd.testing.assert_frame_equal(full.eligible.loc[:cutoff, truncated.eligible.columns], truncated.eligible)
    profile = cost_profile(config, 1)
    signals = scheduled_signals(full, config, profile)
    prefix = signals[signals <= cutoff]
    if prefix.empty or len(prefix) == len(signals):
        raise ValueError('cutoff must leave scheduled dates on both sides')
    value_diff = weight_diff = 0.

    def measure(tree):
        nonlocal value_diff, weight_diff
        values, weights = values_and_weights(tree, full, signals, profile)
        short_values, short_weights = values_and_weights(tree, truncated, prefix, profile)
        value_diff = max(value_diff, check_prefix(values, short_values))
        weight_diff = max(weight_diff, check_prefix(weights, short_weights, zero_for_inactive=True))
        return weights, absolute_weights(weights)

    references = {}
    baseline_coverage = {}
    for identifier, tree in zip(baseline_ids, baselines, strict=True):
        _, ref = measure(tree)
        baseline_coverage[identifier] = float(ref[1].mean())
        if baseline_coverage[identifier] >= config.min_day_coverage:
            references[identifier] = ref
    if not references:
        raise ValueError('no fixed baseline meets the predeclared support floor')

    print(f'Comparing {len(queue)} pairs against {len(references)} supported baselines', flush=True)
    rows = []
    for index, (identifier, tree) in enumerate(zip(queue_ids, queue, strict=True)):
        weights, measured = measure(tree)
        coverage = float(measured[1].mean())
        scores = {ref_id: overlap(measured, ref) for ref_id, ref in references.items()}
        supported = {key: value for key, (value, days) in scores.items()
                     if days / len(signals) >= config.min_day_coverage}
        comparable = coverage >= config.min_day_coverage and len(supported) == len(references)
        nearest = max(supported, key=supported.get) if supported else None
        rows.append({'expression_id': identifier, 'ast': asdict(tree), 'original_index': index,
                     'coverage': coverage, 'comparable': comparable, 'common_supported_baselines': len(supported),
                     'max_overlap': supported[nearest] if nearest else None, 'nearest_baseline': nearest,
                     'absolute_weight_id': _frame_fingerprint(weights.abs())})
    ordered = sorted(rows, key=order_key)
    if sorted(reversed(rows), key=order_key) != ordered or {r['expression_id'] for r in ordered} != set(queue_ids):
        raise ValueError('queue replay or membership mismatch')
    verify_inputs(inputs, preflight['snapshot_sha256'])
    if _inventory(ROOT) != runtime['files'] or verify_runtime_snapshot(preflight['runtime']) != runtime or digest(__file__) != script_hash:
        raise ValueError('code changed during zero-label audit')
    for name, order in [('original_queue', rows), ('ordered_queue', ordered)]:
        write_artifact(output / f'{name}.json', {'fixed_baseline_ids': baseline_ids, 'queue': order}, immutable=True)
    write_artifact(output / 'summary.json', {
        'status': 'zero_label_audit_complete', 'candidates': len(rows), 'fixed_baselines': len(baselines),
        'supported_baselines': len(references), 'baseline_coverage': baseline_coverage,
        'scheduled_signal_days': len(signals), 'prefix_signal_days': len(prefix),
        'post_cutoff_inactive_assets': list(extra),
        'cutoff': str(cutoff.date()), 'prefix_expressions_checked': len(rows) + len(baselines),
        'factor_max_abs_diff': value_diff, 'weight_max_abs_diff': weight_diff,
        'original_top12': summarize(rows[:top_n]), 'ordered_top12': summarize(ordered[:top_n]),
        'shared_top12': len({r['expression_id'] for r in rows[:top_n]}
                            & {r['expression_id'] for r in ordered[:top_n]}),
        'market_label_queries': 0, 'physical_backtests': 0,
        'scope': 'target-weight proxy; no returns, realized positions or admission metrics',
    }, immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--preflight', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        audit(args.output, args.preflight)
    except Exception as error:
        write_artifact(args.output / 'failure.json', {'status': 'failed', 'error': str(error)}, immutable=True)
        raise


if __name__ == '__main__':
    main()
