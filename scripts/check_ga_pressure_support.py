"""Check zero-label support on immutable training inputs; freeze, never query labels."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def diagnostic_contract():
    return {
        'kind': 'signed_pressure_response_diagnostic_v1',
        'registration': 'post_result_exploratory; prior training outcomes influenced question',
        'hypothesis': 'Response continuation is positive and stronger in aligned pressure/response states, with incremental prediction beyond fixed controls.',
        'competing_explanation': 'Contemporaneous adjustment has expired before next open; ordinary momentum explains the response.',
        'states': {'aligned': 'finite(p,r), p!=0, r!=0, sign(p)==sign(r)',
                   'opposed': 'finite(p,r), p!=0, r!=0, sign(p)!=sign(r)',
                   'zero': 'finite(p,r) and (p==0 or r==0); excluded, separately reported',
                   'missing': 'nonfinite p or r; excluded, never filled'},
        'availability': 'fully closed UTC day t; PIT membership and daily kline quality known at t',
        'features': ['MA20_available(event_response_5m_daily_v4)', 'MA20_available(return_1d)'],
        'direction': 1, 'window': 20, 'hold_days': 3, 'groups': 5,
        'label': {'formula': 'open[t+4]/open[t+1]-1', 'use': 'evaluation only',
                  'maturity_end': '2025-06-30', 'last_signal': '2025-06-26',
                  'no_future_membership_or_future_quality_filter': True,
                  'invalid_exit_or_entry': 'exclude from paired diagnostic; report attrition against frozen no-label mask'},
        'calendar': {'calibration': ['2024-04-01', '2024-06-30'],
                     'scoring': ['2024-07-01', '2025-06-26'],
                     'screening_loaded': False, 'joint_final_loaded': False, 'uses_2026': False},
        'common_sample': 'frozen PIT & quality(t) & finite(p,r,response20,momentum20), nonzero state; intersect finite formal label only at query; same assets for all comparisons',
        'rank_transform': '(average_rank - 0.5)/n - 0.5 within date over combined aligned+opposed common assets; label ranks used only in diagnostics',
        'primary_contrast': 'daily beta_response(aligned) - beta_response(opposed)',
        'daily_model': 'each state separately: centered ranked Y on centered ranked response20 and momentum20; beta=(X.T@X+1e-6*I)^-1@X.T@y; intercept by centering; fixed ridge, no tuning',
        'co_required_statistics': ['mean primary contrast > 0', 'mean beta_response(aligned) > 0',
                                   'out-of-time daily paired MSE(baseline)-MSE(augmented) > 0'],
        'incremental': {
            'baseline_X': ['rank_response20', 'rank_momentum20', 'aligned_indicator'],
            'augmented_X': ['rank_response20', 'rank_momentum20', 'aligned_indicator', 'aligned_indicator*rank_response20'],
            'predictor': 'ridge alpha=1, unpenalized intercept; training-only mean/std (zero std -> scale1); each training date weight1/n_date; no tuning',
            'time_validation': 'expanding monthly; first prediction month 2024-10; all training signal dates from 2024-07-01 whose t+4 exit is strictly before prediction-month start',
            'loss': 'per-date common-asset mean squared error of rank label; paired difference, then equal-weight date mean',
            'support': {'min_training_dates': 60, 'min_training_asset_days': 600,
                        'min_scored_dates': 120, 'min_scored_dates_per_quarter': 40},
        },
        'label_support': {'min_assets_per_state': 5, 'min_distinct_X_values': 2,
                          'min_distinct_Y_values_per_state': 2,
                          'min_primary_dates': 180, 'min_primary_dates_per_quarter': 40},
        'inference': {'method': 'circular moving date-block percentile intervals; resample full original calendar, keep missing dates, never compress gaps; all assets stay together',
                      'block_days': 10, 'replicates': 999, 'seed': 42001,
                      'family_size': 3, 'family_alpha': .05, 'individual_two_sided_coverage': 1 - .05 / 3,
                      'quantiles': [.05 / 6, 1 - .05 / 6],
                      'replicate_failure': 'UNAVAILABLE if any replicate has no finite dates; no redraw'},
        'decision': {'SUPPORTED': 'all 3 simultaneous lower bounds >0 and all support gates pass; propose only one conditional candidate for original net-cost admission',
                     'CONTRADICTED': 'adequate support and any upper bound <0; stop this specific positive prediction',
                     'INCONCLUSIVE': 'support/precision insufficient or intervals cross zero; stop, no automatic budget expansion',
                     'UNAVAILABLE': 'not executed or invalid measurement/implementation; repair without mechanism inference'},
        'budgets': {'authorized_this_task_label_queries': 0, 'future_shared_training_label_queries_cap': 1,
                    'registered_statistical_comparisons': 3, 'future_label_looks_comparison_units': 3,
                    'formal_factor_evaluations': 0, 'physical_backtest_calls': 0, 'oos_queries': 0},
        'prohibitions': ['no sign/window/horizon/state-threshold scan', 'no automatic label query or GA launch',
                         'no investment admission or causal identification from diagnostic support',
                         'no unseen-OOS or complete adaptive-search correction claim'],
        'execution_status': 'DESIGN_FROZEN_ONLY; label estimator not implemented or executed',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origin', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    origin, output = args.origin.resolve(), args.output.resolve()
    runtime, inputs = Path(str(origin) + '.runtime'), Path(str(origin) + '.inputs')
    # Load only this new label-free calculation locally, all business code frozen.
    spec = importlib.util.spec_from_file_location('frozen_pressure_support', root / 'Genetic_Algorithm/pressure_support.py')
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    sys.path.insert(0, str(runtime))
    import numpy as np
    import pandas as pd
    from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
    from Genetic_Algorithm.runtime_snapshot import verify_runtime_snapshot
    from Genetic_Algorithm.config import load_config
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.pressure_response import research_bank
    from factor_common import labels, backtest
    def forbidden(*a, **kw):
        raise AssertionError('labels and backtests prohibited in zero-label support check')
    labels.make_labels = backtest.run_backtest = forbidden
    business = ['Genetic_Algorithm.data', 'factor_common.data_provider', 'Genetic_Algorithm.daily_intraday.evaluator']
    if any(not Path(sys.modules[n].__file__).resolve().is_relative_to(runtime) for n in business):
        raise ValueError('business modules escaped frozen runtime')
    rm = verify_runtime_snapshot(runtime)
    im = read_verified_manifest(inputs / 'snapshot.json')
    original = read_verified_manifest(origin / 'summary.json')
    training_summary = read_verified_manifest(origin / 'training/summary.json')
    training_plan = read_verified_manifest(origin / 'training/experiment.json')
    if (original['training_summary_sha256'] != training_summary['sha256']
            or training_summary['plan_sha256'] != training_plan['sha256']):
        raise ValueError('origin training policy commitment changed')
    signal_policy = training_plan.get('signal_eligibility')
    cfg = load_config(runtime / 'Genetic_Algorithm/configs/pressure_response_3d_study.json')
    if not im['training_only'] or im['last_loaded_stage_end'][:10] != '2025-06-30':
        raise ValueError('unexpected input scope')
    def check_inputs():
        for row in im['files']:
            path = inputs / row['path']
            if (not path.resolve().is_relative_to(inputs) or path.stat().st_nlink != 1 or
                    path.stat().st_mode & 0o222 or path.stat().st_size != row['size'] or digest(path) != row['sha256']):
                raise ValueError('input changed: ' + row['path'])
    sources = {str(p.relative_to(root)): digest(p) for p in
               (Path(__file__), root / 'Genetic_Algorithm/pressure_support.py')}
    check_inputs()
    output.mkdir(parents=True, exist_ok=False)
    plan = {'kind': 'zero_label_support_v1', 'frozen_at': datetime.now(timezone.utc).isoformat(),
            'origin': str(origin), 'runtime_sha256': rm['sha256'], 'inputs_sha256': im['sha256'],
            'original_summary_sha256': original['sha256'], 'source_hashes': sources,
            'support_rule': support.SUPPORT_RULE, 'diagnostic_contract': diagnostic_contract()}
    write_artifact(output / 'pre_support_plan.json', plan, immutable=True)
    for relative in sources:
        shutil.copyfile(root / relative, output / Path(relative).name)
        (output / Path(relative).name).chmod(0o444)
    write_artifact(output / 'started.json', {'at': datetime.now(timezone.utc).isoformat()}, immutable=True)
    try:
        data = load_stage(inputs / 'crypto_quant.h5', cfg.research_stage_plan.training_stage, cfg.max_history,
                          ('event_pressure_5m_daily_v4', 'event_response_5m_daily_v4', 'close'),
                          include_accounting=False, bounded_intraday=True,
                          **({'signal_eligibility': signal_policy} if signal_policy else {}))
        print('Bounded label-free training inputs loaded.', flush=True)
        bank = research_bank()
        def signals(features, eligible):
            return [evaluate_tree(bank[name], features, eligible) for name in ('response', 'daily_return')]
        x, m = signals(data.features, data.eligible)
        p, r = [data.features[n] for n in ('event_pressure_5m_daily_v4', 'event_response_5m_daily_v4')]
        membership = data.market_membership if signal_policy else data.eligible
        summary, counts, masks = support.support_check(p, r, x, m, membership, data.quality_eligible,
                                                      start='2024-07-01', end='2025-06-26')
        cutoffs = []
        for cutoff in ('2024-09-30', '2024-12-31', '2025-03-31'):
            xx, mm = signals({k: v.loc[:cutoff] for k, v in data.features.items()}, data.eligible.loc[:cutoff])
            for full, prefix in ((x, xx), (m, mm)):
                pd.testing.assert_frame_equal(full.loc[:cutoff], prefix)
            prefix_states = support.signed_states(p.loc[:cutoff], r.loc[:cutoff])
            for k, full in support.signed_states(p, r).items():
                pd.testing.assert_frame_equal(full.loc[:cutoff], prefix_states[k])
            cutoffs.append({'cutoff': cutoff, 'max_abs_diff': 0., 'nan_mask_equal': True})
        counts.to_parquet(output / 'daily_support.parquet')
        # Freeze exact common masks/scores for the later diagnostic, never labels.
        panels = {'pressure': p, 'response': r, 'response20': x, 'momentum20': m,
                  'pit': membership, 'quality': data.quality_eligible}
        for name, frame in panels.items():
            frame.loc['2024-07-01':'2025-06-26'].to_parquet(output / (name + '.parquet'))
        check_inputs()
        assert verify_runtime_snapshot(runtime) == rm
        assert read_verified_manifest(origin / 'summary.json') == original
        assert all(digest(root / k) == v for k, v in sources.items())
        write_artifact(output / 'support.json', {**summary, 'cutoff_checks': cutoffs,
                       'data_audit': data.audit, 'data_fingerprint': data.fingerprint,
                       'raw_input_files_verified': len(im['files']), 'inputs_and_origin_unchanged': True,
                       'labels_guarded': True, 'uses_2026': False}, immutable=True)
        artifacts = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
        write_artifact(output / 'diagnostic_design.json', {
            **plan['diagnostic_contract'], 'frozen_at': datetime.now(timezone.utc).isoformat(),
            'source_hashes': sources, 'origin_runtime_sha256': rm['sha256'], 'inputs_sha256': im['sha256'],
            'fixed_control_asts': {n: asdict(bank[n]) for n in ('response', 'daily_return')},
            'support_status': summary['support_status'], 'support_artifacts': artifacts,
            'next_execution_requires': 'separate explicit label-query instruction and verified estimator implementation; support failure stops execution',
        }, immutable=True)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except Exception as exc:
        write_artifact(output / 'failure.json', {'error_type': type(exc).__name__, 'error': str(exc)}, immutable=True)
        raise


if __name__ == '__main__':
    main()
