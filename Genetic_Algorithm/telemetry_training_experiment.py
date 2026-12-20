"""Frozen, training-only telemetry pilot. No validation or final-test entry point."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json

from .artifacts import read_verified_manifest, write_artifact
from .baseline_protocol import _comparison_configs, run_baseline_protocol
from .config import explicit_research_stage_plan, load_config
from .runtime_snapshot import verify_runtime_snapshot
from .temporal import calibrate_state_risk


def load_design(path):
    raw = json.loads(Path(path).read_text())
    required = {'kind', 'base_config', 'base_config_sha256', 'seed', 'search_backtest_budget',
                'total_backtest_limit', 'search_evaluation_budget', 'generations',
                'record_training_telemetry', 'stop_after_training', 'engine_hashes'}
    if set(raw) != required or raw['kind'] != 'training_telemetry_pilot_v1':
        raise ValueError('invalid training telemetry design')
    if raw['record_training_telemetry'] is not True or raw['stop_after_training'] is not True:
        raise ValueError('pilot must enable telemetry and stop after training')
    if any(type(raw[k]) is not int for k in ('search_backtest_budget', 'total_backtest_limit',
                                            'search_evaluation_budget', 'generations')):
        raise ValueError('pilot budgets must be integers')
    if (type(raw['seed']) is not int or raw['seed'] != 42001 or
            raw['search_backtest_budget'] != 128 or raw['total_backtest_limit'] != 512 or
            raw['search_evaluation_budget'] != 1024 or raw['generations'] != 32):
        raise ValueError('pilot seed and budgets are precommitted')
    root = Path(__file__).resolve().parents[1]
    if Path(raw['base_config']).name != raw['base_config']:
        raise ValueError('base config must be a bundled filename')
    base_path = root / 'Genetic_Algorithm/configs' / raw['base_config']
    if hashlib.sha256(base_path.read_bytes()).hexdigest() != raw['base_config_sha256']:
        raise ValueError('pilot base config changed')
    if not raw['engine_hashes'] or 'Genetic_Algorithm/telemetry_training_experiment.py' not in raw['engine_hashes']:
        raise ValueError('pilot requires source commitments')
    for name, digest in raw['engine_hashes'].items():
        file = (root / name).resolve()
        if not file.is_relative_to(root / 'Genetic_Algorithm') or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('pilot source commitment changed')
    base = replace(load_config(base_path), seed=raw['seed'], generations=raw['generations'],
                   search_backtest_budget=raw['search_backtest_budget'], search_evaluation_budget=raw['search_evaluation_budget'],
                   search_space='mixed', intraday_sampling_probability=.5, route_aware_parent_budget=True)
    plan = explicit_research_stage_plan(base)
    if (plan is None or plan.scoring_end != '2025-06-30' or base.hold_days != 3 or base.n_groups != 5
            or base.return_correlation_limit != .6 or base.position_overlap_limit != .7
            or base.reference_factor != 'GP_Factor'):
        raise ValueError('pilot must preserve the explicit training calendar and existing research gates')
    configs = {
        'fixed_baselines': replace(base, search_strategy='baseline', route_aware_parent_budget=False,
            scheduled_discovery_continuation=False, pair_discovery_budget_fraction=0., research_cycle_budget_fraction=0.),
        'random_s42001': replace(base, search_strategy='random', route_aware_parent_budget=False, scheduled_discovery_continuation=False,
            pair_discovery_budget_fraction=0., research_cycle_budget_fraction=0.),
        'genetic_s42001': replace(base, search_strategy='genetic'),
    }
    return raw, base, _comparison_configs(base, configs)


def run_experiment(h5, root, design_path, *, raw_account_reuse=False):
    if type(raw_account_reuse) is not bool:
        raise TypeError('raw_account_reuse must be boolean')
    design, base, configs = load_design(design_path)
    if raw_account_reuse:
        base = replace(base, raw_account_reuse=True)
        configs = {arm: replace(cfg, raw_account_reuse=True) for arm, cfg in configs.items()}
    runtime = verify_runtime_snapshot(Path(__file__).resolve().parents[1])
    if runtime is None:
        raise ValueError('training pilot requires a private runtime snapshot')
    inputs = read_verified_manifest(Path(h5).resolve().parent / 'snapshot.json')
    if inputs.get('training_only') is not True or inputs['last_loaded_stage_end'][:10] != '2025-06-30':
        raise ValueError('training pilot requires training-bounded input inventory')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    write_artifact(root / 'experiment.json', {
        'kind': design['kind'], 'design': design, 'arms': {k: asdict(v) for k, v in configs.items()},
        'runtime_sha256': runtime['sha256'], 'inputs_sha256': inputs['sha256'],
        'stage': asdict(base.research_stage_plan.training_stage),
        'active_search_call_ceiling': 256, 'total_physical_call_ceiling': 1536,
        'budget_scope': 'per-task total cap includes preparation; shared preparation is physically charged once',
        'comparison_scope': 'telemetry pilot, not a multi-seed effectiveness test',
        'stop_after_training': True, 'validation_outcomes_loaded': False, 'uses_2026': False,
        'automatic_export_or_admission': False,
    }, immutable=True)
    (root / 'status.txt').write_text('running\n')
    try:
        write_artifact(root / 'progress.json', {'phase': 'state_risk_calibration'}, immutable=False)
        calibration = calibrate_state_risk(base)
        write_artifact(root / 'state_risk_calibration.json', calibration, immutable=True)
        if calibration['status'] != 'passed':
            raise ValueError('state risk calibration failed; no search started')
        path = run_baseline_protocol(h5, root / 'training', base,
            first_outer=base.research_stage_plan.independent_start,
            last_outer=base.research_stage_plan.independent_end,
            diagnostic_repeats=0, search_configs=configs, record_training_telemetry=True,
            stop_after_training=True, total_backtest_limit=design['total_backtest_limit'])
        training = read_verified_manifest(path)
        if training['status'] != 'training_complete' or training.get('validation_outcomes_loaded') is not False:
            raise ValueError('pilot did not stop at the training-only boundary')
        rows = []
        for arm in configs:
            observed = read_verified_manifest(root / 'training/controls_01' / f'observed_{arm}.json')
            budget = observed['research']['backtest_budget']
            telemetry = budget['telemetry']
            if (budget['actual_calls'] > design['total_backtest_limit'] or not telemetry['complete']
                    or telemetry['physical_calls_started'] != budget['actual_calls']):
                raise ValueError('pilot telemetry or total budget does not reconcile')
            rows.append({'arm': arm, 'budget': budget, 'training_certified': len(observed['candidates']),
                         'pending': len(observed['pending_candidates'])})
        write_artifact(root / 'summary.json', {'status': 'training_complete', 'rows': rows,
            'training_summary': str(path), 'training_summary_sha256': training['sha256'],
            'validation_outcomes_loaded': False, 'uses_2026': False, 'automatic_export_or_admission': False}, immutable=True)
        (root / 'status.txt').write_text('training_complete\n')
        write_artifact(root / 'progress.json', {'phase': 'training_complete'})
    except Exception as exc:
        write_artifact(root / 'failure.json', {'type': type(exc).__name__, 'error': str(exc)}, immutable=True)
        (root / 'status.txt').write_text('failed\n')
        raise
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5', required=True)
    parser.add_argument('--design', required=True)
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    print(run_experiment(args.h5, args.run_dir, args.design), flush=True)
