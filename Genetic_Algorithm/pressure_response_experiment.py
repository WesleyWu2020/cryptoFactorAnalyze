"""Frozen five-member mechanism bank using the existing training-only protocol."""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import json

from .artifacts import read_verified_manifest, write_artifact
from .baseline_protocol import run_baseline_protocol
from .config import load_config
from .daily_intraday.expression import expression_hash
from .export import _ast_payload
from .pressure_response import MECHANISM_CARD, research_bank
from .runtime_snapshot import verify_runtime_snapshot
from .temporal import calibrate_state_risk


def load_design(path):
    raw = json.loads(Path(path).read_text())
    if set(raw) != {'kind', 'frozen_at', 'base_config', 'base_config_sha256', 'engine_hashes',
                    'stop_after_training', 'total_backtest_limit', 'mechanism_card', 'candidate_bank'}:
        raise ValueError('invalid pressure-response design schema')
    if datetime.fromisoformat(raw['frozen_at']).tzinfo is None:
        raise ValueError('pressure-response freeze time must include timezone')
    if (raw['kind'] != 'pressure_response_finite_training_v1' or raw['stop_after_training'] is not True
            or type(raw['total_backtest_limit']) is not int or raw['total_backtest_limit'] != 256):
        raise ValueError('pressure-response study must keep its frozen training-only budget')
    root = Path(__file__).resolve().parents[1]
    if Path(raw['base_config']).name != raw['base_config']:
        raise ValueError('base config must be bundled')
    base = root / 'Genetic_Algorithm/configs' / raw['base_config']
    if hashlib.sha256(base.read_bytes()).hexdigest() != raw['base_config_sha256']:
        raise ValueError('pressure-response base config changed')
    required_sources = {'Genetic_Algorithm/pressure_response.py',
                        'Genetic_Algorithm/pressure_response_experiment.py', 'factor_common/data_provider.py'}
    if not required_sources <= set(raw['engine_hashes']):
        raise ValueError('pressure-response design requires source commitments')
    for name, digest in raw['engine_hashes'].items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('pressure-response source commitment changed')
    expected = {name: {'expression_id': expression_hash(tree), 'ast': _ast_payload(tree)}
                for name, tree in research_bank().items()}
    if raw['mechanism_card'] != MECHANISM_CARD or raw['candidate_bank'] != expected:
        raise ValueError('pressure-response hypothesis or finite bank changed')
    config = load_config(base)
    if (config.fixed_baseline_bank != 'pressure_response_v1' or config.search_strategy != 'baseline'
            or config.seed != 42001 or config.generations != 1 or config.search_backtest_budget != 64
            or config.search_evaluation_budget != 128 or config.hold_days != 3 or config.n_groups != 5
            or config.demand_feedback_reserve or config.pair_discovery_budget_fraction
            or config.research_cycle_budget_fraction or config.research_stage_plan is None
            or config.research_stage_plan.scoring_end != '2025-06-30'
            or config.return_correlation_limit != .6 or config.position_overlap_limit != .7):
        raise ValueError('pressure-response config changed research gates, calendar, finite bank or budget')
    return raw, config, {'pressure_response_fixed': config}


def run_experiment(h5, root, design_path):
    design, config, configs = load_design(design_path)
    runtime = verify_runtime_snapshot(Path(__file__).resolve().parents[1])
    if runtime is None:
        raise ValueError('pressure-response study requires a private runtime snapshot')
    inputs = read_verified_manifest(Path(h5).resolve().parent / 'snapshot.json')
    if inputs.get('training_only') is not True or inputs['last_loaded_stage_end'][:10] != '2025-06-30':
        raise ValueError('pressure-response study requires training-bounded input inventory')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    write_artifact(root / 'experiment.json', {'design': design, 'config': asdict(config),
        'runtime_sha256': runtime['sha256'], 'inputs_sha256': inputs['sha256'],
        'registration': 'hypothesis from previously observed training failures; frozen before new candidate labels',
        'automatic_export_or_admission': False, 'uses_2026': False,
        'validation_outcomes_loaded': False}, immutable=True)
    try:
        calibration = calibrate_state_risk(config)
        write_artifact(root / 'state_risk_calibration.json', calibration, immutable=True)
        if calibration['status'] != 'passed':
            raise ValueError('state calibration failed; no candidate labels loaded')
        path = run_baseline_protocol(h5, root / 'training', config,
            first_outer=config.research_stage_plan.independent_start,
            last_outer=config.research_stage_plan.independent_end,
            diagnostic_repeats=0, search_configs=configs, record_training_telemetry=True,
            stop_after_training=True, total_backtest_limit=design['total_backtest_limit'])
        summary = read_verified_manifest(path)
        if summary['status'] != 'training_complete' or summary['validation_outcomes_loaded'] is not False:
            raise ValueError('pressure-response study crossed training boundary')
        observed = read_verified_manifest(root / 'training/controls_01/observed_pressure_response_fixed.json')
        rows = {name: {'expression_id': expression_hash(tree),
            'diagnostics': observed['fitness'].get(expression_hash(tree)),
            'positive_mechanism_direction': observed['fitness'].get(expression_hash(tree), {}).get('direction') == 1}
            for name, tree in research_bank().items()}
        write_artifact(root / 'summary.json', {'status': 'training_complete', 'rows': rows,
            'budget': observed['research']['backtest_budget'], 'training_summary_sha256': summary['sha256'],
            'mechanism_evidence': {'status': 'UNAVAILABLE',
                'reason': 'This entry point reports fixed-bank quality/robustness controls, not a paired predictive mechanism test.'},
            'independent_new_alpha_certified': False, 'automatic_export_or_admission': False,
            'validation_outcomes_loaded': False, 'uses_2026': False}, immutable=True)
    except Exception as exc:
        write_artifact(root / 'failure.json', {'error_type': type(exc).__name__, 'error': str(exc)}, immutable=True)
        raise
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', required=True)
    parser.add_argument('--check-design', action='store_true')
    parser.add_argument('--h5')
    parser.add_argument('--run-dir')
    args = parser.parse_args()
    if args.check_design:
        _, config, _ = load_design(args.design)
        print(f'Valid five-member bank, seed {config.seed}; no market data loaded.')
    else:
        if args.h5 is None or args.run_dir is None:
            parser.error('--h5 and --run-dir are required for a training run')
        print(run_experiment(args.h5, args.run_dir, args.design), flush=True)


if __name__ == '__main__':
    main()
