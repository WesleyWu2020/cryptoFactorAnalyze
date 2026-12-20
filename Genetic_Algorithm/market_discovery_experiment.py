"""Precommitted market pilot after the frozen synthetic provenance/cost audit."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json

from .artifacts import read_verified_manifest, write_artifact
from .config import load_config, explicit_research_stage_plan
from .baseline_protocol import _comparison_configs, run_baseline_protocol
from .diagnostic_experiment import summarize_market, training_coverage_plan
from .walk_forward import configured_research_folds


def load_design(path):
    design = json.loads(Path(path).read_text())
    required = {'kind', 'base_config', 'base_config_sha256', 'seeds', 'backtest_budget', 'base_evaluation_safety_cap', 'generations',
                'first_outer', 'last_outer', 'methods', 'source_audit', 'source_audit_sha256', 'engine_hashes'}
    if set(design) != required or design['kind'] not in {'cold_start_market_pilot_v1', 'parent_budget_market_pilot_v1'}:
        raise ValueError('invalid frozen market pilot design')
    parent_ablation = design['kind'] == 'parent_budget_market_pilot_v1'
    for name in ['base_config', 'source_audit']:
        if not isinstance(design[name], str) or Path(design[name]).name != design[name]:
            raise ValueError('pilot resources must be bundled filenames')
    root = Path(__file__).resolve().parents[1]
    if hashlib.sha256((root / 'Genetic_Algorithm/configs' / design['base_config']).read_bytes()).hexdigest() != design['base_config_sha256']:
        raise ValueError('validated base configuration changed')
    audit = read_verified_manifest(root / 'Genetic_Algorithm/configs' / design['source_audit'])
    if (audit['sha256'] != design['source_audit_sha256']
            or audit.get('uses_2026') is not False or audit.get('search_engine_modified') is not False):
        raise ValueError('prior audit commitment differs')
    if parent_ablation:
        if audit.get('kind') != 'frozen_market_failure_audit_v1' or len(audit.get('rows', [])) != 10:
            raise ValueError('parent-budget ablation requires the complete market failure audit')
    elif not audit.get('all_controls_reported'):
        raise ValueError('prior synthetic audit is incomplete')
    engines = design['engine_hashes']
    if not isinstance(engines, dict) or 'Genetic_Algorithm/evolution.py' not in engines:
        raise ValueError('pilot requires the validated search engine commitment')
    for relative, digest in engines.items():
        file = (root / relative).resolve()
        if not file.is_relative_to(root / 'Genetic_Algorithm') or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('search engine changed since the synthetic experiment')
    seeds = design['seeds']
    if (not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError('pilot requires three frozen unique seeds')
    expected_methods = (['random', 'genetic_parent_legacy', 'genetic_parent_strict'] if parent_ablation else
                        ['random', 'genetic_continuation', 'genetic_pairs'])
    if design['methods'] != expected_methods:
        raise ValueError('pilot must keep all three comparison methods')
    if (type(design['backtest_budget']) is not int or design['backtest_budget'] != 512
            or type(design['base_evaluation_safety_cap']) is not int or design['base_evaluation_safety_cap'] != 4096
            or type(design['generations']) is not int or design['generations'] != 128):
        raise ValueError('pilot budgets and generation ceiling are frozen')
    base = replace(load_config(root / 'Genetic_Algorithm/configs' / design['base_config']),
        generations=design['generations'], search_space='mixed', intraday_sampling_probability=.5,
        search_backtest_budget=design['backtest_budget'], search_evaluation_budget=design['base_evaluation_safety_cap'])
    stages = explicit_research_stage_plan(base)
    if (not stages or base.hold_days != 3 or base.n_groups != 5 or base.reference_factor != 'GP_Factor'
            or base.return_correlation_limit != .6 or base.position_overlap_limit != .7
            or base.pair_discovery_budget_fraction != .2 or base.research_cycle_budget_fraction != .35
            or not base.scheduled_discovery_continuation or not base.symmetric_interaction_templates
            or base.feedback_batch_size != 1 or base.initial_trees or base.evaluate_candidate is not None):
        raise ValueError('pilot must preserve the validated grammar, gates and execution rules')
    if (asdict(stages) != {'calibration_start': '2024-04-01', 'calibration_end': '2024-06-30',
            'scoring_start': '2024-07-01', 'scoring_end': '2025-06-30',
            'screening_start': '2025-07-01', 'screening_end': '2025-09-30',
            'independent_start': '2025-10-01', 'independent_end': '2025-12-31'}
            or design['first_outer'] != '2025-10-01' or design['last_outer'] != '2025-12-31'):
        raise ValueError('pilot calendar is frozen; 2026 is excluded')
    configs = {'fixed_baselines': replace(base, search_strategy='baseline', seed=seeds[0],
        scheduled_discovery_continuation=False, pair_discovery_budget_fraction=0., research_cycle_budget_fraction=0.,
        route_aware_parent_budget=False)}
    for seed in seeds:
        for method in design['methods']:
            configs[f'{method}_s{seed}'] = replace(base, seed=seed,
                search_strategy='random' if method == 'random' else 'genetic',
                scheduled_discovery_continuation=method != 'random',
                research_cycle_budget_fraction=0. if method == 'random' else base.research_cycle_budget_fraction,
                pair_discovery_budget_fraction=base.pair_discovery_budget_fraction
                    if method in {'genetic_pairs', 'genetic_parent_legacy', 'genetic_parent_strict'} else 0.,
                route_aware_parent_budget=method == 'genetic_parent_strict')
    return design, base, _comparison_configs(base, configs), audit


def run_experiment(h5, root, design_path):
    from .runtime_snapshot import verify_runtime_snapshot
    from .temporal import calibrate_state_risk
    from .walk_forward import _chronological_source_snapshot
    design, base, configs, audit = load_design(design_path)
    runtime_root = Path(__file__).resolve().parents[1]
    runtime = verify_runtime_snapshot(runtime_root)
    if runtime is None:
        raise ValueError('market pilot requires an independent runtime snapshot')
    inputs = read_verified_manifest(Path(h5).resolve().parent / 'snapshot.json')
    folds = configured_research_folds(base, design['first_outer'], design['last_outer'])
    if inputs['snapshot_stats'] != _chronological_source_snapshot(h5, base, folds):
        raise ValueError('private market inputs differ from their commitment')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    plan = write_artifact(root / 'experiment.json', {'kind': design['kind'], 'design': design,
        'base_config': asdict(base), 'search_configurations': {k: asdict(c) for k, c in configs.items()},
        'source_audit_sha256': audit['sha256'], 'runtime_sha256': runtime['sha256'], 'inputs_sha256': inputs['sha256'],
        'market_searches': len(configs), 'synthetic_searches': 0,
        'active_search_call_ceiling': sum(c.search_backtest_budget for c in configs.values() if c.search_strategy != 'baseline'),
        'preparation_limit_per_task': 4096, 'preparation_accounts_shared_but_adaptive_state_separate': True,
        'parent_budget_ablation': design['kind'] == 'parent_budget_market_pilot_v1',
        'candidate_evidence': 'all methods and seeds frozen in one pooled Q4 hypothesis family, including Q3 failures',
        'uses_2026': False, 'unseen_claim_permitted': False, 'automatic_export_or_admission': False,
        'threshold_changes_after_results': False}, immutable=True)
    plan_hash = read_verified_manifest(plan)['sha256']

    def guard():
        if (verify_runtime_snapshot(runtime_root)['sha256'] != runtime['sha256']
                or read_verified_manifest(plan)['sha256'] != plan_hash
                or inputs['snapshot_stats'] != _chronological_source_snapshot(h5, base, folds)):
            raise ValueError('frozen market pilot changed')

    def progress(phase):
        write_artifact(root / 'progress.json', {'phase': phase, 'total_searches': len(configs),
            'market_progress': str(root / 'market/progress.json'), 'plan_sha256': plan_hash})

    (root / 'status.txt').write_text('running\n')
    try:
        progress('complete_state_coverage_preflight')
        coverage = training_coverage_plan(h5, base, folds)
        write_artifact(root / 'training_coverage_plan.json', coverage, immutable=True)
        guard()
        if not coverage['certification_feasible']:
            raise ValueError('market training state coverage insufficient; no search started')
        progress('state_risk_calibration')
        calibration = calibrate_state_risk(base)
        write_artifact(root / 'state_risk_calibration.json', calibration, immutable=True)
        if calibration['status'] != 'passed':
            raise ValueError('state risk calibration failed; no thresholds changed')
        guard()
        progress('market_comparison')
        market = run_baseline_protocol(h5, root / 'market', base,
            first_outer=design['first_outer'], last_outer=design['last_outer'], diagnostic_repeats=0, search_configs=configs)
        guard()
        comparison = summarize_market(root / 'market')
        write_artifact(root / 'market_comparison.json', comparison, immutable=True)
        write_artifact(root / 'summary.json', {'status': 'complete', 'experiment_sha256': plan_hash,
            'market_summary': str(market), 'comparison': comparison,
            'source_audit_sha256': audit['sha256'], 'uses_2026': False, 'unseen_claim_permitted': False,
            'automatic_export_or_admission': False, 'configuration_changed_from_results': False}, immutable=True)
        (root / 'status.txt').write_text('complete\n')
        progress('complete')
    except Exception as exc:
        (root / 'status.txt').write_text('failed\n')
        write_artifact(root / 'failure.json', {'error': str(exc), 'type': type(exc).__name__}, immutable=True)
        raise
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--design', required=True)
    args = parser.parse_args()
    print(run_experiment(args.h5, args.run_dir, args.design), flush=True)


if __name__ == '__main__':
    main()
