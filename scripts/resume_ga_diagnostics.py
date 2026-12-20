"""Resume post-search evaluation from a verified empty frozen candidate bank.

Runs the original frozen quarterly evaluator. Never calls a search function or
changes the frozen runtime; nonempty candidate banks require a richer checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path


def require_empty_search(record, fingerprint):
    if record['fingerprint'] != fingerprint or record['candidates']:
        raise ValueError('recovery requires the original fingerprint and an empty committed search')


def require_legacy_calendar(base):
    if getattr(base, 'research_stage_plan', None) is not None:
        raise ValueError('explicit-calendar recovery is not supported by the legacy quarterly resume path')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--recovery-dir')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    if not args.verify_only:
        import fcntl
        recovery_lock = (root / '.resume.lock').open('a+')
        try:
            fcntl.flock(recovery_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another recovery is already running for this experiment') from exc
    runtime_root = Path(str(root) + '.runtime')
    h5 = Path(str(root) + '.inputs') / 'crypto_quant.h5'
    if any(name == 'Genetic_Algorithm' or name.startswith('Genetic_Algorithm.') for name in sys.modules):
        raise ValueError('recovery must start in a fresh interpreter')
    sys.path.insert(0, str(runtime_root))

    from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
    from Genetic_Algorithm.runtime_snapshot import verify_runtime_snapshot
    from Genetic_Algorithm.diagnostic_experiment import load_design, comparison_configs, summarize_market
    from Genetic_Algorithm.evolution import SearchResult
    from Genetic_Algorithm.walk_forward import (fold_schedule, chronological_training_stages,
        _chronological_runtime_hashes, _chronological_source_snapshot, run_chronological_walk_forward)
    from Genetic_Algorithm.incremental import reference_library_snapshot

    runtime = verify_runtime_snapshot(runtime_root)
    original = read_verified_manifest(root / 'experiment.json')
    market = root / 'market'
    experiment = read_verified_manifest(market / 'experiment.json')
    inputs = read_verified_manifest(h5.parent / 'snapshot.json')
    commitment_path = market / 'gates_commitment.json'
    commitment = read_verified_manifest(commitment_path)
    design, base = load_design(runtime_root / 'launch_config.json')
    require_legacy_calendar(base)
    configs = comparison_configs(base, design)
    folds = fold_schedule(design['first_outer'], design['last_outer'])
    if (original['uses_2026'] or experiment['uses_2026'] or commitment['uses_2026']
            or original['runtime_sha256'] != runtime['sha256']
            or original['inputs_sha256'] != inputs['sha256']
            or experiment['runtime_snapshot_sha256'] != runtime['sha256']
            or experiment['input_snapshot_sha256'] != inputs['sha256']
            or commitment['plan_sha256'] != experiment['sha256']
            or json.loads(json.dumps({a: asdict(c) for a, c in configs.items()})) != experiment['arms']):
        raise ValueError('frozen configuration, runtime, inputs or evidence commitment differs')
    if any(stage.end.year >= 2026 for fold in folds for stage in fold):
        raise ValueError('recovery cannot access 2026')
    if read_verified_manifest(root / 'state_risk_calibration.json')['status'] != 'passed':
        raise ValueError('the precommitted training-state calibration did not pass')
    read_verified_manifest(root / 'training_coverage_plan.json')
    synthetic = json.loads((root / 'synthetic_summary.json').read_text())
    expected_synthetic = len(design['synthetic']['seeds']) * len(design['synthetic']['strengths'])
    if len(synthetic['controls']) != expected_synthetic:
        raise ValueError('synthetic controls are incomplete')
    for control in synthetic['controls']:
        actual = read_verified_manifest(root / 'synthetic' / control['control'] / 'summary.json')
        actual.pop('sha256')
        if actual != control:
            raise ValueError('synthetic summary differs from its frozen control result')
    for record in inputs['files']:
        path = h5.parent / record['path']
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']:
                raise ValueError('frozen input bytes changed: ' + record['path'])
    expected_searches = {market / f'controls_{number:02d}' / f'observed_{arm}.json'
                         for number in range(1, len(folds) + 1) for arm in configs}
    if set(market.glob('controls_*/observed_*.json')) != expected_searches:
        raise ValueError('missing or additional search checkpoints')
    cached, source_hashes, gate_hashes = {}, {}, {}
    for number, (original_train, _, _) in enumerate(folds, 1):
        train, promotion = chronological_training_stages(original_train, base)
        folder = market / f'controls_{number:02d}'
        bank_path, gate_path = folder / 'candidate_bank.json', folder / 'independent_gate.json'
        bank = read_verified_manifest(bank_path)
        gate = read_verified_manifest(gate_path)
        if (bank['entries'] or gate['records'] or gate['status'] != 'complete'
                or bank['plan_sha256'] != experiment['sha256']
                or commitment['banks'].get(str(bank_path)) != bank['sha256']
                or commitment['gates'].get(str(gate_path)) != gate['sha256']
                or gate['bank_sha256'] != bank['sha256']):
            raise ValueError('only verified empty committed candidate banks can resume')
        gate_hashes.update({str(bank_path): bank['sha256'], str(gate_path): gate['sha256']})
        for arm in configs:
            path = folder / f'observed_{arm}.json'
            record = read_verified_manifest(path)
            require_empty_search(record, bank['training_fingerprint'])
            source_hashes[str(path)] = record['sha256']
            cached[str(train.start.date()), arm] = (record['fingerprint'], SearchResult(
                (), tuple(record['generations']), record['evaluations'],
                fitness_diagnostics=record['fitness'], research_diagnostics=record['research']))
    calibration_path = market / 'evidence_calibration.json'
    if read_verified_manifest(calibration_path)['sha256'] != commitment['calibration_sha256']:
        raise ValueError('independent calibration commitment differs')

    def guard():
        if (verify_runtime_snapshot(runtime_root)['sha256'] != runtime['sha256']
                or _chronological_runtime_hashes() != experiment['runtime_hashes']
                or _chronological_source_snapshot(h5, base, folds) != experiment['source_stats']
                or reference_library_snapshot(base) != experiment['reference_library']
                or read_verified_manifest(commitment_path)['sha256'] != commitment['sha256']
                or read_verified_manifest(market / 'experiment.json')['sha256'] != experiment['sha256']
                or read_verified_manifest(root / 'experiment.json')['sha256'] != original['sha256']):
            raise ValueError('original frozen experiment changed during recovery')
        for path, expected in gate_hashes.items():
            if read_verified_manifest(path)['sha256'] != expected:
                raise ValueError('frozen bank or gate changed during recovery')

    def checked_summary(path, arm):
        summary = read_verified_manifest(path)
        arm_plan = read_verified_manifest(path.parent / 'experiment.json')
        if (summary['status'] != 'complete' or summary['experiment_sha256'] != arm_plan['sha256']
                or arm_plan['config'] != experiment['arms'][arm]
                or arm_plan['research_commitment_sha256'] != commitment['sha256']
                or arm_plan['runtime_snapshot_sha256'] != runtime['sha256']
                or arm_plan['input_snapshot_sha256'] != inputs['sha256']
                or arm_plan['source_stats'] != experiment['source_stats']
                or summary['uses_2026'] or len(summary['folds']) != len(folds)
                or summary['passed'] or summary['all_costs_portfolio']['total_return'] != 0):
            raise ValueError('completed quarterly arm differs from original commitments')
        for number, outcome in enumerate(summary['folds'], 1):
            folder = path.parent / f'fold_{number:02d}'
            frozen = read_verified_manifest(folder / 'frozen.json')
            tested = read_verified_manifest(folder / 'test.json')
            if (outcome['manifest_sha256'] != frozen['sha256'] or frozen['candidates']
                    or tested['manifest_sha256'] != frozen['sha256'] or tested['candidates']
                    or any(outcome[k] for k in ('shortlist_count', 'promotion_count', 'selected_count'))):
                raise ValueError('completed empty-bank arm has inconsistent fold commitments')
        return summary

    guard()
    completed = {}
    for arm in configs:
        paths = [market / ('arm_' + arm) / 'summary.json']
        for recovery in sorted(root.glob('recovery_*')):
            path = recovery / ('arm_' + arm) / 'summary.json'
            if path.exists():
                prior = read_verified_manifest(recovery / 'resume_plan.json')
                if (prior['original_experiment_sha256'] != original['sha256']
                        or prior['market_experiment_sha256'] != experiment['sha256']
                        or prior['search_artifacts'] != source_hashes):
                    raise ValueError('prior recovery belongs to a different experiment')
                paths.append(path)
        for path in paths:
            if path.exists():
                checked_summary(path, arm)
                completed[arm] = path
                break
    info = {'verified': True, 'searches_preserved': len(source_hashes), 'synthetic_controls_preserved': expected_synthetic,
            'completed_quarterly_arms': len(completed), 'remaining_quarterly_arms': len(configs) - len(completed),
            'runtime_sha256': runtime['sha256'], 'inputs_sha256': inputs['sha256'],
            'original_experiment_sha256': original['sha256'], 'market_experiment_sha256': experiment['sha256'],
            'uses_2026': False, 'searches_to_execute': 0}
    if args.verify_only:
        print(json.dumps(info, indent=2), flush=True)
        return
    if (root / 'summary.json').exists():
        raise ValueError('final summary already exists; inspect before another recovery')
    recovery = Path(args.recovery_dir).resolve() if args.recovery_dir else root / (
        'recovery_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    if recovery.parent != root or not recovery.name.startswith('recovery_'):
        raise ValueError('recovery output must be a new recovery_* directory inside the original run')
    recovery.mkdir(exist_ok=False)
    plan_path = write_artifact(recovery / 'resume_plan.json', {
        **info, 'kind': 'verified_empty_bank_post_search_recovery',
        'search_artifacts': source_hashes, 'gates_commitment_sha256': commitment['sha256'],
        'completed_arm_summaries': {a: str(p) for a, p in completed.items()},
        'driver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'started_utc': datetime.now(timezone.utc).isoformat(), 'new_search_backtests': 0}, immutable=True)
    (root / 'status.txt').write_text('running\n')
    (market / 'status.txt').write_text('running\n')
    (recovery / 'status.txt').write_text('running\n')

    def final_artifact(path, payload):
        if path.exists():
            existing = read_verified_manifest(path)
            existing.pop('sha256')
            existing.pop('recovery_plan', None)
            expected = {k: v for k, v in payload.items() if k != 'recovery_plan'}
            if existing != json.loads(json.dumps(expected)):
                raise ValueError('existing final artifact differs from verified recovered results')
            return path
        return write_artifact(path, payload, immutable=True)

    def progress(phase, arm=None):
        write_artifact(root / 'progress.json', {
            'phase': 'market_comparison', 'completed_synthetic_searches': expected_synthetic,
            'total_synthetic_searches': expected_synthetic, 'plan_sha256': original['sha256'],
            'market_progress': str(market / 'progress.json'), 'resuming': True})
        write_artifact(market / 'progress.json', {
            'phase': phase, 'arm': arm, 'finished_searches': len(source_hashes),
            'total_searches': len(source_hashes), 'finished_quarterly_arms': len(completed),
            'total_quarterly_arms': len(configs), 'plan_sha256': experiment['sha256'],
            'recovery_plan': str(plan_path)})

    def no_new_search(*a, **k):
        raise AssertionError('a search call during post-search recovery is forbidden')
    import Genetic_Algorithm.evolution as evolution
    import Genetic_Algorithm.walk_forward as walk_forward
    evolution.search = no_new_search
    walk_forward.search = no_new_search
    try:
        for arm, cfg in configs.items():
            if arm in completed:
                print('reuse completed quarterly arm:', arm, flush=True)
                continue
            guard()
            progress('quarterly_evaluation:' + arm, arm)
            print('resume quarterly arm:', arm, flush=True)
            def retrieve(data, requested, arm=arm):
                guard()
                fingerprint, result = cached[str(data.stage.start.date()), arm]
                if requested != configs[arm] or data.fingerprint != fingerprint:
                    raise ValueError('training checkpoint differs from frozen search inputs')
                return result
            def assess(*a, **k):
                raise ValueError('unexpected nonempty candidate in empty-bank recovery')
            result = run_chronological_walk_forward(h5, recovery / ('arm_' + arm), cfg,
                first_test_start=design['first_outer'], last_test_end=design['last_outer'],
                search_runner=retrieve, promotion_assessor=assess, research_commitment=commitment_path)
            checked_summary(Path(result['artifact']), arm)
            completed[arm] = Path(result['artifact'])
            progress('quarterly_arm_complete:' + arm, arm)
        guard()
        for path, expected in source_hashes.items():
            if read_verified_manifest(path)['sha256'] != expected:
                raise ValueError('preserved search record changed during recovery')
        summaries = {a: checked_summary(completed[a], a) for a in configs}
        final_artifact(market / 'summary.json', {
            'status': 'complete', 'uses_2026': False, 'kind': experiment['kind'],
            'unseen_claim_permitted': False, 'smoke_only': experiment['smoke_only'],
            'plan_sha256': experiment['sha256'],
            'arms': {a: {'summary': str(completed[a]), 'passed': s['passed'],
                'all_costs_portfolio': s['all_costs_portfolio'],
                'folds': [{k: f[k] for k in ('shortlist_count', 'promotion_count', 'selected_count')}
                          for f in s['folds']]} for a, s in summaries.items()},
            'gate_files': list(commitment['gates']), 'calibration': str(calibration_path),
            'past_displacement_is_diagnostic_only': True, 'recovery_plan': str(plan_path)})
        report = summarize_market(market)
        final_artifact(root / 'market_comparison.json', report)
        final_artifact(root / 'summary.json', {
            'status': 'complete', 'experiment_sha256': original['sha256'],
            'market_summary': str(market / 'summary.json'), 'comparison': report,
            'synthetic_summary': str(root / 'synthetic_summary.json'), 'uses_2026': False,
            'unseen_claim_permitted': False, 'coverage_policy': base.state_coverage_policy,
            'configuration_changed_from_results': False, 'recovery_plan': str(plan_path)})
        progress('complete')
        write_artifact(root / 'progress.json', {
            'phase': 'complete', 'completed_synthetic_searches': expected_synthetic,
            'total_synthetic_searches': expected_synthetic, 'market_progress': str(market / 'progress.json'),
            'plan_sha256': original['sha256'], 'recovery_plan': str(plan_path)})
        for path in (root / 'status.txt', market / 'status.txt', recovery / 'status.txt'):
            path.write_text('complete\n')
        print('recovery complete:', root, flush=True)
    except Exception as exc:
        write_artifact(recovery / 'failure.json', {'error': str(exc), 'type': type(exc).__name__,
            'completed_quarterly_arms': len(completed)}, immutable=True)
        (recovery / 'status.txt').write_text('failed\n')
        (root / 'status.txt').write_text('failed\n')
        (market / 'status.txt').write_text('failed\n')
        raise


if __name__ == '__main__':
    main()
