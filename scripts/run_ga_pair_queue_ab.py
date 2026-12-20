"""Run a frozen training-only comparison of the two audited pair queues."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Genetic_Algorithm.artifacts import _manifest_payload, read_verified_manifest, write_artifact
from Genetic_Algorithm.baselines import fixed_baselines
from Genetic_Algorithm.cli import _tree
from Genetic_Algorithm.daily_intraday.expression import expression_hash
from Genetic_Algorithm.preparation_reuse_experiment import digest, experiment_config, value_digest, verify_inputs
from Genetic_Algorithm.runtime_snapshot import _inventory, create_runtime_snapshot, verify_runtime_snapshot

ARMS = ('original', 'ordered', 'random')
PREPARATION_CAP = 384
SEARCH_CAP = 128


class ScopeViolation(BaseException):
    """A budget or provenance violation must stop the whole comparison."""


def arm_config(config, arm):
    if arm == 'random':
        # The existing random-control protocol has no GA-only scheduling or breeding.
        return replace(config, search_strategy='random', route_aware_parent_budget=False,
                       scheduled_discovery_continuation=False, pair_discovery_budget_fraction=0.,
                       research_cycle_budget_fraction=0.)
    return config


def load_queues(directory, config):
    from Genetic_Algorithm.evolution import pair_discovery_templates
    expected = tuple(pair_discovery_templates(config))
    expected_ids = [expression_hash(tree) for tree in expected]
    fixed_ids = [expression_hash(tree) for tree in fixed_baselines(config)]
    result = {}
    documents = {}
    for arm in ARMS[:2]:
        document = read_verified_manifest(directory / f'{arm}_queue.json')
        trees = tuple(_tree(row['ast']) for row in document['queue'])
        ids = [expression_hash(tree) for tree in trees]
        if (document['fixed_baseline_ids'] != fixed_ids or ids != [row['expression_id'] for row in document['queue']]
                or len(ids) != len(expected_ids) or set(ids) != set(expected_ids)
                or (arm == 'original' and ids != expected_ids)):
            raise ValueError(f'{arm} queue differs from the frozen grammar or baseline bank')
        result[arm] = trees
        documents[arm] = document['queue']
    expected_rows = sorted(documents['original'], key=lambda row: (
        (0, -row['coverage'], row['max_overlap'], row['original_index']) if row['comparable']
        else (1, 0, 0, row['original_index'])))
    if documents['ordered'] != expected_rows:
        raise ValueError('ordered queue cannot be reproduced from the audited rows')
    return result, fixed_ids


def prepare(output, audit_path, preflight_path):
    config = experiment_config(ROOT)
    if config.search_backtest_budget != SEARCH_CAP:
        raise ValueError('expected a 128-call search configuration')
    preflight = read_verified_manifest(preflight_path)
    audit = read_verified_manifest(audit_path / 'design.json')
    summary = read_verified_manifest(audit_path / 'summary.json')
    previous_runtime = verify_runtime_snapshot(preflight['runtime'])
    if (summary['status'] != 'zero_label_audit_complete' or summary['market_label_queries'] or summary['physical_backtests']
            or summary['factor_max_abs_diff'] > 1e-12 or summary['weight_max_abs_diff'] > 1e-12
            or audit['preflight_sha256'] != preflight['sha256'] or audit['input_sha256'] != preflight['snapshot_sha256']
            or audit['runtime_sha256'] != previous_runtime['sha256'] or _inventory(ROOT) != previous_runtime['files']
            or read_verified_manifest(Path(preflight['runtime']) / 'launch_config.json') != _manifest_payload(asdict(config))):
        raise ValueError('preflight, audit and current business runtime must agree')
    verify_inputs(preflight['inputs'], preflight['snapshot_sha256'])
    queues, fixed_ids = load_queues(audit_path, config)
    if (audit['queue_ids'] != [expression_hash(tree) for tree in queues['original']]
            or audit['fixed_baseline_ids'] != fixed_ids or queues['original'] == queues['ordered']):
        raise ValueError('audit does not establish two distinct orders of the frozen queue')
    output.mkdir(parents=True, exist_ok=False)
    files = ('original_queue.json', 'ordered_queue.json')
    for name in files:
        target = output / name
        shutil.copyfile(audit_path / name, target)
        target.chmod(0o444)
    cfgs = {arm: arm_config(config, arm) for arm in ARMS}
    write_artifact(output / 'design.json', {
        'kind': 'ga_pair_queue_ab_v1', 'output': str(output), 'arms': list(ARMS),
        'seed': config.seed, 'configs': {name: _manifest_payload(asdict(cfg)) for name, cfg in cfgs.items()},
        'input_preflight_sha256': preflight['sha256'], 'queue_audit_sha256': audit['sha256'],
        'queue_audit_summary_sha256': summary['sha256'], 'inputs': preflight['inputs'],
        'input_sha256': preflight['snapshot_sha256'], 'feature_fingerprint': preflight['feature_fingerprint'],
        'accounting_fingerprint': preflight['accounting_fingerprint'],
        'queue_hashes': {name: digest(output / name) for name in files}, 'fixed_baselines': fixed_ids,
        'driver_sha256': digest(__file__), 'preparation_cap_per_arm': PREPARATION_CAP,
        'search_cap_per_arm': SEARCH_CAP, 'aggregate_cap': len(ARMS) * (PREPARATION_CAP + SEARCH_CAP),
        'pair_base_cap_per_ga_arm': int(SEARCH_CAP * config.pair_discovery_budget_fraction),
        'preparation_policy': 'independent cold preparation per arm with separate physical accounting',
        'primary': 'distinct positive absolute quality independent behavior accounts per 100 search calls',
        'scope': 'historical training only, no screen, final, or 2026 evidence',
    }, immutable=True)
    runtime = create_runtime_snapshot(ROOT, output / 'runtime', output / 'design.json')
    driver = runtime / 'scripts' / Path(__file__).name
    driver.parent.mkdir()
    shutil.copyfile(__file__, driver)
    driver.chmod(0o444)
    if verify_runtime_snapshot(runtime)['files'] != previous_runtime['files'] or digest(driver) != digest(__file__):
        raise ValueError('private runtime copy differs')


def summarize(observed, fixed_ids, events):
    budget = observed['research']['backtest_budget']
    counts = Counter((row['phase'], row['event']) for row in events
                     if row['event'] in {'call_start', 'call_end', 'budget_charge'})
    for phase, calls in [('preparation', budget['preparation_used']), ('search', budget['used'])]:
        if any(counts[phase, kind] != calls for kind in ('call_start', 'call_end', 'budget_charge')):
            raise ValueError(f'{phase} physical accounting mismatch')
    if (budget['actual_calls'] != budget['preparation_used'] + budget['used']
            or budget['actual_calls'] != budget['telemetry']['physical_calls_started']
            or not budget['telemetry']['complete'] or budget['telemetry']['write_failures']):
        raise ValueError('training telemetry did not close')
    new = {key: row for key, row in observed['fitness'].items() if key not in fixed_ids}
    positive = [row for row in new.values() if isinstance(row.get('absolute_quality'), (float, int))
                and math.isfinite(row['absolute_quality']) and row['absolute_quality'] > 0]
    independent = [row for row in positive if row.get('qualification', {}).get('route') == 'independent']
    identities = {row.get('behavior_account_id') for row in independent} - {None, ''}
    certified = {row['expression_id'] for row in observed['candidates']} - fixed_ids
    return {
        'budget': budget, 'new_expressions': len(new), 'positive_quality_expressions': len(positive),
        'positive_independent_expressions': len(independent), 'positive_independent_behavior_accounts': len(identities),
        'positive_independent_missing_identity': sum(not row.get('behavior_account_id') for row in independent),
        'positive_independent_per_100_search_calls': 100 * len(identities) / budget['used'] if budget['used'] else None,
        'new_certified': len(certified), 'new_pending': len({row['expression_id'] for row in observed['pending_candidates']} - fixed_ids),
        'new_distinct_position_ids': len({row.get('position_membership_id') for row in new.values()} - {None, ''}),
        'pair_discovery': observed['research'].get('pair_discovery'),
        'stop_reason': observed['research'].get('search_strategy', {}).get('stop_reason'),
    }


def worker(output, arm):
    from Genetic_Algorithm import baseline_protocol, evolution, search_budget
    from Genetic_Algorithm.temporal import calibrate_state_risk

    design = read_verified_manifest(output / 'design.json')
    runtime = verify_runtime_snapshot(ROOT)
    base = experiment_config(ROOT)
    config = arm_config(base, arm)
    if (runtime['config_sha256'] != digest(output / 'design.json') or digest(__file__) != design['driver_sha256']
            or design['configs'][arm] != _manifest_payload(asdict(config))):
        raise ValueError('worker runtime or configuration changed')
    for name, expected in design['queue_hashes'].items():
        if digest(output / name) != expected:
            raise ValueError('frozen queue changed')
    verify_inputs(design['inputs'], design['input_sha256'])
    queues, fixed_ids = load_queues(output, base)
    if fixed_ids != design['fixed_baselines']:
        raise ValueError('frozen fixed baseline identity changed')
    folder = output / arm
    stage = config.research_stage_plan.training_stage
    real_search, real_templates = baseline_protocol.search, evolution.pair_discovery_templates
    real_physical = search_budget.run_accounted_backtest
    checkpoints = []

    def physical(data, function, *args, **kwargs):
        budget = search_budget.current_budget()
        if (budget is None or budget.data is not data or data.stage != stage or not budget.separate_preparation
                or budget.limit != SEARCH_CAP or budget.total_limit != PREPARATION_CAP + SEARCH_CAP):
            raise ScopeViolation('physical call outside frozen training scope')
        if budget.preparing and budget.preparation_used >= PREPARATION_CAP:
            raise ScopeViolation('preparation exceeded the predeclared cap')
        if not budget.preparing and (not checkpoints or budget.used > SEARCH_CAP):
            raise ScopeViolation('search scope or cap mismatch')
        try:
            return real_physical(data, function, *args, **kwargs)
        finally:
            write_artifact(folder / 'physical_progress.json', {'preparation_calls': budget.preparation_used,
                'search_calls': budget.used, 'phase': 'preparation' if budget.preparing else 'search'})

    def observed_search(data, cfg, *, progress_callback):
        if data.stage != stage or data.fingerprint != design['feature_fingerprint'] or data.audit['accounting_fingerprint'] != design['accounting_fingerprint']:
            raise ScopeViolation('training panel differs from the input preflight')

        def progress(log):
            if log.get('phase') == 'fixed_baselines':
                budget = search_budget.current_budget()
                if budget is None or budget.used or not data.baseline_evidence.get('ready'):
                    raise ScopeViolation('fixed baseline preparation checkpoint is incomplete')
                evidence = value_digest({'baseline_evidence': data.baseline_evidence, 'fitness': data.fitness_diagnostics,
                    'selection': data.selection_evidence,
                    'reference': [record for bank in data.reference_evidence.values() for record in bank]}, economic=True)
                if arm == 'ordered':
                    control = read_verified_manifest(output / 'original/preparation.json')
                    if control['economic_digest'] != evidence:
                        raise ScopeViolation('GA arms differ before search')
                checkpoint = {'economic_digest': evidence, 'budget': budget.report()}
                write_artifact(folder / 'preparation.json', checkpoint, immutable=True)
                checkpoints.append(checkpoint)
            progress_callback(log)

        return real_search(data, cfg, progress_callback=progress)

    try:
        calibration = calibrate_state_risk(base)
        write_artifact(folder / 'state_risk_calibration.json', calibration, immutable=True)
        if calibration['status'] != 'passed':
            raise ValueError('state-risk calibration failed')
        if arm in queues:
            evolution.pair_discovery_templates = lambda _: queues[arm]
        baseline_protocol.search = observed_search
        search_budget.run_accounted_backtest = physical
        baseline_protocol.run_baseline_protocol(
            Path(design['inputs']) / 'crypto_quant.h5', folder / 'training', config,
            first_outer=config.research_stage_plan.independent_start, last_outer=config.research_stage_plan.independent_end,
            search_configs={arm: config}, diagnostic_repeats=0, record_training_telemetry=True,
            stop_after_training=True, total_backtest_limit=PREPARATION_CAP + SEARCH_CAP)
        path = folder / 'training/controls_01' / f'observed_{arm}.json'
        observed = read_verified_manifest(path)
        events = [json.loads(line) for line in path.with_suffix('.telemetry.jsonl').read_text().splitlines()]
        result = summarize(observed, set(fixed_ids), events)
        if (len(checkpoints) != 1 or result['budget']['preparation_used'] > PREPARATION_CAP
                or result['budget']['used'] > SEARCH_CAP):
            raise ValueError('arm exceeded frozen scope or missed preparation checkpoint')
        pair = result['pair_discovery'] or {}
        if pair.get('actual_base_account_calls', 0) > design['pair_base_cap_per_ga_arm']:
            raise ValueError('pair sub-budget did not reconcile')
        proposals = pair.get('proposal_expression_ids', [])
        if arm in queues:
            positions = {expression_hash(tree): i for i, tree in enumerate(queues[arm])}
            indices = [positions[identifier] for identifier in proposals]
            if indices != sorted(set(indices)):
                raise ValueError('actual proposals did not follow the frozen order')
        elif proposals:
            raise ValueError('random control submitted GA pair proposals')
        verify_inputs(design['inputs'], design['input_sha256'])
        verify_runtime_snapshot(ROOT)
        write_artifact(folder / 'result.json', {'arm': arm, 'status': 'verified', **result}, immutable=True)
    finally:
        evolution.pair_discovery_templates = real_templates
        baseline_protocol.search = real_search
        search_budget.run_accounted_backtest = real_physical


def execute(output, session):
    design = read_verified_manifest(output / 'design.json')
    if design['driver_sha256'] != digest(__file__):
        raise ValueError('execution driver changed')
    now = datetime.now(timezone.utc).isoformat()
    write_artifact(output / 'started.json', {'at': now, 'tmux_session': session}, immutable=True)
    runtime = output / 'runtime'
    env = {**os.environ, 'PYTHONPATH': str(runtime), 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}

    def status(state, arm, **extra):
        pointer = Path('/tmp/ga_current_training_latest.json')
        payload = {'kind': design['kind'], 'status': state, 'run_dir': str(output), 'tmux_session': session,
                   'started_at': now, 'active_arm': arm, 'search_cap_per_arm': SEARCH_CAP,
                   'preparation_cap_per_arm': PREPARATION_CAP,
                   'progress': str(output / arm / 'training/progress.json'),
                   'physical_progress': str(output / arm / 'physical_progress.json'), **extra}
        write_artifact(output / 'progress.json', payload)
        write_artifact(pointer, payload)

    results = {}
    try:
        for arm in ARMS:
            folder = output / arm
            folder.mkdir(exist_ok=False)
            status('running', arm)
            command = [sys.executable, '-Bu', str(runtime / 'scripts' / Path(__file__).name), 'worker',
                       str(output), '--arm', arm]
            with (folder / 'console.log').open('x') as log:
                completed = subprocess.run(command, cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT)
            write_artifact(folder / 'exit.json', {'exit_code': completed.returncode}, immutable=True)
            if completed.returncode:
                raise RuntimeError(f'{arm} arm failed, see {folder / "console.log"}')
            results[arm] = read_verified_manifest(folder / 'result.json')
        prep = sum(result['budget']['preparation_used'] for result in results.values())
        search = sum(result['budget']['used'] for result in results.values())
        if prep + search > design['aggregate_cap']:
            raise ValueError('aggregate physical cap exceeded')
        write_artifact(output / 'completion.json', {'status': 'complete_verified', 'arms': results,
            'preparation_calls': prep, 'search_calls': search, 'stop_after_training': True}, immutable=True)
        status('training_complete_verified', arm, preparation_calls=prep, search_calls=search, exit_code=0)
    except BaseException as error:
        write_artifact(output / 'failure.json', {'active_arm': arm, 'error': str(error)}, immutable=True)
        status('failed', arm, exit_code=1, error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'execute', 'worker'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--preflight', type=Path)
    parser.add_argument('--session')
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.action == 'prepare' and args.audit and args.preflight:
        prepare(args.output.resolve(), args.audit.resolve(), args.preflight.resolve())
    elif args.action == 'execute' and args.session:
        execute(args.output.resolve(), args.session)
    elif args.action == 'worker' and args.arm:
        worker(args.output.resolve(), args.arm)
    else:
        parser.error('action is missing its required arguments')


if __name__ == '__main__':
    main()
