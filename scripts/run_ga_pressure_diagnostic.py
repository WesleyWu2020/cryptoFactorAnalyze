"""Prepare an immutable diagnostic; query labels only with --execute-label-query.

Preparation does not open market tables. A fresh worker uses only its private
runtime, frozen signal matrices and the original read-only training input.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_file(path, sha, *, private=False):
    path = Path(path)
    if digest(path) != sha or (private and (path.stat().st_nlink != 1 or path.stat().st_mode & 0o222)):
        raise ValueError('frozen file changed: ' + str(path))


def reserve_query(registry, design_sha, plan_sha, output):
    from Genetic_Algorithm.artifacts import write_artifact
    registry = Path(registry)
    registry.mkdir(parents=True, exist_ok=True)
    return write_artifact(registry / (design_sha + '.json'), {
        'kind': 'single_training_label_query_reservation', 'design_sha256': design_sha,
        'plan_sha256': plan_sha, 'output': str(output), 'at': datetime.now(timezone.utc).isoformat(),
        'training_label_queries_charged': 1, 'statistical_comparisons': 3,
        'physical_backtest_calls': 0, 'retry': 'forbidden; failures retain charge'}, immutable=True)


def prepare(design_path, verification_path, output):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
    from Genetic_Algorithm.pressure_diagnostic import validate_design, PANEL_NAMES, CONTRACT_SHA256
    from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot, verify_runtime_snapshot
    design_path, verification_path, output = [Path(p).resolve() for p in (design_path, verification_path, output)]
    design = read_verified_manifest(design_path)
    validate_design(design)
    if design['support_status'] != 'SUFFICIENT_FOR_PLANNED_DIAGNOSIS':
        raise ValueError('frozen support not sufficient')
    verification = read_verified_manifest(verification_path)
    required_sources = {'Genetic_Algorithm/pressure_diagnostic.py', 'Genetic_Algorithm/pressure_support.py',
                        'factor_common/research/evidence.py'}
    if (verification['status'] != 'passed' or not verification['legacy_incremental_output_exact'] or
            verification['contract_sha256'] != CONTRACT_SHA256 or
            not required_sources <= set(verification['source_hashes']) or verification['market_data_loaded']):
        raise ValueError('synthetic estimator verification required')
    for name, sha in verification['source_hashes'].items():
        check_file(root / name, sha)
    for name, sha in design['source_hashes'].items():
        check_file(root / name, sha)
    for name, sha in design['support_artifacts'].items():
        path = (design_path.parent / name).resolve()
        if path.parent != design_path.parent:
            raise ValueError('support path escapes frozen directory')
        check_file(path, sha)
    support_plan = read_verified_manifest(design_path.parent / 'pre_support_plan.json')
    inputs = Path(support_plan['origin'] + '.inputs')
    inventory = read_verified_manifest(inputs / 'snapshot.json')
    if inventory['sha256'] != design['inputs_sha256'] or not inventory['training_only'] or inventory['last_loaded_stage_end'][:10] != '2025-06-30':
        raise ValueError('training input commitment changed')
    h5row = next(row for row in inventory['files'] if row['path'] == 'crypto_quant.h5')
    check_file(inputs / h5row['path'], h5row['sha256'], private=True)
    output.mkdir(parents=True, exist_ok=False)
    try:
        runtime = Path(str(output) + '.runtime')
        create_runtime_snapshot(root, runtime, design_path)
        rm = verify_runtime_snapshot(runtime)
        files = {}
        for name in PANEL_NAMES:
            source = design_path.parent / (name + '.parquet')
            target = output / 'signals' / source.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o444)
            sha = design['support_artifacts'][source.name]
            check_file(target, sha, private=True)
            files[str(target.relative_to(output))] = sha
        for source, name in ((design_path, 'diagnostic_design.json'), (verification_path, 'synthetic_verification.json'),
                             (Path(__file__).resolve(), 'runner.py')):
            target = output / name
            shutil.copyfile(source, target)
            target.chmod(0o444)
            files[name] = digest(target)
        plan = {'kind': 'pressure_diagnostic_execution_v1', 'prepared_at': datetime.now(timezone.utc).isoformat(),
            'project_root': str(root), 'output': str(output), 'runtime': str(runtime),
            'runtime_sha256': rm['sha256'], 'design_sha256': design['sha256'],
            'verification_sha256': verification['sha256'], 'files': files,
            'inputs': str(inputs), 'input_manifest_sha256': inventory['sha256'], 'h5_file': h5row,
            'label_query_cap': 1, 'statistical_comparisons': 3, 'physical_backtest_call_cap': 0,
            'state': 'PREPARED_NOT_QUERIED', 'labels_queried': 0,
            'execution': 'fresh python -B runner.py --plan execution_plan.json --execute-label-query',
            'query_registry': str(root / 'outputs/ga_pressure_label_queries'),
            'oos_outcomes_loaded': False, 'uses_2026': False}
        write_artifact(output / 'execution_plan.json', plan, immutable=True)
        print('Prepared without reading market tables or querying labels: ' + str(output), flush=True)
    except Exception as exc:
        write_artifact(output / 'preparation_failure.json', {'error': str(exc), 'market_label_queries': 0}, immutable=True)
        raise


def execute(plan_path):
    plan_path = Path(plan_path).resolve()
    output = plan_path.parent
    runtime = Path(str(output) + '.runtime')
    sys.path.insert(0, str(runtime))
    from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
    from Genetic_Algorithm.pressure_diagnostic import diagnose, validate_design, PANEL_NAMES
    from Genetic_Algorithm.runtime_snapshot import verify_runtime_snapshot
    import numpy as np
    import pandas as pd
    from factor_common.data_provider import DataProvider
    from factor_common.labels import make_labels
    from factor_common import backtest
    plan = read_verified_manifest(plan_path)
    if (plan['output'] != str(output) or plan['runtime'] != str(runtime) or
            plan['label_query_cap'] != 1 or plan['physical_backtest_call_cap'] != 0):
        raise ValueError('execution plan scope changed')
    if verify_runtime_snapshot(runtime)['sha256'] != plan['runtime_sha256']:
        raise ValueError('private runtime changed')
    if any(not Path(sys.modules[n].__file__).resolve().is_relative_to(runtime)
           for n in ('Genetic_Algorithm.pressure_diagnostic', 'factor_common.data_provider', 'factor_common.labels')):
        raise ValueError('worker escaped frozen runtime; run in a fresh process')
    check_file(__file__, plan['files']['runner.py'], private=True)
    for name, sha in plan['files'].items():
        check_file(output / name, sha, private=True)
    design = read_verified_manifest(output / 'diagnostic_design.json')
    validate_design(design)
    if design['sha256'] != plan['design_sha256']:
        raise ValueError('parent design changed')
    inputs = Path(plan['inputs'])
    if read_verified_manifest(inputs / 'snapshot.json')['sha256'] != plan['input_manifest_sha256']:
        raise ValueError('input inventory changed')
    h5 = inputs / plan['h5_file']['path']
    check_file(h5, plan['h5_file']['sha256'], private=True)
    panels = {name: pd.read_parquet(output / 'signals' / (name + '.parquet')) for name in PANEL_NAMES}
    # Reserve once across all output directories, before provider construction.
    reserve_query(plan['query_registry'], design['sha256'], plan['sha256'], output)
    write_artifact(output / 'query_started.json', {'at': datetime.now(timezone.utc).isoformat(),
                   'training_label_queries_charged': 1, 'physical_backtest_calls': 0}, immutable=True)
    def forbidden(*args, **kwargs):
        raise AssertionError('account backtests forbidden in label-only diagnostic')
    backtest.run_backtest = forbidden
    try:
        provider = DataProvider(h5, as_of=design['label']['maturity_end'])
        opens = provider.get_single_data('open', start=design['calendar']['scoring'][0], end=design['label']['maturity_end'])
        # Invalid entry/exit prices affect diagnostic labels only. No future
        # membership, quality, funding or feature computation is requested.
        opens = opens.reindex(columns=panels['pressure'].columns)
        opens = opens.where(np.isfinite(opens) & (opens > 0))
        target = make_labels(opens, design['hold_days']).loc[panels['pressure'].index]
        result = diagnose(panels, target, design)
        for name in ('daily_slopes', 'daily_losses', 'support', 'predictions'):
            result[name].to_parquet(output / (name + '.parquet'))
        write_artifact(output / 'fits.json', {'folds': result['folds']}, immutable=True)
        target.to_parquet(output / 'evaluation_only_labels.parquet')
        for name, sha in plan['files'].items():
            check_file(output / name, sha, private=True)
        check_file(h5, plan['h5_file']['sha256'], private=True)
        assert verify_runtime_snapshot(runtime)['sha256'] == plan['runtime_sha256']
        artifacts = {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}
        write_artifact(output / 'summary.json', {**result['summary'], 'plan_sha256': plan['sha256'],
            'training_label_queries_charged': 1, 'statistical_comparisons': 3, 'physical_backtest_calls': 0,
            'inputs_unchanged': True, 'uses_2026': False, 'artifact_hashes': artifacts}, immutable=True)
        print('Frozen diagnostic complete: ' + result['summary']['status'], flush=True)
    except Exception as exc:
        write_artifact(output / 'failure.json', {'status': 'UNAVAILABLE', 'error_type': type(exc).__name__,
            'error': str(exc), 'training_label_queries_charged': 1, 'retry': 'forbidden'}, immutable=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--execute-label-query', action='store_true')
    parser.add_argument('--design', type=Path)
    parser.add_argument('--verification', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.plan or not all((args.design, args.verification, args.output)):
            parser.error('--prepare requires --design, --verification and --output only')
        prepare(args.design, args.verification, args.output)
    else:
        if not args.plan or any((args.design, args.verification, args.output)):
            parser.error('--execute-label-query requires only --plan')
        execute(args.plan)


if __name__ == '__main__':
    main()
