"""Prepare or execute one precommitted tail-only A/B, without touching old runs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.runtime_snapshot import _inventory, create_runtime_snapshot
from Genetic_Algorithm.source_snapshot import create_snapshot
from Genetic_Algorithm.config import load_config


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(output, origin):
    output.mkdir(parents=True, exist_ok=False)
    current = _inventory(ROOT)
    variants = ('Genetic_Algorithm/evolution.py', 'Genetic_Algorithm/search_budget.py')
    before = ROOT / 'outputs/ga_tail_scheduler_implementation_20261102'
    after_receipt = read_verified_manifest(before / 'verification.json')
    for name in variants:
        if current[name] != after_receipt['source_sha256'][name]:
            raise ValueError('tail source has changed since verified patch')
    old = {n: sha(before / Path(n).name) for n in variants}
    source_inputs = read_verified_manifest(origin / 'snapshot.json')
    if source_inputs.get('training_only') is not True or source_inputs['last_loaded_stage_end'][:10] != '2025-06-30':
        raise ValueError('origin inputs must be training-only')
    for row in source_inputs['files']:
        p = origin / row['path']
        if p.stat().st_nlink != 1 or p.stat().st_mode & 0o222 or sha(p) != row['sha256']:
            raise ValueError('origin input changed')
    design = {'kind': 'ga_tail_only_ab_v1', 'frozen_at': datetime.now(timezone.utc).isoformat(),
        'authorization': 'user: 去做这三项; includes proposed single-pair training engineering A/B',
        'order': ['legacy', 'tail'], 'seed': 42001, 'generations': 32, 'evaluation_cap': 1024,
        'search_cap_per_arm': 128, 'total_cap_per_arm': 512, 'aggregate_physical_cap': 1024,
        'stop_after_training': True, 'common_hashes': {n: v for n, v in current.items() if n not in variants},
        'variant_hashes': {'legacy': old, 'tail': {n: current[n] for n in variants}},
        'runner_sha256': sha(__file__), 'origin_inputs': str(origin), 'origin_input_manifest_sha256': source_inputs['sha256'],
        'comparison': 'same current common runtime; only saved pre/post tail evolution/search_budget differ',
        'success': 'lower search wall time, physical budget reconciles, feedback/discovery constraints preserved; distinct-account work reported, no robust-factor claim',
        'failure_policy': 'stop, preserve failure, no retry/reseed/refill or cap increase',
        'limitations': 'one seed and ordered pair; OS cache/order confounding; trajectories can differ',
        'validation_outcomes_loaded': False, 'uses_2026': False}
    write_artifact(output / 'design.json', design, immutable=True)
    (output / 'design.json').chmod(0o444)
    inventories = {}
    for arm in design['order']:
        staging = output / (arm + '.source')
        staging.mkdir()
        for relative in current:
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source = before / Path(relative).name if arm == 'legacy' and relative in variants else ROOT / relative
            shutil.copyfile(source, target)
        runtime = output / (arm + '.runtime')
        create_runtime_snapshot(staging, runtime, output / 'design.json')
        inventories[arm] = _inventory(runtime)
        cfg = load_config(runtime / 'Genetic_Algorithm/configs/demand_reserve_3d_library.json')
        create_snapshot(origin / 'crypto_quant.h5', output / (arm + '.inputs'), cfg,
            cfg.research_stage_plan.independent_start, cfg.research_stage_plan.independent_end, training_only=True)
        # Staging copies are retained as source provenance, never imported by workers.
    differences = sorted(n for n in current if inventories['legacy'][n] != inventories['tail'][n])
    if differences != sorted(variants) or _inventory(ROOT) != current:
        raise ValueError('unexpected runtime differences or concurrent source modification')
    left, right = [read_verified_manifest(output / (a + '.inputs') / 'snapshot.json') for a in design['order']]
    if [(r['path'], r['sha256']) for r in left['files']] != [(r['path'], r['sha256']) for r in right['files']]:
        raise ValueError('A/B input bytes differ')
    write_artifact(output / 'preparation.json', {'status': 'prepared', 'runtime_differences': differences,
        'input_files_per_arm': len(left['files']), 'input_bytes_equal': True,
        'design_sha256': sha(output / 'design.json'), 'runner_sha256': sha(__file__),
        'market_label_queries': 0, 'physical_backtest_calls': 0}, immutable=True)
    print(str(output), flush=True)


def execute(output, session):
    design = read_verified_manifest(output / 'design.json')
    receipt = read_verified_manifest(output / 'preparation.json')
    if sha(__file__) != receipt['runner_sha256'] or sha(output / 'design.json') != receipt['design_sha256']:
        raise ValueError('launcher or design changed')
    write_artifact(output / 'execution_started.json', {'at': datetime.now(timezone.utc).isoformat(),
        'session': session}, immutable=True)  # exclusive no-repeat reservation
    pointer = {'kind': design['kind'], 'status': 'running', 'session': session, 'tmux_session': session,
        'run_dir': str(output), 'started_at': datetime.now(timezone.utc).isoformat(), 'cap': 1024}
    latest = [Path('/tmp/ga_current_training_latest.json'), Path('/tmp/ga_tail_ab_latest.json')]
    def update(**kwargs):
        pointer.update(kwargs)
        for p in latest:
            temporary = p.with_suffix('.tmp')
            temporary.write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + '\n')
            temporary.replace(p)
    update()
    rows = []
    try:
        for arm in design['order']:
            runtime, inputs = output / (arm + '.runtime'), output / (arm + '.inputs')
            update(current_arm=arm, progress=str(output / arm / 'training/progress.json'))
            command = [sys.executable, '-u', '-B', '-m', 'Genetic_Algorithm.tail_ab_experiment',
                '--h5', str(inputs / 'crypto_quant.h5'), '--output', str(output / arm),
                '--design', str(runtime / 'launch_config.json'), '--arm', arm]
            env = {**os.environ, 'PYTHONPATH': str(runtime), 'PYTHONDONTWRITEBYTECODE': '1',
                **{n: '1' for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}
            with (output / (arm + '.console.log')).open('x') as stream:
                result = subprocess.run(command, cwd=runtime, env=env, stdout=stream, stderr=subprocess.STDOUT)
            write_artifact(output / (arm + '.exit.json'), {'exit_code': result.returncode}, immutable=True)
            if result.returncode:
                raise RuntimeError(arm + ' failed; see console/failure, no retry')
            rows.append(read_verified_manifest(output / arm / 'performance.json'))
        actual = sum(r['budget']['actual_calls'] for r in rows)
        if actual > 1024:
            raise ValueError('aggregate budget exceeded')
        summary = {'status': 'training_complete', 'rows': rows, 'actual_calls': actual,
            'search_time_change_fraction': rows[1]['search_elapsed_seconds'][0] / rows[0]['search_elapsed_seconds'][0] - 1,
            'validation_outcomes_loaded': False, 'uses_2026': False, 'new_factor_certified_by_ab': False,
            'limitations': design['limitations']}
        write_artifact(output / 'summary.json', summary, immutable=True)
        update(status='training_complete', exit_code=0, completed_at=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        write_artifact(output / 'failure.json', {'error': str(exc), 'type': type(exc).__name__}, immutable=True)
        update(status='failed', exit_code=1, error=str(exc))
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute'])
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--origin-inputs', type=Path)
    p.add_argument('--session', default='ga_tail_ab_20261102')
    a = p.parse_args()
    if a.action == 'prepare':
        prepare(a.output.resolve(), a.origin_inputs.resolve())
    else:
        execute(a.output.resolve(), a.session)
