"""Frozen off/on training performance pilot in independent worker processes."""
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys

from .artifacts import read_verified_manifest, write_artifact
from .runtime_snapshot import verify_runtime_snapshot
from .telemetry_training_experiment import load_design as load_pilot_design, run_experiment as run_pilot


def load_design(path):
    design = json.loads(Path(path).read_text())
    required = {'kind', 'base_config', 'pilot_design', 'pilot_design_sha256', 'order',
                'stop_after_training', 'total_physical_call_ceiling', 'baseline_equality_required'}
    if (set(design) != required or design['kind'] != 'raw_account_training_ablation_v1'
            or design['order'] != ['off', 'on'] or design['stop_after_training'] is not True
            or design['baseline_equality_required'] is not True
            or type(design['total_physical_call_ceiling']) is not int
            or design['total_physical_call_ceiling'] != 3072):
        raise ValueError('invalid frozen raw-account training design')
    root = Path(__file__).resolve().parents[1]
    if Path(design['pilot_design']).name != design['pilot_design']:
        raise ValueError('pilot design must be a bundled filename')
    pilot_path = root / 'Genetic_Algorithm/configs' / design['pilot_design']
    if hashlib.sha256(pilot_path.read_bytes()).hexdigest() != design['pilot_design_sha256']:
        raise ValueError('nested pilot design changed')
    pilot = json.loads(pilot_path.read_text())
    if 'Genetic_Algorithm/raw_account_training_experiment.py' not in pilot.get('engine_hashes', {}):
        raise ValueError('ablation launcher requires its own source commitment')
    _, base, configs = load_pilot_design(pilot_path)
    if design['base_config'] != pilot['base_config'] or base.raw_account_reuse:
        raise ValueError('base pilot must start with reuse disabled')
    for cfg in configs.values():
        off, on = asdict(cfg), asdict(replace(cfg, raw_account_reuse=True))
        if {k for k in off if off[k] != on[k]} != {'raw_account_reuse'}:
            raise ValueError('ablation changed more than raw-account reuse')
    return design, base, configs


def _baseline_outcome(observed):
    # Compare saved numerical/qualification evidence; exclude only the two
    # explicitly cost-related counters, including those inside neighborhoods.
    def remove_costs(value):
        if isinstance(value, dict):
            return {k: remove_costs(v) for k, v in value.items()
                    if k not in {'training_backtest_calls', 'backtest_count'}}
        if isinstance(value, list):
            return [remove_costs(v) for v in value]
        return value
    return remove_costs({k: observed[k] for k in ['fitness', 'candidates', 'pending_candidates']})


def compare_baselines(left, right):
    a, b = _baseline_outcome(left), _baseline_outcome(right)
    changed = [k for k in a['fitness'].keys() | b['fitness'].keys()
               if a['fitness'].get(k) != b['fitness'].get(k)]
    return {'equal': a == b, 'changed_fitness_ids': sorted(changed),
            'candidates_equal': a['candidates'] == b['candidates'],
            'pending_candidates_equal': a['pending_candidates'] == b['pending_candidates'],
            'ignored_fields': ['training_backtest_calls', 'backtest_count'],
            'scope': 'fixed baseline outcomes only; adaptive search may explore different candidates'}


def worker(h5, root, design_path, mode):
    design, _, _ = load_design(design_path)
    if mode not in design['order']:
        raise ValueError('unknown worker mode')
    repo = Path(__file__).resolve().parents[1]
    pilot_path = repo / 'Genetic_Algorithm/configs' / design['pilot_design']
    started = perf_counter()
    run_pilot(h5, root, pilot_path, raw_account_reuse=mode == 'on')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = read_verified_manifest(Path(root) / 'summary.json')
    result = {'mode': mode, 'pid': os.getpid(), 'elapsed_seconds': perf_counter() - started,
              'peak_rss_bytes': peak if sys.platform == 'darwin' else peak * 1024,
              'timing_scope': 'whole worker pilot: calibration, loading, guards, all three searches and artifact IO',
              'summary_sha256': summary['sha256'], 'rows': summary['rows'],
              'actual_calls': sum(r['budget']['actual_calls'] for r in summary['rows']),
              'validation_outcomes_loaded': False, 'uses_2026': False}
    write_artifact(Path(root) / 'performance.json', result, immutable=True)
    return result


def run_experiment(h5, root, design_path):
    design, base, configs = load_design(design_path)
    repo = Path(__file__).resolve().parents[1]
    runtime = verify_runtime_snapshot(repo)
    if runtime is None:
        raise ValueError('ablation requires a private runtime snapshot')
    inputs = read_verified_manifest(Path(h5).resolve().parent / 'snapshot.json')
    if inputs.get('training_only') is not True or inputs['last_loaded_stage_end'][:10] != base.research_stage_plan.scoring_end:
        raise ValueError('ablation requires training-bounded inputs')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_artifact(root / 'experiment.json', {'kind': design['kind'], 'design': design,
        'off_arms': {k: asdict(v) for k, v in configs.items()},
        'on_arms': {k: asdict(replace(v, raw_account_reuse=True)) for k, v in configs.items()},
        'runtime_sha256': runtime['sha256'], 'inputs_sha256': inputs['sha256'],
        'comparison': 'one off/on pair, one seed; ordering and OS filesystem-cache effects are not eliminated',
        'stage': asdict(base.research_stage_plan.training_stage),
        'budgets': {'search_per_task': 128, 'including_preparation_per_task': 512,
                    'aggregate_physical_ceiling': 3072, 'shared_preparation': 'once physically within each worker'},
        'stop_after_training': True, 'validation_outcomes_loaded': False, 'uses_2026': False,
        'automatic_export_or_admission': False}, immutable=True)
    (root / 'status.txt').write_text('running\n')
    rows = []
    try:
        for mode in design['order']:
            write_artifact(root / 'progress.json', {'phase': mode, 'finished_modes': len(rows),
                'worker_progress': str(root / mode / 'training/progress.json')})
            command = [sys.executable, '-u', '-B', '-m', __name__.replace('__main__', 'Genetic_Algorithm.raw_account_training_experiment'),
                       '--h5', str(Path(h5).resolve()), '--design', str(Path(design_path).resolve()),
                       '--run-dir', str(root / mode), '--worker', mode]
            # Fresh address space and per-worker preparation/raw caches; no stdout buffering into memory.
            with (root / f'{mode}.worker.log').open('x') as stream:
                result = subprocess.run(command, cwd=repo, stdout=stream, stderr=subprocess.STDOUT, check=False)
            write_artifact(root / f'{mode}.exit.json', {'mode': mode, 'exit_code': result.returncode}, immutable=True)
            if result.returncode:
                raise RuntimeError(f'{mode} worker failed with exit code {result.returncode}')
            rows.append(read_verified_manifest(root / mode / 'performance.json'))
        comparison = compare_baselines(*[read_verified_manifest(root / m / 'training/controls_01/observed_fixed_baselines.json')
                                         for m in design['order']])
        write_artifact(root / 'baseline_equivalence.json', comparison, immutable=True)
        if not comparison['equal']:
            raise ValueError('fixed baseline outcomes changed; do not claim safe reuse')
        if sum(r['actual_calls'] for r in rows) > design['total_physical_call_ceiling']:
            raise ValueError('aggregate physical budget exceeded')
        write_artifact(root / 'summary.json', {'status': 'training_complete', 'performance': rows,
            'baseline_equivalence': comparison, 'validation_outcomes_loaded': False,
            'uses_2026': False, 'automatic_export_or_admission': False,
            'limitations': ['single ordered pair and seed; cold OS page cache is not controlled',
                            'adaptive searches use equal caps, not identical trajectories or actual work',
                            'no independent final validation or robust-factor effectiveness conclusion']}, immutable=True)
        write_artifact(root / 'progress.json', {'phase': 'training_complete', 'finished_modes': 2})
        (root / 'status.txt').write_text('training_complete\n')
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
    parser.add_argument('--worker', choices=('off', 'on'))
    args = parser.parse_args()
    if args.worker:
        worker(args.h5, args.run_dir, args.design, args.worker)
    else:
        print(run_experiment(args.h5, args.run_dir, args.design), flush=True)
