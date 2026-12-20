"""One frozen GA arm for the tail-only engineering comparison; training only."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import resource
import sys

from .artifacts import read_verified_manifest, write_artifact
from .config import load_config
from .runtime_snapshot import verify_runtime_snapshot


def load_design(path, arm):
    design = json.loads(Path(path).read_text())
    if (design['kind'] != 'ga_tail_only_ab_v1' or arm not in ('legacy', 'tail') or
            design['order'] != ['legacy', 'tail'] or design['seed'] != 42001 or
            design['search_cap_per_arm'] != 128 or design['total_cap_per_arm'] != 512 or
            design['aggregate_physical_cap'] != 1024 or design['generations'] != 32 or
            design['evaluation_cap'] != 1024 or design['stop_after_training'] is not True):
        raise ValueError('invalid tail-only frozen design')
    root = Path(__file__).resolve().parents[1]
    expected = {**design['common_hashes'], **design['variant_hashes'][arm]}
    for relative, sha in expected.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != sha:
            raise ValueError('tail A/B source changed: ' + relative)
    cfg = replace(load_config(root / 'Genetic_Algorithm/configs/demand_reserve_3d_library.json'),
        seed=42001, generations=32, search_backtest_budget=128, search_evaluation_budget=1024,
        search_strategy='genetic', route_aware_parent_budget=True)
    if (not cfg.raw_account_reuse or not cfg.demand_feedback_reserve or cfg.hold_days != 3 or
            cfg.n_groups != 5 or cfg.research_stage_plan.scoring_end != '2025-06-30'):
        raise ValueError('tail comparison changed common research contract')
    return design, cfg


def worker(h5, output, design_path, arm):
    from . import baseline_protocol as protocol
    from .temporal import calibrate_state_risk
    design, cfg = load_design(design_path, arm)
    runtime = verify_runtime_snapshot(Path(__file__).resolve().parents[1])
    inputs = read_verified_manifest(Path(h5).parent / 'snapshot.json')
    if runtime is None or inputs.get('training_only') is not True or inputs['last_loaded_stage_end'][:10] != '2025-06-30':
        raise ValueError('private training runtime/inputs required')
    for row in inputs['files']:
        p = Path(h5).parent / row['path']
        if p.stat().st_nlink != 1 or p.stat().st_mode & 0o222:
            raise ValueError('inputs must be independent read-only files')
        with p.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != row['sha256']:
                raise ValueError('input bytes changed')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_artifact(output / 'started.json', {'arm': arm, 'pid': os.getpid(),
        'runtime_sha256': runtime['sha256'], 'inputs_sha256': inputs['sha256']}, immutable=True)
    started, timings = perf_counter(), []
    real_search = protocol.search
    def measured_search(*args, **kwargs):
        before = perf_counter()
        result = real_search(*args, **kwargs)
        timings.append(perf_counter() - before)
        return result
    protocol.search = measured_search  # identical observation wrapper in both arms
    try:
        calibration = calibrate_state_risk(cfg)
        write_artifact(output / 'state_risk_calibration.json', calibration, immutable=True)
        if calibration['status'] != 'passed':
            raise ValueError('state-risk calibration failed; no market search')
        protocol.run_baseline_protocol(h5, output / 'training', cfg,
            first_outer=cfg.research_stage_plan.independent_start,
            last_outer=cfg.research_stage_plan.independent_end, diagnostic_repeats=0,
            search_configs={'genetic_s42001': cfg}, record_training_telemetry=True,
            stop_after_training=True, total_backtest_limit=512)
        observed = read_verified_manifest(output / 'training/controls_01/observed_genetic_s42001.json')
        research = observed['research']
        budget = research['backtest_budget']
        if (budget['actual_calls'] > 512 or budget['used'] > 128 or
                budget['actual_calls'] != budget['telemetry']['physical_calls_started'] or
                not budget['telemetry']['complete']):
            raise ValueError('physical accounting did not reconcile')
        identities = {v.get('behavior_account_id') for v in observed['fitness'].values()} - {None, ''}
        write_artifact(output / 'performance.json', {
            'status': 'training_complete', 'arm': arm, 'pid': os.getpid(),
            'worker_elapsed_seconds': perf_counter() - started, 'search_elapsed_seconds': timings,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
            'budget': budget, 'evaluations': observed['evaluations'],
            'fitness_records': len(observed['fitness']), 'distinct_behavior_account_ids': len(identities),
            'behavior_account_ids': sorted(identities), 'certified': len(observed['candidates']),
            'pending': len(observed['pending_candidates']),
            'feedback': research.get('feedback_schedule'), 'strategy': research.get('search_strategy'),
            'tail': research.get('demand_feedback_reserve', {}).get('tail_policy'),
            'validation_outcomes_loaded': False, 'uses_2026': False,
            'automatic_export_or_admission': False,
            'identity_limit': 'behavior account ids, not proof of economic independence; full pairwise position overlap is not recomputed'}, immutable=True)
    except Exception as exc:
        write_artifact(output / 'failure.json', {'type': type(exc).__name__, 'error': str(exc)}, immutable=True)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('h5', 'output', 'design', 'arm'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    worker(a.h5, a.output, a.design, a.arm)
