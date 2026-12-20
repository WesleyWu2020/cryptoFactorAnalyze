"""Freeze one-variable controls and stop on worker or equivalence failure."""
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import pytest

from Genetic_Algorithm import raw_account_training_experiment as experiment
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.config import load_config


@pytest.fixture
def design(tmp_path, monkeypatch):
    base = load_config('Genetic_Algorithm/configs/cold_start_discovery_3d_library.json')
    configs = {'fixed_baselines': base, 'random': replace(base, seed=42001), 'genetic': base}
    repo = tmp_path / 'runtime'
    folder = repo / 'Genetic_Algorithm/configs'
    folder.mkdir(parents=True)
    nested = folder / 'pilot.json'
    nested.write_text(json.dumps({'base_config': 'base.json',
        'engine_hashes': {'Genetic_Algorithm/raw_account_training_experiment.py': 'test-commitment'}}))
    monkeypatch.setattr(experiment, '__file__', str(repo / 'Genetic_Algorithm/raw_account_training_experiment.py'))
    monkeypatch.setattr(experiment, 'load_pilot_design', lambda p: ({}, base, configs))
    raw = {'kind': 'raw_account_training_ablation_v1', 'base_config': 'base.json',
           'pilot_design': nested.name, 'pilot_design_sha256': hashlib.sha256(nested.read_bytes()).hexdigest(),
           'order': ['off', 'on'], 'stop_after_training': True, 'total_physical_call_ceiling': 3072,
           'baseline_equality_required': True}
    path = repo / 'launch_config.json'
    path.write_text(json.dumps(raw))
    return path, raw, base, configs


def test_control_only_changes_the_reuse_flag(design):
    path, _, _, _ = design
    _, _, configs = experiment.load_design(path)
    for cfg in configs.values():
        off, on = asdict(cfg), asdict(replace(cfg, raw_account_reuse=True))
        assert {k for k in off if off[k] != on[k]} == {'raw_account_reuse'}


@pytest.mark.parametrize('key,value', [('order', ['on', 'off']), ('stop_after_training', False),
    ('baseline_equality_required', False), ('total_physical_call_ceiling', 6144),
    ('total_physical_call_ceiling', True), ('pilot_design', '../pilot.json'), ('pilot_design_sha256', '0' * 64)])
def test_unfrozen_changes_rejected_before_workers(design, key, value):
    path, raw, _, _ = design
    raw[key] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        experiment.load_design(path)


def baseline():
    return {'fitness': {'a': {'score': [1., 2., -1], 'qualification': {'route': 'fixed_baseline'},
                             'training_backtest_calls': 3, 'training_parameter_stability': {'backtest_count': 4, 'passed': True}}},
            'candidates': [{'expression_id': 'a', 'direction': 1}], 'pending_candidates': []}


def test_equality_ignores_actual_cost_counters_but_never_outcomes():
    off, on = baseline(), baseline()
    on['fitness']['a']['training_backtest_calls'] = 2
    on['fitness']['a']['training_parameter_stability']['backtest_count'] = 2
    assert experiment.compare_baselines(off, on)['equal']
    original = deepcopy(on)
    on['fitness']['a']['score'][0] = .9
    assert not experiment.compare_baselines(off, on)['equal']
    on = original
    on['candidates'][0]['direction'] = -1
    assert not experiment.compare_baselines(off, on)['equal']


@pytest.fixture
def rig(design, tmp_path, monkeypatch):
    path, raw, base, configs = design
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    write_artifact(inputs / 'snapshot.json', {'training_only': True, 'last_loaded_stage_end': '2025-06-30', 'snapshot_stats': {}}, immutable=True)
    monkeypatch.setattr(experiment, 'verify_runtime_snapshot', lambda root: {'sha256': 'runtime'})
    calls, state = [], {'failed': False, 'mismatch': False, 'budget': False}

    def run(command, **kwargs):
        mode = command[-1]
        root = Path(command[command.index('--run-dir') + 1])
        calls.append((mode, command, kwargs))
        if state['failed']:
            return SimpleNamespace(returncode=9)
        root.mkdir()
        observed = baseline()
        if mode == 'on' and state['mismatch']:
            observed['fitness']['a']['score'][0] = -1
        write_artifact(root / 'training/controls_01/observed_fixed_baselines.json', observed, immutable=True)
        write_artifact(root / 'performance.json', {'actual_calls': 1600 if state['budget'] else 100, 'mode': mode}, immutable=True)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(experiment.subprocess, 'run', run)
    return path, inputs / 'crypto_quant.h5', tmp_path / 'run', calls, state


def test_parent_runs_fresh_workers_then_compares_only_training_outputs(rig):
    path, h5, root, calls, _ = rig
    experiment.run_experiment(h5, root, path)
    assert [x[0] for x in calls] == ['off', 'on']
    assert all('--worker' in x[1] and x[2]['check'] is False for x in calls)
    result = read_verified_manifest(root / 'summary.json')
    assert result['baseline_equivalence']['equal'] and result['validation_outcomes_loaded'] is False
    assert not result['automatic_export_or_admission']


@pytest.mark.parametrize('failure', ['failed', 'mismatch', 'budget'])
def test_failure_is_preserved_without_retry_or_followup_validation(rig, failure):
    path, h5, root, calls, state = rig
    state[failure] = True
    with pytest.raises((RuntimeError, ValueError)):
        experiment.run_experiment(h5, root, path)
    assert len(calls) == (1 if failure == 'failed' else 2)
    assert read_verified_manifest(root / 'failure.json')
    assert not (root / 'summary.json').exists()


def test_opt_in_argument_is_validated_before_pilot_access():
    from Genetic_Algorithm.telemetry_training_experiment import run_experiment
    with pytest.raises(TypeError, match='boolean'):
        run_experiment('unused', 'unused', 'unused', raw_account_reuse=1)


def test_worker_profiles_in_its_own_process_and_enables_only_requested_mode(design, tmp_path, monkeypatch):
    path, _, _, _ = design
    seen = []

    def pilot(h5, root, pilot_path, *, raw_account_reuse):
        seen.append(raw_account_reuse)
        Path(root).mkdir()
        write_artifact(Path(root) / 'summary.json', {'rows': [{'budget': {'actual_calls': 17}}]}, immutable=True)

    monkeypatch.setattr(experiment, 'run_pilot', pilot)
    result = experiment.worker(tmp_path / 'h5', tmp_path / 'worker', path, 'on')
    assert seen == [True] and result['actual_calls'] == 17
    assert result['peak_rss_bytes'] > 0 and result['elapsed_seconds'] >= 0
