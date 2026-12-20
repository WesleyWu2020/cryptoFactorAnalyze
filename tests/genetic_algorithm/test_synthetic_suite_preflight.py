"""All declared synthetic calendars are frozen before any search executes."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.diagnostic_experiment import (
    load_design, synthetic_control_cases, synthetic_coverage_plan, verify_synthetic_coverage,
)

DESIGN = Path(__file__).resolve().parents[2] / 'Genetic_Algorithm/configs/explicit_calendar_progress_experiment.json'


def calendar(config):
    from Genetic_Algorithm.data import StageData
    stage = config.research_stage_plan.training_stage
    dates = pd.date_range(stage.start - pd.Timedelta(days=config.max_history), stage.end)
    axes = pd.DataFrame(True, index=dates, columns=[f'SYN{i:03d}' for i in range(50)])
    return StageData(stage, {'open': axes.astype(float)}, axes, axes.loc[stage.start:],
                     axes.loc[stage.start:].astype(float), 'axes-only', {})


def test_fixed_design_retains_seeds_strengths_and_strict_training_config():
    design, base = load_design(DESIGN)
    cases = synthetic_control_cases(base, design)
    assert len(cases) == 12
    assert {spec.seed for _, _, spec in cases} == {49, 73, 101}
    assert {spec.strength for _, _, spec in cases} == {0., .001, .003, .01}
    assert all(spec.state_schedule == 'independent_periodic_v1' for _, _, spec in cases)
    assert all(c.state_coverage_policy == 'require_complete' and c.complete_state_coverage_preflight
               and c.training_min_state_days == 45 and c.temporal_state_min_days == 30
               and c.temporal_state_min_blocks == 2 for _, c, _ in cases)


def test_original_zero_signal_world_reproduces_the_reported_coverage_failure():
    from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec, make_synthetic_stage
    from Genetic_Algorithm.cost_fitness import training_regime_context, complete_state_coverage, cost_profile
    _, base = load_design(DESIGN)
    data = make_synthetic_stage(calendar(base), SyntheticControlSpec(49, 0.))
    coverage = complete_state_coverage(training_regime_context(data, base),
        data.opens.loc[base.research_stage_plan.scoring_start:].index, base, profile=cost_profile(base, 1))
    assert not coverage['certification_feasible']
    assert 'beta_low:supported_quarters_insufficient' in coverage['blocking_reasons']
    assert 'liquidity_low:supported_quarters_insufficient' in coverage['blocking_reasons']


@pytest.mark.parametrize('bad', ['unknown', None, [], True])
def test_unknown_synthetic_schedule_is_rejected_before_loading_data(tmp_path, bad):
    import json
    design = json.loads(DESIGN.read_text())
    design['synthetic']['state_schedule'] = bad
    path = tmp_path / 'design.json'; path.write_text(json.dumps(design))
    with pytest.raises(ValueError, match='invalid fixed synthetic controls'):
        load_design(path)


def test_all_declared_worlds_are_measured_even_if_the_first_is_incomplete(monkeypatch):
    from Genetic_Algorithm import cost_fitness
    design, base = load_design(DESIGN)
    observed = []
    monkeypatch.setattr(cost_fitness, 'training_regime_context', lambda data, cfg: {})
    def coverage(context, dates, config, **kwargs):
        observed.append(config.seed)
        return {'certification_feasible': len(observed) != 1,
                'blocking_reasons': ['beta_low:supported_quarters_insufficient'] if len(observed) == 1 else []}
    monkeypatch.setattr(cost_fitness, 'complete_state_coverage', coverage)
    out = synthetic_coverage_plan(calendar(base), base, design)
    assert len(observed) == out['control_count'] == 12
    assert out['status'] == 'unverified' and not out['certification_feasible']
    assert out['controls'][0]['coverage']['blocking_reasons']
    assert out['controls'][-1]['coverage']['certification_feasible']
    assert out['selection_by_coverage'] is False
    assert not out['search_backtests_started'] and not out['oracle_performance_assessed']


@pytest.mark.parametrize('changed', ['data', 'accounting', 'version', 'config', 'spec'])
def test_searched_world_must_match_the_committed_preflight(tmp_path, changed):
    from Genetic_Algorithm.diagnostic_controls import make_synthetic_stage
    from Genetic_Algorithm.artifacts import _json_safe
    design, base = load_design(DESIGN)
    name, config, spec = synthetic_control_cases(base, design)[0]
    data = make_synthetic_stage(calendar(base), spec)
    from dataclasses import asdict
    record = _json_safe({'spec': asdict(spec), 'config': asdict(config), 'stage': asdict(data.stage),
        'control_version': data.audit['control_version'], 'data_fingerprint': data.fingerprint,
        'accounting_fingerprint': data.audit['accounting_fingerprint']})
    verify_synthetic_coverage(data, config, spec, record)
    record = deepcopy(record)
    if changed == 'data': record['data_fingerprint'] = 'other-world'
    elif changed == 'accounting': record['accounting_fingerprint'] = 'other-account'
    elif changed == 'version': record['control_version'] = 'other-version'
    elif changed == 'config': record['config']['state_coverage_policy'] = 'research_only'
    else: record['spec']['strength'] = .02
    with pytest.raises(ValueError, match='frozen coverage preflight'):
        verify_synthetic_coverage(data, config, spec, record)


def test_later_infeasible_control_stops_suite_before_first_search(monkeypatch, tmp_path):
    from Genetic_Algorithm import diagnostic_experiment as suite, runtime_snapshot, data, temporal
    design, base = load_design(DESIGN)
    source = tmp_path / 'input'
    write_artifact(source / 'snapshot.json', {'snapshot_stats': {}}, immutable=True)
    root = tmp_path / 'run'
    monkeypatch.setattr(runtime_snapshot, 'verify_runtime_snapshot', lambda *a: {'sha256': 'runtime'})
    monkeypatch.setattr(suite, '_chronological_source_snapshot', lambda *a: {})
    monkeypatch.setattr(suite, 'training_coverage_plan', lambda *a: {'certification_feasible': True})
    monkeypatch.setattr(temporal, 'calibrate_state_risk', lambda *a: {'status': 'passed'})
    monkeypatch.setattr(data, 'load_stage', lambda *a, **kw: calendar(base))
    def preflight(*args, **kwargs):
        assert not (root / 'synthetic').exists()
        records = [{'control': name, 'coverage': {
            'certification_feasible': i != 11,
            'blocking_reasons': ['liquidity_low:supported_quarters_insufficient'] if i == 11 else []}}
            for i, (name, _, _) in enumerate(synthetic_control_cases(base, design))]
        return {'controls': records, 'certification_feasible': False, 'control_count': 12,
                'status': 'unverified', 'search_backtests_started': False}
    monkeypatch.setattr(suite, 'synthetic_coverage_plan', preflight)
    monkeypatch.setattr(suite, 'search', lambda *a, **kw: pytest.fail('search must wait for every control'))
    with pytest.raises(ValueError, match='synthetic calendars.*no search backtests started'):
        suite.run_experiment(source / 'crypto_quant.h5', root, DESIGN)
    plan = read_verified_manifest(root / 'synthetic_coverage_plan.json')
    assert plan['control_count'] == 12 and not plan['controls'][-1]['coverage']['certification_feasible']
    assert not (root / 'market').exists() and not (root / 'synthetic').exists()
    assert read_verified_manifest(root / 'experiment.json')['base_config']['state_coverage_policy'] == 'require_complete'
    assert (root / 'status.txt').read_text().strip() == 'failed'


@pytest.mark.parametrize('tamper', [False, True])
def test_first_search_waits_for_full_real_preflight_and_its_unchanged_commitment(monkeypatch, tmp_path, tamper):
    from Genetic_Algorithm import diagnostic_experiment as suite, runtime_snapshot, data, temporal
    design, base = load_design(DESIGN)
    source = tmp_path / 'input'
    write_artifact(source / 'snapshot.json', {'snapshot_stats': {}}, immutable=True)
    root = tmp_path / 'run'
    monkeypatch.setattr(runtime_snapshot, 'verify_runtime_snapshot', lambda *a: {'sha256': 'runtime'})
    monkeypatch.setattr(suite, '_chronological_source_snapshot', lambda *a: {})
    monkeypatch.setattr(suite, 'training_coverage_plan', lambda *a: {'certification_feasible': True})
    monkeypatch.setattr(temporal, 'calibrate_state_risk', lambda *a: {'status': 'passed'})
    monkeypatch.setattr(data, 'load_stage', lambda *a, **kw: calendar(base))
    def cutoff(*args):
        if tamper:
            path = root / 'synthetic_coverage_plan.json'
            payload = read_verified_manifest(path); payload.pop('sha256')
            payload['controls'][0]['data_fingerprint'] = 'modified-after-preflight'
            path.unlink(); write_artifact(path, payload, immutable=True)
        return {'passed': True}
    from Genetic_Algorithm import diagnostic_controls
    monkeypatch.setattr(diagnostic_controls, 'cutoff_consistency', cutoff)
    called = []
    class ReachedSearch(RuntimeError):
        pass
    def search(world, cfg, **kwargs):
        assert not tamper
        plan = read_verified_manifest(root / 'synthetic_coverage_plan.json')
        assert plan['control_count'] == 12 and plan['certification_feasible']
        assert all(c['coverage']['certification_feasible'] for c in plan['controls'])
        assert cfg.state_coverage_policy == 'require_complete'
        assert world.audit['control_spec']['seed'] == 49 and world.audit['control_spec']['strength'] == 0
        called.append(True)
        raise ReachedSearch('complete preflight reached the actual search entry')
    monkeypatch.setattr(suite, 'search', search)
    if tamper:
        with pytest.raises(ValueError, match='frozen synthetic coverage commitment changed'):
            suite.run_experiment(source / 'crypto_quant.h5', root, DESIGN)
        assert not called
    else:
        with pytest.raises(ReachedSearch):
            suite.run_experiment(source / 'crypto_quant.h5', root, DESIGN)
        assert called == [True]
