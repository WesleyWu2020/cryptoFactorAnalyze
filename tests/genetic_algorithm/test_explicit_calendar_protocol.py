"""Explicit calendars freeze all searches, screen once, and jointly test once."""
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.diagnostic_experiment import comparison_configs, load_design
from Genetic_Algorithm.evolution import Candidate, SearchResult


DESIGN = Path(__file__).resolve().parents[2] / 'Genetic_Algorithm/configs/explicit_calendar_progress_experiment.json'


def test_progress_ablation_preserves_dates_costs_and_admission():
    design, base = load_design(DESIGN)
    configs = comparison_configs(base, design)
    assert len(configs) == 10
    assert base.state_coverage_policy == 'require_complete'
    for seed in design['seeds']:
        new = asdict(configs[f'genetic_s{seed}_b512'])
        old = asdict(configs[f'genetic_s{seed}_b512_legacy_progress'])
        assert {key for key in new if new[key] != old[key]} == {'bounded_pareto_progress'}
    assert base.training_min_state_days == 45
    assert base.temporal_state_min_days == 30 and base.temporal_state_min_blocks == 2
    assert base.hold_days == 3 and base.n_groups == 5
    assert base.return_correlation_limit == .6 and base.position_overlap_limit == .7


@pytest.fixture
def rig(monkeypatch, tmp_path):
    from Genetic_Algorithm import baseline_protocol as bp, diagnostic_experiment, incremental
    _, base = load_design(DESIGN)
    base = replace(base, evidence_bootstrap_repeats=99)
    configs = {'genetic_a': replace(base, seed=49), 'genetic_b': replace(base, seed=73)}
    root = tmp_path / 'run'
    events, calls = [], []
    trees = (Node('return_1d'), Node('quote_volume'))
    candidates = tuple(Candidate(t, expression_hash(t), (2. - i, 1., -1), direction=1)
                       for i, t in enumerate(trees))
    rejected_id = candidates[0].expression_id
    state = {'empty': False, 'coverage': True, 'tamper': False}
    monkeypatch.setattr(bp, '_chronological_runtime_hashes', lambda: {})
    monkeypatch.setattr(bp, '_chronological_source_snapshot', lambda *a: {})
    monkeypatch.setattr(bp, '_require_search_history', lambda *a: None)
    monkeypatch.setattr(incremental, 'reference_library_snapshot', lambda cfg: None)
    monkeypatch.setattr(bp, 'calibrate_evidence_gate', lambda **kw: {'status': 'passed'})
    monkeypatch.setattr(bp, 'training_regime_context', lambda *a: {'thresholds': {'volatility': 1.}})
    monkeypatch.setattr(diagnostic_experiment, 'training_coverage_plan', lambda *a: {
        'certification_feasible': state['coverage'], 'candidate_independent': True})

    def load(h5, stage, *a, **kw):
        assert stage.end < pd.Timestamp('2026-01-01')
        assert kw['signal_eligibility'] == 'closed_bar_quality_v1'
        events.append(('load', stage.name))
        if stage.name != 'walk_forward_train':
            assert len([e for e in events if e[0] == 'search']) == len(configs)
            bank = read_verified_manifest(root / 'controls_01/candidate_bank.json')
            assert bank['status'] == 'frozen'
        if state['tamper'] and stage.name == 'walk_forward_promotion':
            from Genetic_Algorithm.artifacts import write_artifact
            path = root / 'controls_01/screening.json'
            payload = read_verified_manifest(path)
            payload.pop('sha256')
            payload['records'][next(iter(payload['records']))]['status'] = 'accepted'
            path.unlink()
            write_artifact(path, payload, immutable=True)
        dates = pd.date_range(stage.start - pd.Timedelta(days=240), stage.end)
        x = pd.DataFrame(1., index=dates, columns=list('AB'))
        return StageData(stage, {'close': x}, x.notna(), x.loc[stage.start:].notna(),
                         x.loc[stage.start:], str(stage.start), {'accounting_fingerprint': 'fixed'},
                         pd.DataFrame(), pd.DataFrame())

    def search(data, cfg, **kw):
        assert not any(e[1] in ('walk_forward_validation', 'walk_forward_promotion') for e in events)
        assert data.stage.start == pd.Timestamp('2024-04-01')
        assert data.stage.end == pd.Timestamp('2025-06-30')
        events.append(('search', cfg.seed))
        diag = {c.expression_id: {
            'baseline_incremental': {'kind': 'fixed_baseline'},
            'qualification': {'status': 'frozen', 'route': 'fixed_baseline', 'increment_required': False},
            'behavior_account_id': c.expression_id,
        } for c in candidates}
        return SearchResult(() if state['empty'] else candidates, (), 2, fitness_diagnostics=diag)

    def screen(c, data, cfg, context):
        rejected = data.stage.name == 'walk_forward_validation' and c.expression_id == rejected_id
        return {'status': 'rejected' if rejected else 'accepted',
                'reasons': ['screen failure'] if rejected else []}

    def dual(values, data, cfg, direction, start, end):
        r = pd.Series(np.resize([.001, -.0001], len(data.opens)), index=data.opens.index)
        return {name: {'returns': r, 'metrics': {'sharpe': 1.}}
                for name in ('all_costs', 'trading_net')}

    def joint(accounts, **kw):
        calls.append((dict(accounts), kw))
        assert len([e for e in events if e[0] == 'search']) == len(configs)
        assert kw['alpha'] == .05
        return {'records': {key: {'passed': True} for key in accounts},
                'hypothesis_count': len(accounts), 'status': 'complete' if accounts else 'no_candidates'}

    monkeypatch.setattr(bp, 'load_stage', load)
    monkeypatch.setattr(bp, 'search', search)
    monkeypatch.setattr(bp, 'evaluate_tree', lambda tree, features, eligible: features['close'])
    monkeypatch.setattr(bp, '_screen_chronological_candidate', screen)
    monkeypatch.setattr(bp, 'evaluate_dual_window', dual)
    monkeypatch.setattr(bp, 'simultaneous_mean_gate', joint)
    monkeypatch.setattr(bp, 'run_chronological_walk_forward', lambda *a, **kw: pytest.fail('Q4 must not be reused as an outer period'))

    def run(**kwargs):
        return bp.run_baseline_protocol('unused', root, base, first_outer='2025-10-01',
                                        last_outer='2025-12-31', search_configs=configs, **kwargs)
    return run, root, events, calls, candidates, state


def test_screen_failures_remain_in_single_pooled_test_without_refill(rig):
    run, root, events, calls, candidates, state = rig
    summary = read_verified_manifest(run())
    assert summary['outer_evaluation_performed'] is False
    assert len(calls) == 1 and len(calls[0][0]) == 4  # Two ledgers x two formulas, dedup across seeds.
    assert events.count(('load', 'walk_forward_validation')) == 1
    assert events.count(('load', 'walk_forward_promotion')) == 1
    gate = read_verified_manifest(root / 'controls_01/independent_gate.json')
    assert gate['stage_role'] == 'sole_independent_test'
    assert not gate['outer_evaluation_performed']
    a = next(v for k, v in gate['records'].items() if k.startswith(candidates[0].expression_id))
    assert a['status'] == 'rejected' and a['independent_evidence']['passed']
    assert 'screening quarter rejected' in ' '.join(a['reasons'])
    for arm in summary['arms'].values():
        detail = read_verified_manifest(arm['summary'])
        assert detail['shortlist_count'] == 2 and detail['selected_count'] == 1
        selected = next(iter(detail['certified_candidates'].values()))
        assert selected['expression_id'] == candidates[1].expression_id
        assert selected['direction'] == 1 and selected['score'] == list(candidates[1].score)


def test_empty_bank_completes_without_loading_later_prices(rig):
    run, root, events, calls, candidates, state = rig
    state['empty'] = True
    summary = read_verified_manifest(run())
    assert all(not v['passed'] and v['selected_count'] == 0 for v in summary['arms'].values())
    assert all(name == 'walk_forward_train' for event, name in events if event == 'load')
    gate = read_verified_manifest(root / 'controls_01/independent_gate.json')
    assert gate['joint_test']['status'] == 'no_candidates'
    assert gate['joint_test']['hypothesis_count'] == 0


def test_infeasible_calendar_fails_before_any_search(rig):
    run, root, events, calls, candidates, state = rig
    state['coverage'] = False
    with pytest.raises(ValueError, match='no search started'):
        run()
    assert not events and not calls


def test_screening_commitment_cannot_change_before_final_test(rig):
    run, root, events, calls, candidates, state = rig
    state['tamper'] = True
    with pytest.raises(ValueError, match='frozen screening changed'):
        run()
    assert not calls


def test_training_only_freezes_every_arm_and_never_loads_validation(rig, monkeypatch):
    from Genetic_Algorithm import baseline_protocol as bp
    run, root, events, calls, candidates, state = rig
    monkeypatch.setattr(bp, 'calibrate_evidence_gate', lambda **kw: pytest.fail('no final test in training-only mode'))
    summary = read_verified_manifest(run(stop_after_training=True, record_training_telemetry=True,
                                         total_backtest_limit=512))
    assert summary['status'] == 'training_complete' and summary['validation_outcomes_loaded'] is False
    assert read_verified_manifest(root / 'experiment.json')['signal_eligibility'] == 'closed_bar_quality_v1'
    assert len([e for e in events if e[0] == 'search']) == 2
    assert [name for event,name in events if event == 'load'] == ['walk_forward_train']
    assert len(summary['banks']) == 1 and not calls
    assert not (root/'controls_01/screening.json').exists()
    assert not (root/'controls_01/independent_gate.json').exists()
    assert len(list((root/'controls_01').glob('*.telemetry.jsonl'))) == 2
    bank=read_verified_manifest(root/'controls_01/candidate_bank.json')
    assert bank['status']=='frozen' and bank['entries']


@pytest.mark.parametrize('kind', ['interrupt', 'cycle_overrun'])
def test_training_failure_retains_exception_type_and_structured_details(rig, monkeypatch, kind):
    from Genetic_Algorithm import baseline_protocol as bp
    from Genetic_Algorithm.search_budget import ResearchCycleReservationExceeded
    run, root, events, calls, _, _ = rig
    details = {'candidate_id': 'synthetic', 'scope': 'search_calls',
               'reserved_calls': 2, 'actual_calls': 3}
    error = KeyboardInterrupt('synthetic stop') if kind == 'interrupt' else ResearchCycleReservationExceeded(details)
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(bp, 'search', fail)
    with pytest.raises(type(error)) as caught:
        run(stop_after_training=True)
    assert caught.value is error
    failure = read_verified_manifest(root / 'failure.json')
    assert failure['status'] == ('interrupted' if kind == 'interrupt' else 'failed')
    assert failure['error_type'] == type(error).__name__
    if kind == 'cycle_overrun':
        assert failure['details'] == details
    assert (root / 'status.txt').read_text().strip() == failure['status']
    assert not calls and all(name == 'walk_forward_train' for event, name in events if event == 'load')
