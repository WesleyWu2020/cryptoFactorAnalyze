"""Failure learning must remain separate from investment admission."""
import json
from pathlib import Path

import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest
from factor_common.research.ledger import BudgetExhausted, ResearchLedger
from factor_common.research.plan import freeze_plan
from factor_common.research import runner
from test_research_runner import frozen


def diagnostic_plan(tmp_path, h5_fixture, *, standalone=False, **changes):
    path, _ = frozen(tmp_path, h5_fixture)
    draft = json.loads(path.read_text())
    for key in ('sha256', 'snapshot', 'frozen_at', 'boundary', 'unseen_claim_permitted'):
        draft.pop(key, None)
    draft['skip_reference_on_statistical_reject'] = True
    if standalone:
        draft['budgets'] = {'formal_is': 0, 'label_looks': 1, 'oos': 0}
    draft['evidence']['mechanism'] = {
        'enabled': True, 'run_on_reject': True,
        'control_path': str(tmp_path / 'baseline.py'),
        'state_path': str(tmp_path / 'candidate.py'),
        'expected_sign': 1, 'minimum': 0., 'min_assets': 5,
        'support_statement': 'Positive candidate-minus-control slope in positive state',
        'competing_explanation': 'The baseline explains the same ranking',
        'diagnosis': {
            'question': 'Does the added ordering improve conditional prediction?',
            'failure_stage': 'prediction', 'registration': 'before_candidate_labels',
            'next_actions': {
                'SUPPORTED': 'Propose one candidate based on this prediction',
                'CONTRADICTED': 'Stop extending this specific prediction',
                'INCONCLUSIVE': 'Assess sample precision before another variant',
                'UNAVAILABLE': 'Repair measurement or obtain missing support',
            },
        },
    }
    draft.update(changes)
    path = tmp_path / 'diagnostic-plan.json'
    freeze_plan(draft, path)
    return path


def test_rejected_is_executes_only_registered_minimal_diagnostic(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture)
    monkeypatch.setattr(runner, 'is_failures', lambda *args: ['sharpe', 'correlation'])
    def no_incremental(*args, **kwargs):
        raise AssertionError('full incremental test must stay behind admission gates')
    monkeypatch.setattr(runner, 'incremental_sequence', no_incremental)
    result = runner.run_candidate(path, 'candidate', output_dir=tmp_path/'runs',
                                  ledger_path=tmp_path/'ledger.sqlite', plot=False)
    evidence = result['evidence_results']['mechanism']
    assert evidence['status'] != 'UNAVAILABLE'
    assert evidence['n_dates'] <= 5
    assert result['correlation']['status'] == 'UNAVAILABLE'
    assert result['stage_status'] == 'DIAGNOSTIC_ONLY'
    assert 'sharpe' in result['failures']
    assert result['evidence_results']['incremental']['status'] == 'UNAVAILABLE'
    assert result['query_counts'] == {'formal_is': 1, 'label_looks': 2, 'oos': 0}
    assert result['research_diagnosis']['next_action'] == evidence['next_action']
    assert Path(evidence['evidence_refs'][0]['path']).is_file()


def test_standalone_diagnostic_has_no_evaluation_or_reference_bank_and_reuses(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture, standalone=True)
    def forbidden(*args, **kwargs):
        raise AssertionError('diagnose must not perform investment evaluation or full-bank tests')
    monkeypatch.setattr(runner.FactorManager, 'evaluate', forbidden)
    monkeypatch.setattr(runner, 'correlation_diagnostics', forbidden)
    monkeypatch.setattr(runner, 'incremental_sequence', forbidden)
    ledger_path = tmp_path/'ledger.sqlite'
    result = runner.run_diagnostic(path, 'candidate', output_dir=tmp_path/'runs', ledger_path=ledger_path)
    assert result['phase'] == 'diagnostic'
    assert result['decision_class'] == result['stage_status'] == 'DIAGNOSTIC_ONLY'
    assert result['metrics'] == {}
    assert result['window']['as_of'] == '2024-01-12'
    assert result['query_counts'] == {'formal_is': 0, 'label_looks': 1, 'oos': 0}
    counts = ResearchLedger(ledger_path).counts('fixture_shared')
    assert runner.run_diagnostic(path, 'candidate', output_dir=tmp_path/'runs', ledger_path=ledger_path) == result
    assert ResearchLedger(ledger_path).counts('fixture_shared') == counts
    with pytest.raises(ValueError, match='IS|OOS'):
        runner.run_candidate(path, 'candidate', phase='oos', ledger_path=ledger_path, plot=False)


@pytest.mark.parametrize('invalid', ['no_actions', 'bad_stage', 'bad_policy', 'missing_source'])
def test_invalid_diagnostic_registration_stops_before_market_data(tmp_path, h5_fixture, invalid):
    path = diagnostic_plan(tmp_path, h5_fixture)
    draft = json.loads(path.read_text())
    for key in ('sha256', 'snapshot', 'frozen_at', 'boundary', 'unseen_claim_permitted'):
        draft.pop(key, None)
    mech = draft['evidence']['mechanism']
    if invalid == 'no_actions':
        mech['diagnosis']['next_actions'].pop('INCONCLUSIVE')
    elif invalid == 'bad_stage':
        mech['diagnosis']['failure_stage'] = 'anything'
    elif invalid == 'bad_policy':
        mech['run_on_reject'] = 'yes'
    else:
        mech['diagnosis']['registration'] = 'post_result_exploratory'
    with pytest.raises(ValueError, match='diagnos|run_on_reject'):
        freeze_plan(draft, tmp_path/'invalid.json')


def test_budget_is_reserved_before_standalone_provider_access(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture, standalone=True)
    plan = read_verified_manifest(path)
    ledger = ResearchLedger(tmp_path/'ledger.sqlite')
    ledger.register(plan['research_id'], plan['batch_id'], plan['sha256'], plan['budgets'])
    ledger.reserve(plan['research_id'], plan['batch_id'], 'already-used', 'price-root', 'probe', label_looks=1)
    def forbidden(*args, **kwargs):
        raise AssertionError('no provider before a successful reservation')
    monkeypatch.setattr(runner, 'FactorManager', forbidden)
    with pytest.raises(BudgetExhausted):
        runner.run_diagnostic(path, 'candidate', output_dir=tmp_path/'runs', ledger_path=ledger.path)


def test_standalone_computation_crash_is_charged_and_persisted(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture, standalone=True)
    def broken(*args, **kwargs):
        raise RuntimeError('synthetic signal error')
    monkeypatch.setattr(runner, '_values', broken)
    ledger_path = tmp_path/'ledger.sqlite'
    with pytest.raises(RuntimeError, match='synthetic signal error'):
        runner.run_diagnostic(path, 'candidate', output_dir=tmp_path/'runs', ledger_path=ledger_path)
    ledger = ResearchLedger(ledger_path)
    row = ledger.records('fixture_shared')[0]
    assert row['state'] == 'CRASH'
    assert ledger.counts('fixture_shared') == {'formal_is': 0, 'label_looks': 1, 'oos': 0}
    failure = read_verified_manifest(row['payload']['artifact_path'])
    assert failure['evidence_results']['mechanism']['status'] == 'UNAVAILABLE'
    assert failure['decision_class'] == 'IMPLEMENTATION_INVALID'


def test_mechanism_success_cannot_promote_a_formal_rejection(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture)
    draft = json.loads(path.read_text())
    for key in ('sha256', 'snapshot', 'frozen_at', 'boundary', 'unseen_claim_permitted'):
        draft.pop(key, None)
    draft['diagnostic_only'] = False
    draft['window'] = {'start': '2024-01-01', 'maturity_end': '2025-12-31'}
    path = tmp_path/'formal.json'
    freeze_plan(draft, path)
    monkeypatch.setattr(runner, 'is_failures', lambda *args: ['sharpe', 'correlation'])
    def supported(*args, **kwargs):
        return {'status': 'SUPPORTED', 'next_action': 'propose'}, []
    monkeypatch.setattr(runner, '_mechanism_diagnostic', supported)
    ledger_path = tmp_path/'ledger.sqlite'
    result = runner.run_candidate(path, 'candidate', output_dir=tmp_path/'runs',
                                  ledger_path=ledger_path, plot=False)
    assert result['stage_status'] == result['decision_class'] == 'STATISTICAL_REJECT'
    assert result['evidence_results']['mechanism']['status'] == 'SUPPORTED'
    with pytest.raises(ValueError, match='IS'):
        runner.run_candidate(path, 'candidate', phase='oos', ledger_path=ledger_path, plot=False)


def test_diagnostic_error_preserves_investment_failure(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture)
    monkeypatch.setattr(runner, 'is_failures', lambda *args: ['sharpe', 'correlation'])
    def broken(*args, **kwargs):
        raise RuntimeError('invalid diagnostic proxy')
    monkeypatch.setattr(runner, '_mechanism_diagnostic', broken)
    result = runner.run_candidate(path, 'candidate', output_dir=tmp_path/'runs',
                                  ledger_path=tmp_path/'ledger.sqlite', plot=False)
    assert 'sharpe' in result['failures']
    assert result['decision_class'] != 'IMPLEMENTATION_INVALID'
    assert result['evidence_results']['mechanism']['status'] == 'UNAVAILABLE'
    assert result['research_diagnosis']['status'] == 'UNAVAILABLE'
    rows = ResearchLedger(tmp_path/'ledger.sqlite').records('fixture_shared')
    assert rows[0]['state'] == 'DIAGNOSTIC_ONLY' and rows[1]['state'] == 'CRASH'


def test_empty_support_is_unavailable_and_takes_the_registered_action(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture, standalone=True)
    original = runner._values
    def negative_state(manager, source, start, end, **kwargs):
        return -abs(original(manager, source, start, end, **kwargs))
    monkeypatch.setattr(runner, '_values', negative_state)
    result = runner.run_diagnostic(path, 'candidate', output_dir=tmp_path/'runs',
                                   ledger_path=tmp_path/'ledger.sqlite')
    evidence = result['evidence_results']['mechanism']
    assert evidence['status'] == 'UNAVAILABLE'
    assert evidence['support']['finite_contrast_dates'] == 0
    assert result['research_diagnosis']['next_action'] == 'Repair measurement or obtain missing support'
    assert result['decision_class'] == 'DIAGNOSTIC_ONLY'


def test_diagnostic_cli_dispatches_only_the_is_learning_entry(monkeypatch, capsys):
    from scripts.factor_mine_research import main
    def diagnose(plan, candidate, **kwargs):
        assert plan == 'frozen.json' and candidate == 'candidate'
        return {'stage_status': 'DIAGNOSTIC_ONLY'}
    monkeypatch.setattr(runner, 'run_diagnostic', diagnose)
    assert main(['diagnose', 'frozen.json', '--candidate', 'candidate']) == 0
    assert json.loads(capsys.readouterr().out)['stage_status'] == 'DIAGNOSTIC_ONLY'


def test_post_result_diagnosis_uses_same_ledger_and_remaining_study_budget(tmp_path, h5_fixture):
    path = diagnostic_plan(tmp_path, h5_fixture)
    ledger_path = tmp_path/'ledger.sqlite'
    old = runner.run_candidate(path, 'candidate', output_dir=tmp_path/'runs',
                               ledger_path=ledger_path, plot=False)
    draft = json.loads(path.read_text())
    for key in ('sha256', 'snapshot', 'frozen_at', 'boundary', 'unseen_claim_permitted'):
        draft.pop(key, None)
    draft.update(batch_id='followup', budgets={'formal_is': 0, 'label_looks': 1, 'oos': 0})
    card = draft['evidence']['mechanism']['diagnosis']
    card.update(registration='post_result_exploratory', source_result={
        'path': old['artifact_path'], 'sha256': old['sha256']})
    followup = tmp_path/'followup.json'
    freeze_plan(draft, followup)
    with pytest.raises(ValueError, match='same research ledger'):
        runner.run_diagnostic(followup, 'candidate', ledger_path=tmp_path/'other.sqlite')
    result = runner.run_diagnostic(followup, 'candidate', output_dir=tmp_path/'runs', ledger_path=ledger_path)
    assert result['research_diagnosis']['registration'] == 'post_result_exploratory'
    assert ResearchLedger(ledger_path).counts('fixture_shared') == {'formal_is': 1, 'label_looks': 3, 'oos': 0}
    assert read_verified_manifest(old['artifact_path']) == old


def test_rank_preprocessing_cannot_turn_zero_events_into_positive_states(tmp_path, h5_fixture):
    path = diagnostic_plan(tmp_path, h5_fixture)
    draft = json.loads(path.read_text())
    for key in ('sha256', 'snapshot', 'frozen_at', 'boundary', 'unseen_claim_permitted'):
        draft.pop(key, None)
    state_path = tmp_path/'candidate.py'
    state_path.write_text(state_path.read_text().replace('"preprocessing": "none"', '"preprocessing": "mad_rank"'))
    with pytest.raises(ValueError, match='native preprocessing'):
        freeze_plan(draft, tmp_path/'rank-state.json')


def test_exhausted_extra_allowance_preserves_main_result_without_reading_diagnostic(tmp_path, h5_fixture, monkeypatch):
    path = diagnostic_plan(tmp_path, h5_fixture)
    plan = read_verified_manifest(path)
    ledger_path = tmp_path/'ledger.sqlite'
    ledger = ResearchLedger(ledger_path)
    ledger.register(plan['research_id'], plan['batch_id'], plan['sha256'], plan['budgets'])
    used = ledger.reserve(plan['research_id'], plan['batch_id'], 'prior-looks', 'price-root', 'probe', label_looks=3)
    ledger.finish(used, 'COMPLETE', {})
    monkeypatch.setattr(runner, 'is_failures', lambda *args: ['sharpe', 'correlation'])
    def forbidden(*args, **kwargs):
        raise AssertionError('diagnostic has no remaining budget')
    monkeypatch.setattr(runner, '_mechanism_diagnostic', forbidden)
    result = runner.run_candidate(path, 'candidate', output_dir=tmp_path/'runs', ledger_path=ledger_path, plot=False)
    assert 'sharpe' in result['failures']
    assert result['decision_class'] != 'IMPLEMENTATION_INVALID'
    assert result['query_counts']['label_looks'] == 1
    assert 'budget' in result['evidence_results']['mechanism']['limitations']


def test_diagnostic_semantic_log_does_not_claim_investment_gates_passed(tmp_path, h5_fixture):
    path = diagnostic_plan(tmp_path, h5_fixture, standalone=True)
    log = tmp_path/'semantic.jsonl'
    runner.run_diagnostic(path, 'candidate', output_dir=tmp_path/'runs',
                          ledger_path=tmp_path/'ledger.sqlite', semantic_log=log)
    row = json.loads(log.read_text())
    assert row['assessment_basis'] == 'is_mechanism_diagnostic'
    assert 'registered gates passed' not in row['conclusion']
    assert row['research_diagnosis']['status'] in row['conclusion']
