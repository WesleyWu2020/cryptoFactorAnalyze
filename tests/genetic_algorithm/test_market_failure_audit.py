from scripts.audit_ga_market_failures import diagnostic_funnel,record_flags

from copy import deepcopy
import io
import json
from pathlib import Path

import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.discovery_audit import (
    training_arm_audit, training_budget_audit, training_parent_audit,
)
from scripts.audit_ga_market_failures import audit_training, write_training_review


def sample():
    return {'absolute_quality':1.,'exploration_validity_passed':True,'absolute_quality_reasons':[],
        'reference_comparison':{'comparisons':[{'too_similar':False}]},
        'qualification':{'route':'replacement','status':'frozen','increment_required':True},
        'baseline_incremental':{'passed':False},
        'temporal_state':{'full_state_coverage':True,'risk_status':'no_confirmed_loss',
                          'confirmed_loss_cells':[],'admission_status':'unverified'},
        'training_parameter_stability':{'absolute_stability_status':'passed','applicable':True,
                                        'neighbor_state_stability_status':'unverified'}}


def test_failed_replacement_delta_is_not_absolute_parameter_failure():
    r=sample();r['reasons']=['stability-adjusted objective is not positive']
    flags=record_flags(r)
    assert flags['absolute_parameter_pass'] and not flags['route_increment_satisfied']
    summary=diagnostic_funnel({'a':r})
    assert summary['positive_parameter_status']=={'passed':1}
    assert summary['ordered_counts']['low_library_similarity']==1
    assert summary['ordered_counts']['route_increment_satisfied']==0


def test_unchecked_parameter_and_uncertain_profit_are_not_confirmed_losses():
    r=sample();r.pop('training_parameter_stability');r['baseline_incremental']['passed']=True
    x=diagnostic_funnel({'a':r})
    assert x['positive_parameter_status']=={'unchecked':1}
    assert x['positive_risk_status']=={'no_confirmed_loss':1}
    assert x['positive_time_status']=={'unverified':1}
    assert x['ordered_counts']['no_confirmed_state_loss']==1
    assert x['ordered_counts']['absolute_parameter_pass']==0


def test_unknown_reference_does_not_masquerade_as_low_correlation():
    r=sample();r.pop('reference_comparison')
    assert not record_flags(r)['low_library_similarity']


def test_independent_route_does_not_require_increment():
    r=sample();r['qualification']={'route':'independent','status':'frozen','increment_required':False}
    flags=record_flags(r)
    assert flags['route_increment_satisfied'] and flags['no_confirmed_state_loss']
    assert not flags['complete_time_state_profit_certificate']


def training_fixture(tmp_path):
    root = tmp_path / 'history'
    configs = {
        'fixed_baselines': {'seed': 1, 'search_strategy': 'baseline', 'route_aware_parent_budget': False},
        'genetic_parent_legacy_s1': {'seed': 1, 'search_strategy': 'genetic', 'route_aware_parent_budget': False},
        'genetic_parent_strict_s1': {'seed': 1, 'search_strategy': 'genetic', 'route_aware_parent_budget': True},
        'random_s1': {'seed': 1, 'search_strategy': 'random', 'route_aware_parent_budget': False},
    }
    plan = {'kind': 'explicit_calendar_independent_evidence_v1', 'uses_2026': False,
            'runtime_snapshot_sha256': 'runtime', 'input_snapshot_sha256': 'input',
            'folds': [{'train': {'end': '2025-06-30'}}], 'arms': configs,
            'reference_library': {'factors': [{'identifier': 'reference'}]}}
    top = {'kind': 'parent_budget_market_pilot_v1', 'uses_2026': False,
           'runtime_sha256': 'runtime', 'inputs_sha256': 'input', 'market_searches': len(configs)}
    write_artifact(root / 'experiment.json', top, immutable=True)
    write_artifact(root / 'market/experiment.json', plan, immutable=True)
    positive = sample()
    positive.update(direction=1, position_membership_id='same-position', behavior_account_id='same-behavior',
                    training_backtest_calls=9, full_training_period={'end': '2025-06-30'})
    positive['qualification'] = {'route': 'independent', 'status': 'frozen', 'increment_required': False}
    positive['reference_comparison'] = {'comparisons': [{'reference_id': 'reference', 'too_similar': False}]}
    observed = {
        'fingerprint': 'training-context', 'fitness': {'base': deepcopy(positive), 'new': deepcopy(positive),
            'alias': {'reasons': ['exact training rank alias before backtest'], 'training_backtest_calls': 0}},
        'candidates': [], 'pending_candidates': [{'expression_id': 'new', 'direction': 1}],
        'generations': [{'generation': 0, 'variation_lineage': [
            {'child': 'new', 'parents': ['base'], 'parent_pool_classes': ['research'],
             'first_evaluation': True, 'effective_offspring': False}]}],
        'research': {
            'backtest_budget': {'training_only': True, 'limit': 10, 'used': 6, 'actual_calls': 6,
                'budget_scope': 'new_search_calls; preparation charged separately', 'preparation_used': 0,
                'preparation_limit': 10, 'preparation_calls_by_category': {},
                'calls_by_category': {'parent_variation': 3, 'parameter_neighbors': 2, 'training_regime_checks': 1}},
            'baseline_search': {'records': [{'expression_id': 'base'}]},
            'search_strategy': {'proposal_expression_ids': [], 'stop_reason': 'fixture_stop'},
            'parent_pool_policy': {'actual_parent_uses': {'research': 1}, 'repair_uses_per_generation': 1},
        },
    }
    for arm in configs:
        row = deepcopy(observed)
        if 'strict' in arm:
            row['generations'][0]['variation_lineage'][0]['parent_budget_evidence'] = [
                {'main_budget_eligible': True, 'reasons': []}]
        write_artifact(root / f'market/controls_01/observed_{arm}.json', row, immutable=True)
    return root, observed, configs


def test_training_audit_reads_only_allowlisted_sources_and_does_not_mutate_them(tmp_path, monkeypatch):
    root, _, configs = training_fixture(tmp_path)
    expected = {root / 'experiment.json', root / 'market/experiment.json'} | {
        root / f'market/controls_01/observed_{arm}.json' for arm in configs}
    before = {path: path.read_bytes() for path in expected}
    # These files must not be opened even if present. A calibrated final gate is not needed.
    for name in ('summary.json', 'market/summary.json', 'market/controls_01/candidate_bank.json',
                 'market/controls_01/screening.json', 'market/controls_01/independent_gate.json', '2026_returns.json'):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('FORBIDDEN')
    real_open, opened = io.open, []

    def guarded_open(file, mode='r', *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).resolve().is_relative_to(root):
            path = Path(file).resolve()
            assert path in expected, f'forbidden input: {path}'
            assert not any(flag in mode for flag in 'wax+'), 'historical input mutation'
            opened.append(path)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, 'open', guarded_open)
    output = tmp_path / 'audit/audit.json'
    audit_training(root, output)
    write_training_review(output, output.with_name('review.md'))
    result = read_verified_manifest(output)
    assert set(opened) == expected
    assert result['physical_training_call_total'] == 24
    assert result['new_backtest_calls'] == 0 and not result['validation_outcomes_loaded']
    assert set(result['strict_legacy_configuration_differences']['genetic_parent_strict_s1']) == {'route_aware_parent_budget'}
    assert all(path.read_bytes() == data for path, data in before.items())
    with pytest.raises(FileExistsError):
        audit_training(root, output)


def test_missing_identities_and_legacy_evidence_are_not_zero_or_reconstructed(tmp_path):
    _, observed, configs = training_fixture(tmp_path)
    result = training_arm_audit(observed, configs['genetic_parent_legacy_s1'], {'reference'})
    assert result['new_identities']['formula_direction'] == {
        'observations_with_identity': 1, 'unique': 1, 'missing': 1}
    assert result['new_exact_aliases_of_fixed'] == {'position_membership': 1, 'behavior_account': 1}
    assert result['parents']['decision_time_evidence']['decision_evidence_UNAVAILABLE'] == 1
    assert result['cycle']['actual_calls'] is None
    assert result['budget']['certified_cache_hits'] is None
    assert result['candidate_call_attribution']['sum'] == 18  # Copied attribution is not six physical calls.
    assert result['new_funnel']['positive_statuses']['time_state_status'] == {'unverified': 1}
    assert result['selections']['certified']['new_count'] == 0
    assert result['selections']['pending']['new_count'] == 1
    new = next(r for r in result['records'] if r['expression_id'] == 'new')
    assert new['absolute_parameter_status'] == 'passed'
    assert not new['flags']['complete_time_state_profit_certificate']


@pytest.mark.parametrize('field,value', [('actual_calls', 7), ('used', 11), ('preparation_used', 2)])
def test_training_budget_rejects_broken_accounting(tmp_path, field, value):
    _, observed, _ = training_fixture(tmp_path)
    budget = observed['research']['backtest_budget']
    budget[field] = value
    with pytest.raises(ValueError):
        training_budget_audit(budget)


def test_nested_cycle_and_pair_costs_do_not_double_charge(tmp_path):
    _, observed, configs = training_fixture(tmp_path)
    r = observed['research']
    r['backtest_budget']['calls_by_category'] = {'pair_discovery': 3, 'parameter_neighbors': 2, 'training_regime_checks': 1}
    r['research_cycle_budget'] = {'actual_calls': 4}
    r['pair_discovery'] = {'actual_base_account_calls': 3, 'base_account_call_cap': 3, 'calls_by_expression': {'alias': 3}}
    result = training_arm_audit(observed, configs['genetic_parent_legacy_s1'], {'reference'})
    assert result['budget']['actual_calls'] == 6
    assert result['cycle']['actual_calls'] == 4
    r['pair_discovery']['actual_base_account_calls'] = 4
    with pytest.raises(ValueError, match='pair subbudget'):
        training_arm_audit(observed, configs['genetic_parent_legacy_s1'], {'reference'})


def test_partial_reference_evidence_does_not_pass_library_gate(tmp_path):
    _, observed, configs = training_fixture(tmp_path)
    result = training_arm_audit(observed, configs['genetic_parent_legacy_s1'], {'reference', 'missing'})
    assert result['new_funnel']['positive_statuses']['library_status'] == {'UNAVAILABLE': 1}
    assert result['new_funnel']['ordered_counts']['low_library_similarity'] == 0


def test_parent_quota_uses_all_proposals_not_only_paid_or_first_evaluations(tmp_path):
    _, observed, _ = training_fixture(tmp_path)
    line = {'child': 'alias', 'parents': ['base'], 'parent_pool_classes': ['repair'],
            'first_evaluation': False, 'parent_budget_evidence': [{'main_budget_eligible': False, 'reasons': ['library_duplicate']}]}
    observed['generations'][0]['variation_lineage'] = [deepcopy(line), deepcopy(line)]
    result = training_parent_audit(observed)
    assert result['all_proposal_parent_classes'] == {'repair': 2}
    assert result['first_evaluated_children'] == 0
    assert len(result['repair_quota_violations']) == 1
    assert result['repair_reason_contributions'] == {'library_duplicate': 2}


@pytest.mark.parametrize('failure', ['hash', 'late_evidence', 'extra_config_change', 'context'])
def test_training_audit_rejects_tampering_or_invalid_comparison(tmp_path, failure):
    root, observed, _ = training_fixture(tmp_path)
    path = root / 'market/controls_01/observed_genetic_parent_strict_s1.json'
    data = read_verified_manifest(path)
    if failure == 'hash':
        data['evaluations'] = 999  # Write stale hash deliberately.
        path.write_text(json.dumps(data))
    else:
        if failure == 'late_evidence':
            data['fitness']['new']['baseline_incremental'] = {'accounting_period': {'end': '2025-07-01'}}
        elif failure == 'context':
            data['fingerprint'] = 'other-data'
        elif failure == 'extra_config_change':
            path = root / 'market/experiment.json'
            data = read_verified_manifest(path)
            data['arms']['genetic_parent_strict_s1']['seed'] = 2
        path.unlink()
        write_artifact(path, data, immutable=True)
    with pytest.raises(ValueError):
        audit_training(root, tmp_path / 'audit/audit.json')


def test_training_audit_cannot_write_into_original_run(tmp_path):
    root, _, _ = training_fixture(tmp_path)
    with pytest.raises(ValueError, match='outside historical'):
        audit_training(root, root / 'new_audit.json')


def test_missing_declared_seed_cannot_silently_disappear(tmp_path):
    root, _, _ = training_fixture(tmp_path)
    (root / 'market/controls_01/observed_random_s1.json').unlink()
    with pytest.raises(FileNotFoundError):
        audit_training(root, tmp_path / 'audit/audit.json')
