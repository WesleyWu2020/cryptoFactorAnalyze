"""Frozen feasible-region research credit never relaxes certification."""
from copy import deepcopy

import numpy as np
import pytest

from Genetic_Algorithm.research import VariationFeedback
from test_state_risk_learning import config as previous_config, records as previous_records
from test_temporal_decision_credit import decision_row


def config(**changes):
    return previous_config(**{'bounded_pareto_progress': True, 'reference_factor': 'GP_Factor',
        'return_correlation_limit': .6, 'position_overlap_limit': .7, **changes})


def records(status='measured'):
    data = previous_records()
    for name, quality, correlation, overlap in (
            ('parent', .078, .312, .387), ('child', .243, .353, .394)):
        record = data[name]
        record['absolute_quality'] = quality
        record['training_parameter_stability']['neighbor_absolute_objective_q25'] = quality
        record['reference_comparison'] = {'comparisons': [{'reference_id': 'frozen_library_factor',
            'too_similar': False, 'return_correlation': correlation, 'position_overlap': overlap}]}
    key = 'absolute_lower_bound' if status == 'absolute_measured' else 'delta'
    data['child']['variation_common_evidence'] = {
        'status': status, 'comparison_spec': {'anchor_id': 'frozen-strong'},
        'qualification_route': 'independent' if status == 'absolute_measured' else 'replacement',
        'platforms': {name: {key: value, 'scale': .001,
                            'accounts': {a: value for a in ('all_costs', 'trading_net')}}
                      for name, value in [('parent', -.00046), ('child', -.00027)]}}
    return data


def observed(data=None, *, cfg=None, row=None):
    feedback = VariationFeedback(cfg or config())
    feedback.observe([row or decision_row()], data or records())
    return feedback, feedback.report()['outcomes'][0]


@pytest.mark.parametrize('status', ['measured', 'absolute_measured'])
def test_small_redundancy_increase_inside_both_limits_earns_bounded_research_credit(status):
    _, outcome = observed(records(status))
    assert outcome['progress'] and 0 < outcome['progress_credit'] <= 1
    assert not outcome['productive'] and not outcome['incremental_novel_success']
    assert not outcome['redundancy_not_degraded']
    audit = outcome['bounded_progress']
    assert audit['feasible'] and audit['pareto_improved'] and not audit['rejection_reasons']
    assert audit['measurements'][0]['return_correlation_slack'] == pytest.approx(.247)
    assert audit['measurements'][0]['position_overlap_slack'] == pytest.approx(.306)
    assert audit['account_gains']['all_costs'] == pytest.approx(.00019)
    assert not outcome['research_credit_is_certification']


def test_default_off_reproduces_legacy_relative_novelty_rule():
    _, outcome = observed(cfg=config(bounded_pareto_progress=False))
    assert not outcome['progress'] and outcome['progress_credit'] == 0
    assert 'bounded_progress' not in outcome
    assert previous_config().bounded_pareto_progress is False


@pytest.mark.parametrize('dimension,bound', [('return_correlation', .6),
    ('return_correlation', -.6), ('position_overlap', .7)])
def test_absolute_limit_cannot_be_evaded_with_stale_too_similar_flag(dimension, bound):
    data = records()
    data['child']['reference_comparison']['comparisons'][0][dimension] = bound
    _, outcome = observed(data)
    assert not outcome['progress'] and outcome['progress_credit'] == 0
    assert any(reason.startswith('library_') for reason in outcome['bounded_progress']['rejection_reasons'])


@pytest.mark.parametrize('bad', ['missing_child', 'missing_parent', 'nan_corr', 'nan_overlap', 'null_corr',
    'missing_overlap', 'changed_reference', 'duplicate', 'elite_duplicate'])
def test_missing_nonfinite_or_incompatible_redundancy_is_not_progress(bad):
    data = records()
    own = data['child']['reference_comparison']['comparisons'][0]
    if bad == 'missing_child': data['child'].pop('reference_comparison')
    elif bad == 'missing_parent': data['parent'].pop('reference_comparison')
    elif bad == 'nan_corr': own['return_correlation'] = np.nan
    elif bad == 'nan_overlap': own['position_overlap'] = np.nan
    elif bad == 'null_corr': own['return_correlation'] = None
    elif bad == 'missing_overlap': own.pop('position_overlap')
    elif bad == 'changed_reference': own['reference_id'] = 'different_library_factor'
    elif bad == 'duplicate': own['too_similar'] = True
    else: data['child']['elite_selection'] = {'rejected': True}
    _, outcome = observed(data)
    assert not outcome['progress'] and outcome['progress_credit'] == 0
    assert outcome['bounded_progress']['rejection_reasons']


@pytest.mark.parametrize('bad', ['all_missing', 'one_missing', 'empty', 'duplicate'])
def test_every_library_identity_must_be_present_unique_and_comparable(bad):
    data = records()
    if bad == 'all_missing':
        for record in data.values():
            for row in record['reference_comparison']['comparisons']:
                row.pop('reference_id')
    elif bad == 'one_missing':
        data['parent']['reference_comparison']['comparisons'][0].pop('reference_id')
    elif bad == 'empty':
        data['child']['reference_comparison']['comparisons'][0]['reference_id'] = ''
    else:
        for record in data.values():
            rows = record['reference_comparison']['comparisons']
            rows.append(deepcopy(rows[0]))
    _, outcome = observed(data)
    assert not outcome['progress'] and outcome['progress_credit'] == 0
    assert 'incomparable_library_identities' in outcome['bounded_progress']['rejection_reasons']


@pytest.mark.parametrize('bad', ['missing_bound', 'nan_bound', 'nan_scale', 'negative_scale',
    'missing_ledger', 'nan_ledger', 'changed_costs'])
def test_incomplete_or_nonfinite_account_comparisons_never_receive_credit(bad):
    data = records(); own = data['child']['variation_common_evidence']['platforms']['child']
    if bad == 'missing_bound': own.pop('delta')
    elif bad == 'nan_bound': own['delta'] = np.nan
    elif bad == 'nan_scale': own['scale'] = np.nan
    elif bad == 'negative_scale': own['scale'] = -1.
    elif bad == 'missing_ledger': own['accounts'].pop('trading_net')
    elif bad == 'nan_ledger': own['accounts']['trading_net'] = np.nan
    else: data['parent']['profile']['fee_rate'] = .002
    _, outcome = observed(data)
    assert outcome['status'] == 'incomparable'
    assert not outcome['progress'] and outcome['progress_credit'] == 0


@pytest.mark.parametrize('bad', ['quality', 'time', 'one_ledger', 'funding', 'trading_loss', 'state_failure'])
def test_existing_quality_account_and_observed_risk_protections_remain(bad):
    data = records(); child = data['child']
    if bad == 'quality': child['training_parameter_stability']['neighbor_absolute_objective_q25'] = .01
    elif bad == 'time': child['temporal_state']['state_degradation_score'] = -2.
    elif bad == 'one_ledger': child['variation_common_evidence']['platforms']['child']['accounts']['trading_net'] = -.001
    elif bad == 'funding': child['three_day_accounts']['adverse_funding']['passed'] = False
    elif bad == 'trading_loss': child['three_day_accounts']['trading_net']['total_return'] = -.1
    else: child['temporal_state']['admission_status'] = 'failed'
    _, outcome = observed(data)
    assert not outcome['progress'] and outcome['progress_credit'] == 0
    assert not outcome['productive']


def test_quality_improvement_can_earn_credit_with_equal_dual_bounds_and_time():
    data = records(); child = data['child']; evidence = child['variation_common_evidence']
    evidence['platforms']['child'] = deepcopy(evidence['platforms']['parent'])
    child['temporal_state'] = deepcopy(data['parent']['temporal_state'])
    _, outcome = observed(data)
    assert outcome['progress'] and 0 < outcome['progress_credit'] <= 1
    assert outcome['bounded_progress']['credit_components']['quality'] > 0
    assert not outcome['productive']


def test_no_objective_improvement_receives_no_credit():
    data = records(); child = data['child']; parent = data['parent']
    child['absolute_quality'] = parent['absolute_quality']
    child['training_parameter_stability'] = deepcopy(parent['training_parameter_stability'])
    child['temporal_state'] = deepcopy(parent['temporal_state'])
    evidence = child['variation_common_evidence']
    evidence['platforms']['child'] = deepcopy(evidence['platforms']['parent'])
    _, outcome = observed(data)
    assert not outcome['progress']
    assert 'no_objective_improvement' in outcome['bounded_progress']['rejection_reasons']


@pytest.mark.parametrize('status', ['measured', 'absolute_measured'])
def test_research_credit_does_not_replace_base_or_neighbor_state_certification(status):
    data = records(status); child = data['child']; evidence = child['variation_common_evidence']
    key = 'delta' if status == 'measured' else 'absolute_lower_bound'
    evidence['platforms']['child'][key] = .001
    evidence['platforms']['child']['accounts'] = {a: .001 for a in ('all_costs', 'trading_net')}
    _, outcome = observed(data)
    assert outcome['progress'] and not outcome['productive']
    child['temporal_state']['admission_status'] = 'passed'
    child['cross_regime_selection'] = {'passed': True, 'status': 'passed'}
    _, outcome = observed(data)
    assert not outcome['productive']
    child['training_parameter_stability']['neighbor_state_stability_status'] = 'passed'
    _, outcome = observed(data)
    assert outcome['productive'] and outcome['progress_credit'] == 0


def test_unmatched_discovery_does_not_receive_fake_dual_credit():
    data = records(); data['child']['variation_common_evidence'] = {'status': 'independent_discovery'}
    _, outcome = observed(data)
    assert not outcome['progress'] and not outcome['productive']
    assert outcome['bounded_progress']['rejection_reasons'] == ['missing_measured_dual_platform']


def test_cache_hits_aliases_and_repeated_observations_do_not_multiply_credit():
    feedback = VariationFeedback(config()); data = records()
    feedback.observe([decision_row(first_evaluation=False)], data)
    assert not feedback.report()['outcomes']
    feedback.observe([decision_row(effective_offspring=False)], data)
    assert not feedback.report()['outcomes'][0]['progress']
    feedback, outcome = observed(data)
    before = deepcopy(feedback.report())
    feedback.observe([decision_row()], data)
    assert feedback.report() == before


def test_credit_reaches_frozen_route_operation_allocation():
    new, _ = observed()
    old, _ = observed(cfg=config(bounded_pareto_progress=False))
    new_weights = new.multipliers('redundancy', ['field', 'window'], route='replacement')
    old_weights = old.multipliers('redundancy', ['field', 'window'], route='replacement')
    assert new_weights['field'] > old_weights['field']
    assert new.multipliers('redundancy', ['field'], route='independent') == old.multipliers(
        'redundancy', ['field'], route='independent')
    report = new.report()
    assert report['research_progress_rule'] == 'bounded_pareto_v1'
    assert report['research_progress_credit_cap'] == 1.
