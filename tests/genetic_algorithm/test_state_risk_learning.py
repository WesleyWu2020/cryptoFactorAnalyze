"""Separated quality, joint state-risk evidence and bounded graded learning."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.cost_fitness import aggregate_cost_score, parameter_admission
from Genetic_Algorithm.research import VariationFeedback, parameter_decision, exploration_platform
from Genetic_Algorithm.temporal import (temporal_state_evidence, temporal_training_admission,
    selection_time_score, _joint_state_losses)
from test_temporal_decision_credit import context, dual, evidence, metric, decision_row
from test_route_account_search import absolute_records


def config(**changes):
    return replace(load_config('Genetic_Algorithm/configs/state_risk_learning_3d_library.json'), **changes)


def records():
    d = absolute_records()
    for key, r in d.items():
        r['absolute_quality'] = 1.
        r['exploration_score'] = [-4., 0., -2]  # A mixed/historical score is not a research gate.
        r['training_parameter_stability']['neighbor_absolute_objective_q25'] = 1.
        r['three_day_accounts'] = {'all_costs': {'total_return': .1},
            'trading_net': {'total_return': .1, 'sharpe': 1.}, 'adverse_funding': {'passed': True}}
        r['temporal_state'] = {'score': -.001, 'state_degradation_score': -.8 if key == 'child' else -1.2,
                               'admission_status': 'unverified'}
        r['cross_regime_selection'] = {'passed': False, 'status': 'unverified', 'research_only': True}
    own = d['child']['variation_common_evidence']['platforms']
    own['child'] = deepcopy(own['parent'])  # Same dual bounds, only state robustness improves.
    return d


def test_conditional_uncertainty_does_not_overwrite_global_quality():
    c = config(); m = metric(); s = evidence(bound=-2.)
    s['temporal_state']['admission_status'] = 'unverified'
    score, reasons = aggregate_cost_score([m] * 3, m, c, 3, stability=s)
    assert score[0] == pytest.approx(2. - .05 - .03)
    assert not reasons and not s['objective_components']['temporal_bound_used']
    old, _ = aggregate_cost_score([m] * 3, m, replace(c, state_risk_separation=False,
        graded_exploration_feedback=False), 3, stability=evidence(bound=-2.))
    assert old[0] < 0


def test_known_state_failure_still_blocks_admission_with_positive_quality():
    s = evidence(bound=-2.); s['temporal_state']['admission_status'] = 'failed'; m = metric()
    score, reasons = aggregate_cost_score([m] * 3, m, config(), 3, stability=s)
    assert score[0] > 0 and 'training time/state cells show confirmed losses' in reasons
    assert not s['objective_components']['quality_reasons']


def test_joint_risk_preserves_duplicate_hypothesis_dependence_and_reproducibility():
    c = config(evidence_bootstrap_repeats=99); dates = pd.date_range('2024-04-01', '2024-06-30')
    x = pd.Series(np.random.default_rng(28).normal(.0001, .005, len(dates)), index=dates)
    cell = {'returns': -x, 'weights': pd.Series(1., index=dates)}
    a = _joint_state_losses({'one': cell}, c)
    b = _joint_state_losses({'one': cell, 'same': deepcopy(cell)}, c)
    assert a['records']['one']['adjusted_tail_probability'] == b['records']['one']['adjusted_tail_probability']
    assert b == _joint_state_losses({'one': cell, 'same': deepcopy(cell)}, c)
    assert not b['independent_test'] and b['training_only']


def test_one_standard_error_loss_is_not_joint_confirmation():
    from Genetic_Algorithm.baselines import mean_evidence
    c = config(evidence_bootstrap_repeats=199); dates = pd.date_range('2024-04-01', '2024-06-30')
    x = pd.Series(np.random.default_rng(54).normal(0., .005, len(dates)), index=dates)
    x -= x.mean(); se = mean_evidence(x, lags=c.net_hac_lags)['standard_error']
    x += 1.2 * se  # Negative cell mean would exceed the old one-SE loss criterion.
    gate = _joint_state_losses({'cell_loss': {'returns': -x, 'weights': pd.Series(1., index=dates)}}, c)
    assert not gate['records']['cell_loss']['passed']


def test_material_loss_overrides_missing_coverage_and_joint_unknowns():
    c = config(evidence_bootstrap_repeats=99); dates = pd.date_range('2024-04-01','2024-12-31')
    r = pd.Series(np.random.default_rng(2).normal(.003,.001,len(dates)),index=dates)
    r.loc[:'2024-06-30'] -= .008
    e = temporal_state_evidence(dual(r), context(dates,missing=True), c)
    assert e['coverage_insufficient'] and e['admission_status']=='failed'
    assert any(v.get('material_loss') for v in e['cells'].values())
    assert not temporal_training_admission(e)['research_only']


def test_small_cell_material_loss_does_not_hide_behind_statistical_sample_requirement():
    c=config(evidence_bootstrap_repeats=99);dates=pd.date_range('2024-04-01','2024-12-31')
    r=pd.Series(.003+.0002*np.sin(np.arange(len(dates))),index=dates)
    r.iloc[:20]=-.02
    ctx=context(dates,missing=True)
    for state in ctx['states'].values():state.iloc[:20]=1.
    e=temporal_state_evidence(dual(r),ctx,c)
    cell=e['cells']['all_costs:2024Q2:volatility_high']
    assert cell['days']==20 and cell['status']=='unverified' and cell['material_loss']
    assert e['admission_status']=='failed'


def test_state_selection_uses_relative_point_estimate_without_uncertainty_double_penalty():
    c=config(evidence_bootstrap_repeats=99);dates=pd.date_range('2024-04-01','2024-12-31')
    r=pd.Series(np.random.default_rng(8).normal(.002,.002,len(dates)),index=dates)
    a=temporal_state_evidence(dual(r),context(dates),c)
    b=temporal_state_evidence(dual(r*2),context(dates),c)
    assert selection_time_score({'temporal_state':a})==a['state_degradation_score']
    assert a['state_degradation_score']==pytest.approx(b['state_degradation_score'])
    assert a['robust_score_units']!='daily_mean_return'
    assert a['joint_loss_evidence']['multiple_comparisons_scope'].endswith('not across GA searches')


def test_unknown_state_with_positive_absolute_quality_gets_bounded_learning_not_admission():
    d=records();c=config(reference_factor=None)
    decision=parameter_decision('child',['parent'],d,d['child']['variation_common_evidence'],c,base_eligible=True)
    assert decision['purpose']=='learning_progress' and decision['state_gain']==pytest.approx(.4)
    assert decision['absolute_gain']==0 and decision['quality']==1.
    assert 0<decision['state_progress_credit']<=1
    assert exploration_platform(d['child'],c)['status']=='passed'


def test_negative_state_score_improvement_earns_research_credit_without_discovery_reward():
    d=records();f=VariationFeedback(config(reference_factor=None));f.observe([decision_row()],d)
    o=f.report()['outcomes'][0]
    assert o['progress'] and 0<o['progress_credit']<=1
    assert not o['productive'] and not o['independent_novel_success']
    assert o['decision_route']=='replacement' and o['child_qualification_route']=='independent'
    assert o['state_gain']==pytest.approx(.4) and not o['research_credit_is_certification']


@pytest.mark.parametrize('bad',['missing_quality','negative_quality','invalid','loss','funding','trading_loss'])
def test_graded_learning_never_rescues_invalid_losing_or_severely_exposed_candidates(bad):
    d=records();r=d['child'];c=config(reference_factor=None)
    if bad=='missing_quality':r.pop('absolute_quality')
    if bad=='negative_quality':r['absolute_quality']=-.1
    if bad=='invalid':r['exploration_validity_passed']=False
    if bad=='loss':r['temporal_state']['admission_status']='failed'
    if bad=='funding':r['three_day_accounts']['adverse_funding']['passed']=False
    if bad=='trading_loss':r['three_day_accounts']['trading_net']['total_return']=-.1
    out=parameter_decision('child',['parent'],d,r['variation_common_evidence'],c)
    assert out['purpose']=='skip'
    f=VariationFeedback(c);f.observe([decision_row()],d)
    assert not f.report()['outcomes'][0]['productive']
    assert not f.report()['outcomes'][0]['progress']


def test_deteriorating_dual_account_cannot_earn_state_progress_credit():
    d=records();d['child']['variation_common_evidence']['platforms']['child']['accounts']['trading_net']-=.001
    f=VariationFeedback(config(reference_factor=None));f.observe([decision_row()],d)
    assert not f.report()['outcomes'][0]['progress']


def test_pending_parameter_evidence_remains_pending_without_zero_reward():
    d=records();d['child'].pop('training_parameter_stability')
    f=VariationFeedback(config(reference_factor=None));f.observe([decision_row()],d)
    assert f.report()['pending_outcomes']==1 and not f.report()['records']


def test_success_still_requires_both_base_and_neighbor_state_certification():
    d=records();r=d['child']
    r['temporal_state']['admission_status']='passed'
    r['cross_regime_selection']={'passed':True,'status':'passed'}
    c=config(reference_factor=None);f=VariationFeedback(c);f.observe([decision_row()],d)
    assert not f.report()['outcomes'][0]['productive']
    r['training_parameter_stability']['neighbor_state_stability_status']='passed'
    f=VariationFeedback(c);f.observe([decision_row()],d)
    assert f.report()['outcomes'][0]['productive']


def test_new_configuration_changes_only_the_two_declared_features():
    from dataclasses import asdict
    old=asdict(load_config('Genetic_Algorithm/configs/temporal_decision_3d_library.json'))
    new=asdict(config())
    assert {k for k in old if old[k]!=new[k]}=={'state_risk_separation','graded_exploration_feedback'}


@pytest.mark.parametrize('bad',['dates','mask','quarter','nonfinite'])
def test_conditional_loss_test_rejects_invalid_cell_inputs(bad):
    from Genetic_Algorithm.evidence import simultaneous_conditional_loss_gate
    dates=pd.date_range('2024-04-01','2024-06-30')
    r=pd.Series(np.sin(np.arange(len(dates)))*.002,index=dates);w=pd.Series(1.,index=dates)
    if bad=='dates':w=w.iloc[1:]
    if bad=='mask':w.iloc[0]=2
    if bad=='quarter':r=pd.concat([r,pd.Series([.001],index=[pd.Timestamp('2024-07-01')])]);w=pd.Series(1.,index=r.index)
    if bad=='nonfinite':r.iloc[0]=np.nan
    with pytest.raises(ValueError):
        simultaneous_conditional_loss_gate({'bad':{'returns':r,'weights':w}},repeats=99)


def test_absolute_parameter_platform_can_pass_while_state_certification_is_unknown():
    c=config();e={'applicable':True,'penalty_units':0.,'absolute_positive_fraction':1.,
        'neighbor_absolute_objective_q25':.8,'all_absolute_neighbors_valid':True,
        'neighbor_state_stability_status':'unverified'}
    score,eligible,reasons=parameter_admission((1.,1.,-2),True,(),e,c)
    assert score[0]==.8 and not eligible and reasons
    assert e['absolute_stability_status']=='passed' and e['admission_status']=='rejected'


@pytest.mark.parametrize('changes',[dict(state_risk_separation=False),dict(state_risk_separation=1),
    dict(graded_exploration_feedback=1),dict(variation_decision_credit=False),dict(separate_parameter_evidence=False)])
def test_incompatible_feature_configuration_is_rejected(changes):
    with pytest.raises((ValueError,TypeError)):config(**changes)
