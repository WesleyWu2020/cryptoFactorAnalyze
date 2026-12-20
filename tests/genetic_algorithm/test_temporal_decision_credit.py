"""Time/state risk and credit for the policy that actually generated a child."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.cost_fitness import aggregate_cost_score, training_regime_check
from Genetic_Algorithm.research import VariationFeedback
from Genetic_Algorithm.temporal import temporal_state_evidence, temporal_training_admission
from test_route_account_search import absolute_records, qualify
from test_robust_exploration_guidance import row


def config(**changes):
    return replace(load_config('Genetic_Algorithm/configs/temporal_decision_3d_library.json'), **changes)


def context(dates, *, missing=False):
    state = pd.Series(np.arange(len(dates)) % 2, index=dates, dtype=float)
    if missing:
        state[:] = 0.
    return {'states': {k: state.copy() for k in ('volatility', 'beta', 'liquidity')},
            'thresholds': {k: .5 for k in ('volatility', 'beta', 'liquidity')}}


def dual(funded, trading=None):
    return {a: {'returns': r.copy(), 'positions': None} for a, r in (
        ('all_costs', funded), ('trading_net', funded if trading is None else trading))}


def evidence(concentration=.4, bound=2.):
    return dict(positive_quarter_profit_concentration=concentration,
                leave_best_quarter_out=dict(sharpe=2., total_return=.1),
                worst_quarter_return=.01, net_uncertainty=dict(lower_bound=2.),
                temporal_state={'robust_sharpe_lower_bound': bound, 'admission_status': 'passed'})


def metric():
    return dict(sharpe=4., total_return=.2, max_drawdown=.05)


def test_robust_score_keeps_concentration_penalty_once_after_envelope():
    c = config(); m = metric()
    stable, _ = aggregate_cost_score([m] * 3, m, c, 3, stability=evidence())
    concentrated, _ = aggregate_cost_score([m] * 3, m, c, 3, stability=evidence(.9))
    assert stable[0] == pytest.approx(2. - .05 - .03)
    assert stable[0] - concentrated[0] == pytest.approx(c.concentration_penalty * (.9 - .6))
    # The overwrite was also a bug when the new temporal feature was disabled.
    old = replace(c, temporal_robust_objective=False)
    a, _ = aggregate_cost_score([m] * 3, m, old, 3, stability=evidence())
    b, _ = aggregate_cost_score([m] * 3, m, old, 3, stability=evidence(.9))
    assert a[0] - b[0] == pytest.approx(stable[0] - concentrated[0])


def test_temporal_bound_limits_primary_in_sharpe_units_and_missing_is_not_zero():
    c = config(); m = metric()
    score, reasons = aggregate_cost_score([m] * 3, m, c, 3, stability=evidence(bound=-.2))
    assert score[0] == pytest.approx(-.2 - .05 - .03) and reasons
    e = evidence(); e.pop('temporal_state')
    with pytest.raises(ValueError, match='temporal robust objective evidence'):
        aggregate_cost_score([m] * 3, m, c, 3, stability=e)


def test_normalization_is_scale_invariant_and_uses_weaker_dual_account():
    c = config(); dates = pd.date_range('2024-04-01', '2024-12-31')
    r = pd.Series(np.random.default_rng(40).normal(.001, .003, len(dates)), index=dates)
    ctx = context(dates)
    a = temporal_state_evidence(dual(r), ctx, c)
    b = temporal_state_evidence(dual(r * 2), ctx, c)
    assert a['robust_sharpe_lower_bound'] == pytest.approx(b['robust_sharpe_lower_bound'])
    assert b['score'] == pytest.approx(2 * a['score'])
    assert a['normalization']['all_costs']['daily_mean_to_sharpe'] == pytest.approx(np.sqrt(365) / r.std(ddof=0))
    weak = temporal_state_evidence(dual(r, r - .003), ctx, c)
    assert weak['robust_sharpe_lower_bound'] < a['robust_sharpe_lower_bound']
    assert weak['admission_status'] == 'failed'


def test_loss_in_supported_quarter_cannot_be_hidden_by_pooled_profit_or_missing_state():
    c = config(); dates = pd.date_range('2024-04-01', '2024-12-31')
    r = pd.Series(np.random.default_rng(41).normal(.004, .001, len(dates)), index=dates)
    r.loc[:'2024-06-30'] -= .006
    assert r.mean() > 0
    e = temporal_state_evidence(dual(r), context(dates, missing=True), c)
    assert not e['full_state_coverage']
    assert any('2024Q2' in k for k in e['confirmed_loss_cells'])
    gate = temporal_training_admission(e)
    assert gate['status'] == 'failed' and not gate['research_only']


def test_uncertainty_and_missing_coverage_do_not_become_failure_or_certification():
    c = config(); dates = pd.date_range('2024-04-01', '2024-12-31')
    r = pd.Series(.00001 + .003 * (-1.) ** (np.arange(len(dates)) // 2), index=dates)
    e = temporal_state_evidence(dual(r), context(dates), c)
    assert e['full_state_coverage'] and e['uncertain_cells'] and not e['confirmed_loss_cells']
    gate = temporal_training_admission(e)
    assert gate['status'] == 'unverified' and gate['research_only']
    strong = r + .01
    e = temporal_state_evidence(dual(strong), context(dates, missing=True), c)
    assert temporal_training_admission(e)['status'] == 'unverified'
    e = temporal_state_evidence(dual(strong), context(dates), c)
    assert temporal_training_admission(e)['passed']


def test_shared_training_gate_combines_pooled_and_time_state_evidence(monkeypatch):
    import Genetic_Algorithm.cost_fitness as cf
    from types import SimpleNamespace
    from Genetic_Algorithm.config import Stage
    dates = pd.date_range('2024-04-01', '2024-12-31')
    r = pd.Series(np.random.default_rng(41).normal(.004, .001, len(dates)), index=dates)
    r.loc[:'2024-06-30'] -= .006
    data = SimpleNamespace(stage=Stage('walk_forward_train', '2024-01-01', '2024-12-31'))
    monkeypatch.setattr(cf, 'cross_regime_evidence', lambda *a, **k: {
        'status': 'passed', 'passed': True, 'observed_passed': True, 'unverified_states': {}})
    gate = training_regime_check(None, data, config(), 1, context(dates), dual=dual(r))
    assert gate['training_regimes']['passed'] and not gate['passed']
    assert gate['status'] == 'failed' and not gate['research_only']


def decision_row(**changes):
    return row(decision_context={'version': 1, 'route': 'replacement', 'operation': 'field',
        'failure_type': 'redundancy', 'parent_ids': ['parent'], 'generation': 3, 'batch_index': 1}, **changes)


def test_replacement_parent_independent_child_rewards_the_decision_pool():
    d = absolute_records(); qualify(d['parent'], 'replacement')
    f = VariationFeedback(config(reference_factor=None))
    before = f.multipliers('redundancy', ['field'], route='independent')
    f.observe([decision_row()], d)
    report = f.report(); o = report['outcomes'][0]
    assert o['productive'] and o['independent_novel_success']
    assert o['decision_route'] == 'replacement' and o['child_qualification_route'] == 'independent'
    assert report['records'][0]['failure_type'] == 'redundancy|replacement'
    assert f.multipliers('redundancy', ['field'], route='independent') == before
    assert report['credit_assignment'] == 'frozen_variation_decision_v1'


@pytest.mark.parametrize('kind', ['invalid', 'alias', 'nonpositive'])
def test_known_failures_without_child_qualification_return_to_original_pool(kind):
    d = absolute_records(); d['child'].pop('qualification')
    r = decision_row()
    if kind == 'invalid': d['child']['exploration_validity_passed'] = False
    if kind == 'alias': r['effective_offspring'] = False
    if kind == 'nonpositive': d['child']['exploration_score'][0] = -1.
    f = VariationFeedback(config(reference_factor=None)); f.observe([r], d)
    rec = f.report()['records'][0]; o = f.report()['outcomes'][0]
    assert rec['failure_type'] == 'redundancy|replacement' and rec['measured'] == 1
    assert o['decision_route'] == 'replacement' and o['child_qualification_route'] == 'unverified'
    assert not o['productive']


def test_delayed_outcome_keeps_original_context_despite_later_mutation():
    d = absolute_records(); r = decision_row()
    saved = deepcopy(d['child']['training_parameter_stability'])
    d['child'].pop('training_parameter_stability')
    f = VariationFeedback(config(reference_factor=None)); f.observe([r], d)
    assert f.report()['pending_outcomes'] == 1 and not f.report()['records']
    r['decision_context']['route'] = 'independent'
    qualify(d['parent'], 'independent')
    d['child']['training_parameter_stability'] = saved
    f.observe([], d)
    assert f.report()['records'][0]['failure_type'] == 'redundancy|replacement'
    f.observe([r], d)
    assert f.report()['records'][0]['measured'] == 1


def test_absent_context_is_unattributed_and_cache_hit_does_not_learn():
    f = VariationFeedback(config(reference_factor=None))
    f.observe([row()], absolute_records())
    assert not f.report()['records'] and f.report()['unattributed_outcomes'] == 1
    f = VariationFeedback(config(reference_factor=None))
    f.observe([decision_row(first_evaluation=False)], absolute_records())
    assert not f.report()['records'] and not f.report()['outcomes']


def test_sampling_freezes_actual_parents_operation_and_generation():
    from Genetic_Algorithm.evolution import _variation
    from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
    c = config(search_space='daily'); f = VariationFeedback(c)
    parent = Node('rolling_mean_available', (Node('taker_base_ratio'),), window=20)
    detail = {}
    _variation(parent, parent, np.random.default_rng(49), c, Counter(), detail, guidance={
        'exclude_ids': set(), 'failure_type': 'redundancy', 'feedback': f,
        'qualification_route': 'replacement', 'generation': 4, 'batch_index': 2})
    d = detail['decision_context']
    assert d['parent_ids'] == [expression_hash(parent)]
    assert d['operation'] == detail['operation'] and d['route'] == 'replacement'
    assert d['generation'] == 4 and d['batch_index'] == 2


def test_crossover_context_uses_actual_selected_mate():
    from Genetic_Algorithm.evolution import _variation, Candidate
    from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
    c = config(search_space='daily'); f = VariationFeedback(c)
    a, b, mate_tree = Node('taker_base_ratio'), Node('return_1d'), Node('range_relative')
    child = Node('rank', (mate_tree,))
    mate = Candidate(mate_tree, expression_hash(mate_tree), (1., 1., -1))
    detail = {}
    _variation(a, b, np.random.default_rng(49), c, Counter(), detail, guidance={
        'exclude_ids': set(), 'failure_type': 'quality', 'feedback': f,
        'qualification_route': 'independent', 'generation': 2, 'batch_index': 0,
        'fresh_choices': {'crossover': [child]},
        'fresh_mates': {('crossover', expression_hash(child)): mate}})
    assert detail['decision_context']['parent_ids'] == [expression_hash(a), mate.expression_id]


def test_unknown_temporal_risk_is_capped_and_known_losses_cannot_be_protected():
    from Genetic_Algorithm.research import ExplorationArchive, exploration_state_evidence
    from test_incremental_opportunities import candidate
    c = config(reference_factor=None); d = absolute_records()
    r = d['child']; r['temporal_state'] = {'admission_status': 'failed', 'score': .001}
    a = ExplorationArchive(c, d)
    assert not a._protection_evidence(candidate('child'))
    assert not a._select([candidate('child')], 4, 0)
    r['temporal_state']['admission_status'] = 'unverified'
    assert exploration_state_evidence(r, c)['research_only']
    items = [candidate(str(i), 10+i) for i in range(5)]
    d = {item.expression_id: deepcopy(r) for item in items}
    for i, record in enumerate(d.values()):
        record['position_membership_id'] = str(i)
    a = ExplorationArchive(c, d)
    assert len(a.update(items, 0, set(), 5)) <= c.state_evidence_exploration_capacity


@pytest.mark.parametrize('changes', [dict(temporal_state_selection=False),
    dict(state_evidence_selection=False), dict(required_execution_interval=3),
    dict(temporal_robust_objective=1), dict(variation_decision_credit=1),
    dict(route_aware_variation_feedback=False)])
def test_new_features_reject_incompatible_configuration(changes):
    with pytest.raises((ValueError, TypeError)):
        config(**changes)
