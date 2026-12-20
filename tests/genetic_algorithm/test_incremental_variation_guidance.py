"""Common-account rewards, local causal edits, and actual-cost search limits."""
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.baselines import (common_feedback_evidence, comparison_spec,
                                        register_comparison, remember_feedback_account)
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count
from Genetic_Algorithm.evolution import _semantic_valid, _variation, local_edits, search, context_roles
from Genetic_Algorithm.research import VariationFeedback
from Genetic_Algorithm.search_budget import accounting_budget, charge_backtest, BacktestBudgetExhausted, current_budget
from test_baseline_evidence import panel
from test_robust_exploration_guidance import cfg as old_cfg, platform, row


def cfg(**changes):
    return old_cfg(**dict({'incremental_variation_feedback': True, 'mechanism_local_variation': True}, **changes))


def feedback_records(child_delta=-.002, parent_delta=-.001, child_quality=2., parent_quality=1.):
    d = {'parent': platform(parent_quality, q25=parent_quality),
         'child': platform(child_quality, q25=child_quality)}
    d['child']['variation_common_evidence'] = {
        'status': 'measured', 'comparison_spec': {'anchor_id': 'frozen-strong'},
        'platforms': {'child': {'delta': child_delta, 'scale': .001,
                               'accounts': {k: child_delta for k in ('all_costs', 'trading_net')}},
                      'parent': {'delta': parent_delta, 'scale': .001,
                                 'accounts': {k: parent_delta for k in ('all_costs', 'trading_net')}}}}
    return d


def test_quality_only_improvement_cannot_reward_the_wrong_evolution_target():
    f = VariationFeedback(cfg(reference_factor=None))
    f.observe([row(failure_type='parameter')], feedback_records())
    outcome = f.report()['outcomes'][0]
    assert outcome['robust_improved'] and not outcome['productive'] and not outcome['progress']
    assert f.report()['records'][0]['progress_credit'] == 0


def test_negative_increment_progress_is_limited_and_never_counted_as_success():
    f = VariationFeedback(cfg(reference_factor=None))
    f.observe([row()], feedback_records(child_delta=-.0005))
    o = f.report()['outcomes'][0]
    assert o['progress'] and 0 < o['progress_credit'] <= 1 and not o['productive']
    assert not o['incremental_novel_success']


@pytest.mark.parametrize('bad', ['quality', 'time', 'redundancy', 'one_account'])
def test_increment_progress_cannot_hide_other_objective_regression(bad):
    f = VariationFeedback(cfg(reference_factor='GP_Factor'))
    d = feedback_records(child_delta=-.0005)
    for record in d.values():
        record['reference_comparison'] = {'comparisons': [{'too_similar': False, 'return_correlation': .3, 'position_overlap': .3}]}
    if bad == 'quality':
        d['child']['training_parameter_stability']['neighbor_absolute_objective_q25'] = .2
    elif bad == 'time':
        d['child']['temporal_state']['score'] = -.01
    elif bad == 'redundancy':
        d['child']['reference_comparison']['comparisons'][0]['return_correlation'] = .5
    else:
        d['child']['variation_common_evidence']['platforms']['child']['accounts']['trading_net'] = -.002
    f.observe([row()], d)
    assert not f.report()['outcomes'][0]['progress']


def test_measured_low_redundancy_positive_dual_platform_is_success():
    f = VariationFeedback(cfg(reference_factor=None))
    f.observe([row()], feedback_records(child_delta=.001))
    assert f.report()['outcomes'][0]['productive']
    assert f.report()['records'][0]['incremental_novel_successes'] == 1
    assert f.report()['records'][0]['measured'] == 1


@pytest.mark.parametrize('gate', ['parameter', 'regime'])
def test_known_training_gate_failure_cannot_be_counted_as_incremental_success(gate):
    f = VariationFeedback(cfg(reference_factor=None))
    d = feedback_records(child_delta=.001)
    if gate == 'parameter':
        d['child']['reasons'] = ['training neighboring parameters lack positive net stability']
    else:
        d['child']['cross_regime_selection'] = {'passed': False}
    f.observe([row()], d)
    assert not f.report()['outcomes'][0]['productive']


def accounts_fixture():
    c = cfg(reference_factor=None)
    data = panel(); data.audit['accounting_fingerprint'] = 'same-training-account'
    parent = Node('taker_base_ratio')
    child = Node('rolling_median_available', (parent,), window=20)
    ids = [expression_hash(t) for t in (parent, child)]
    index = pd.date_range('2024-04-01', '2024-12-31')
    base = pd.Series(np.random.default_rng(2).normal(.001, .01, len(index)), index=index)
    data.baseline_evidence.update(ready=False, fixed_ids={ids[0]}, comparison_accounts={})
    dual = lambda r: {k: {'returns': r.copy()} for k in ('all_costs', 'trading_net')}
    register_comparison(parent, dual(base), data, c, 1)
    data.baseline_evidence['ready'] = True
    for tree, r in [(parent, base), (child, base + .001)]:
        remember_feedback_account(tree, dual(r), data, c, 1)
        data.fitness_diagnostics[expression_hash(tree)] = {'training_parameter_stability': {'applicable': False}}
    data.fitness_diagnostics[ids[0]]['baseline_incremental'] = {'kind': 'fixed_baseline'}
    spec = comparison_spec(child, data.baseline_evidence)
    data.fitness_diagnostics[ids[1]]['baseline_incremental'] = {'kind': 'incremental_child', 'comparison_spec': spec}
    return c, data, parent, child, base, dual


def test_fixed_parent_missing_original_spec_receives_real_common_comparison():
    c, data, parent, child, _, _ = accounts_fixture()
    ids = [expression_hash(t) for t in (parent, child)]
    before = dict(data.fitness_diagnostics[ids[0]]['baseline_incremental'])
    result = common_feedback_evidence(ids[1], [ids[0]], data, c)
    assert result['status'] == 'measured' and result['additional_backtests'] == 0
    assert result['platforms'][ids[0]]['delta'] == pytest.approx(0.)
    assert result['platforms'][ids[1]]['delta'] == pytest.approx(.001)
    assert data.fitness_diagnostics[ids[0]]['baseline_incremental'] == before


@pytest.mark.parametrize('bad', ['profile', 'fingerprint', 'dates', 'mechanism'])
def test_common_comparison_rejects_incompatible_or_missing_accounts(bad):
    c, data, parent, child, _, _ = accounts_fixture(); ids = [expression_hash(t) for t in (parent, child)]
    cache = data.baseline_evidence['feedback_accounts']
    if bad == 'dates':
        cache[ids[0]]['returns']['all_costs'] = cache[ids[0]]['returns']['all_costs'].iloc[1:]
    elif bad == 'mechanism':
        cache[ids[0]]['tree'] = Node('return_1d')
    else:
        cache[ids[0]][bad] = 'different'
    assert common_feedback_evidence(ids[1], [ids[0]], data, c)['status'] == 'incomparable'
    del cache[ids[0]]
    assert common_feedback_evidence(ids[1], [ids[0]], data, c)['status'] == 'pending'


def test_common_platform_cannot_substitute_base_delta_for_missing_neighbor():
    c, data, parent, child, base, dual = accounts_fixture(); identifier = expression_hash(child)
    variant = replace(child, window=16); vid = expression_hash(variant)
    data.fitness_diagnostics[identifier]['training_parameter_stability'] = {
        'applicable': True, 'all_absolute_neighbors_valid': True, 'variants': [{'expression_id': vid}]}
    assert common_feedback_evidence(identifier, [expression_hash(parent)], data, c)['status'] == 'pending'
    remember_feedback_account(variant, dual(base - .002), data, c, 1, parent_id=identifier)
    out = common_feedback_evidence(identifier, [expression_hash(parent)], data, c)
    assert out['platforms'][identifier]['delta'] == pytest.approx(-.002)


def test_sparse_failure_cell_borrows_same_search_operation_evidence():
    f = VariationFeedback(cfg(reference_factor=None))
    before = f.multipliers('parameter', ['field'])['field']
    d = feedback_records()
    f.observe([row(failure_type='quality')], d)
    assert f.multipliers('parameter', ['field'])['field'] < before
    # Separate searches do not borrow each other's adaptive state.
    assert VariationFeedback(cfg()).multipliers('parameter', ['field'])['field'] == before


def test_feedback_prefers_the_same_success_at_lower_actual_cost():
    f = VariationFeedback(cfg(reference_factor=None))
    for operation, cost in [('field', 3), ('window', 12)]:
        d = feedback_records(child_delta=.001); d['child']['training_backtest_calls'] = cost
        values = d['child']['variation_common_evidence']['platforms']
        values[operation] = values.pop('child')
        f.observe([row(child=operation, operation=operation, failure_type='quality')],
                  {**d, operation: d['child']})
    weights = f.multipliers('quality', ['field', 'window'])
    assert weights['field'] > weights['window']


@pytest.mark.parametrize('signal', ['return_autocorr_5m_daily_v3', 'volume_return_corr_5m_daily_v3'])
def test_local_context_edits_preserve_the_primary_signal_and_old_switch(signal):
    c = cfg(search_space='intraday'); parent = Node('rolling_mean_available', (Node(signal),), window=20)
    edits = local_edits(parent, c)
    assert 'smoothing_change' in edits and 'context_gate' in edits and 'ordinary_subtree' not in edits
    for trees in edits.values():
        for tree in trees:
            _semantic_valid(tree, c)
    gate = edits['context_gate'][0]
    assert context_roles(gate)[0] == parent
    with pytest.raises(ValueError, match='disabled mechanism'):
        _semantic_valid(gate, replace(c, mechanism_local_variation=False))


def test_local_mutants_are_deterministic_fresh_and_causal_at_cutoff():
    c = cfg(search_space='intraday'); parent = Node('rolling_mean_available', (Node('return_autocorr_5m_daily_v3'),), window=20)
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    data = panel(); frame = data.features['close']
    features = {name: frame * (i + 1) for i, name in enumerate(stage_fields(c))}
    cutoff = pd.Timestamp('2024-09-30'); known = {expression_hash(parent)}
    def trial():
        rng = np.random.default_rng(49); identifiers = []; excluded = set(known)
        for _ in range(10):
            detail = {}; tree = _variation(parent, parent, rng, c, Counter(), detail,
                guidance={'exclude_ids': excluded, 'failure_type': 'incremental', 'feedback': VariationFeedback(c)})
            assert expression_hash(tree) not in excluded
            full = evaluate_tree(tree, features, data.eligible).loc[:cutoff]
            truncated = evaluate_tree(tree, {k: v.loc[:cutoff] for k, v in features.items()}, data.eligible.loc[:cutoff])
            np.testing.assert_allclose(full, truncated, equal_nan=True, atol=1e-12)
            identifiers.append(expression_hash(tree)); excluded.add(identifiers[-1])
        return identifiers
    assert trial() == trial()


def test_actual_backtest_limit_stops_before_the_call_and_is_scoped(monkeypatch):
    import Genetic_Algorithm.cost_fitness as cf
    data = panel(); calls = []
    def failed(*a, **kw):
        calls.append(1)
        return {'scenarios': {'all_costs': {'status': 'failed', 'ledger': pd.DataFrame(), 'diagnostics': {'halt_reason': 'unit test'}}}}
    monkeypatch.setattr(cf, 'run_backtest', failed)
    with accounting_budget(data, 2) as budget:
        for _ in range(2):
            with pytest.raises(ValueError, match='uncertified'):
                cf.evaluate_cost_window(data.opens, data, cfg(), 1, data.stage.start, data.stage.end)
        with pytest.raises(BacktestBudgetExhausted):
            cf.evaluate_cost_window(data.opens, data, cfg(), 1, data.stage.start, data.stage.end)
        assert budget.used == len(calls) == 2
    assert current_budget() is None


def test_closed_search_counts_base_and_parameter_calls_in_one_budget():
    calls = []
    def evaluate(tree, data, labels, c):
        for _ in range(3):
            charge_backtest(data); calls.append(1)
        fid = expression_hash(tree)
        r = platform(-1., checked=False)
        r.update(position_membership_id=fid, scoring_period={'total_return': -.1, 'sharpe': -1.})
        data.fitness_diagnostics[fid] = r
        return {'score': (-1., 0., -node_count(tree)), 'eligible': False, 'reasons': ('quality',), 'values': data.opens, 'direction': 1}
    c = cfg(population=4, generations=16, search_space='daily', search_evaluation_budget=128,
            search_backtest_budget=72, reference_factor=None, evaluate_candidate=evaluate)
    result = search(panel(), c)
    assert result.evaluations == 24 and len(calls) == 72
    assert result.research_diagnostics['backtest_budget']['used'] == 72
    assert not result.candidates and current_budget() is None


def test_parameter_cohorts_compete_with_base_calls_and_are_deferred_whole(monkeypatch):
    import Genetic_Algorithm.cost_fitness as cf
    from Genetic_Algorithm.incremental import neighboring_trees
    base_calls, neighbor_calls, cohorts = [], [], []
    def evaluate(tree, data, labels, c):
        for _ in range(3):
            charge_backtest(data); base_calls.append(1)
        fid = expression_hash(tree)
        r = platform(1. if tree.window else .1, checked=False)
        r.update(position_membership_id=fid, scoring_period={'total_return': .1, 'sharpe': 1.})
        data.fitness_diagnostics[fid] = r
        return {'score': (0., 0., -node_count(tree)), 'eligible': False, 'reasons': ('incremental',), 'values': data.opens, 'direction': 1}
    def check(tree, direction, data, c, metrics):
        count = len(neighboring_trees(tree, c.parameter_perturbation))
        assert current_budget().can_afford(2 * count)
        cohorts.append(2 * count)
        for _ in range(2 * count):
            charge_backtest(data); neighbor_calls.append(1)
        return {**platform()['training_parameter_stability'], 'applicable': bool(count),
                'variant_count': count, 'variants': [], 'backtest_count': 2 * count,
                'penalty_units': 0., 'all_neighbors_valid': True, 'positive_fraction': 1.,
                'neighbor_objective_q25': 0., 'neighbor_temporal_q25': .001}
    monkeypatch.setattr(cf, 'training_parameter_stability', check)
    c = cfg(population=4, generations=16, search_space='daily', search_evaluation_budget=128,
            search_backtest_budget=80, reference_factor=None, evaluate_candidate=evaluate)
    result = search(panel(), c)
    assert neighbor_calls and len(neighbor_calls) == sum(cohorts)
    assert result.research_diagnostics['backtest_budget']['used'] == len(base_calls) + len(neighbor_calls) <= 80
    assert result.evaluations < 80 // 3 and not result.candidates
    before_neighbors = len(neighbor_calls)
    capped = search(panel(), replace(c, search_backtest_budget=60))
    assert len(neighbor_calls) == before_neighbors
    assert capped.research_diagnostics['baseline_search']['log']['parameter_check_budget_deferred'] > 0
    assert not capped.candidates


@pytest.mark.parametrize('changes', [{'incremental_variation_feedback': 1}, {'mechanism_local_variation': 1},
                                   {'diagnostic_variation': False}, {'search_backtest_budget': True},
                                   {'search_backtest_budget': 0}, {'chronological_search': False, 'search_backtest_budget': 100}])
def test_new_configuration_rejects_ambiguous_flags_and_budgets(changes):
    with pytest.raises((ValueError, TypeError)):
        cfg(**changes)
