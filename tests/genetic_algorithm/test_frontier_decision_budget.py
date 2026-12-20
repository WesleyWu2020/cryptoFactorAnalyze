"""Fresh-neighborhood dispatch and decision-value parameter scheduling."""
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

import Genetic_Algorithm.evolution as ev
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count
from Genetic_Algorithm.research import parameter_decision
from Genetic_Algorithm.search_budget import charge_backtest
from test_feedback_batches_semantics import cfg as previous_config
from test_robust_exploration_guidance import platform
from test_baseline_evidence import panel


def cfg(**changes):
    return previous_config(**{'fresh_edit_parent_selection': True, 'decision_value_parameter_checks': True,
                              'reference_factor': None, 'search_space': 'daily', **changes})


def candidate(tree):
    return ev.Candidate(tree, expression_hash(tree), (1., 0., -node_count(tree)), False, (), 1)


def test_exhausted_edit_channel_is_filtered_before_dispatch_and_new_mate_reopens_it(monkeypatch):
    c = cfg()
    a = candidate(Node('rolling_mean_available', (Node('return_1d'),), window=20))
    b = candidate(Node('rolling_median_available', (Node('body_relative'),), window=10))
    frontier = ev.FreshEditFrontier(c)
    first, _ = frontier.plan(a, [a], {a.expression_id}, 'local')
    assert first
    excluded = {a.expression_id} | {expression_hash(t) for ts in first.values() for t in ts}
    assert frontier.plan(a, [a], excluded, 'local')[0] == {}
    # Cached local enumeration is not repeated when the first neighborhood is spent.
    monkeypatch.setattr(ev, 'semantic_edits', lambda *args: pytest.fail('re-enumerated cached parent'))
    assert frontier.plan(a, [a], excluded, 'local')[0] == {}
    discovery, mates = frontier.plan(a, [b], excluded, 'discovery')
    assert discovery and any(k.endswith('crossover') for k in discovery)
    assert mates and all(v == b for v in mates.values())


def test_dispatch_excludes_formula_aliases_and_preserves_local_roles():
    c = cfg(); a = candidate(Node('rolling_mean_available', (Node('taker_base_ratio'),), window=20))
    frontier = ev.FreshEditFrontier(c)
    choices, _ = frontier.plan(a, [a], {a.expression_id}, 'local')
    tree = next(t for ts in choices.values() for t in ts)
    choices, _ = frontier.plan(a, [a], {a.expression_id, expression_hash(tree)}, 'local')
    assert all(expression_hash(t) != expression_hash(tree) and ev.mechanism_signature(t) == ev.mechanism_signature(a.tree)
               for ts in choices.values() for t in ts)


def common_bounds(child=-.0005, parent=-.001):
    return {'status': 'measured', 'platforms': {
        k: {'delta': v, 'scale': .001, 'accounts': {a: v for a in ('all_costs', 'trading_net')}}
        for k, v in [('child', child), ('parent', parent)]}}


def test_parameter_learning_requires_incremental_evidence_not_high_absolute_quality():
    records = {'child': platform(100., checked=False), 'parent': platform(1., checked=False)}
    d = parameter_decision('child', ['parent'], records, common_bounds(child=-.002), cfg())
    assert d['purpose'] == 'learning_probe'
    d = parameter_decision('child', ['parent'], records, common_bounds(), cfg())
    assert d['purpose'] == 'learning_progress' and not d['admission_possible_from_base_delta']
    assert parameter_decision('child', ['parent'], records, {'status': 'pending'}, cfg())['purpose'] == 'skip'
    records['child']['exploration_score'][0] = -1.
    assert parameter_decision('child', [], records, {}, cfg(), base_eligible=True)['purpose'] == 'skip'


def test_one_worse_ledger_cannot_receive_incremental_progress_priority():
    records = {'child': platform(), 'parent': platform()}
    evidence = common_bounds()
    evidence['platforms']['child']['accounts']['trading_net'] = -.002
    assert parameter_decision('child', ['parent'], records, evidence, cfg())['purpose'] == 'learning_probe'


def simulated(monkeypatch, *, fail_proposals=False, **overrides):
    import Genetic_Algorithm.baselines as baselines
    import Genetic_Algorithm.cost_fitness as cf
    from Genetic_Algorithm.incremental import neighboring_trees
    calls, observed, checks = [], [], []
    bank = [Node('return_1d'), Node('rolling_mean_available', (Node('return_1d'),), window=20)]
    fixed = {expression_hash(t) for t in bank}
    original = ev._training_evaluate
    def training(tree, data, c):
        observed.append(expression_hash(tree))
        if fail_proposals and expression_hash(tree) not in fixed:
            raise ev.CandidateInvalidError('deliberately invalid scheduled proposal')
        return original(tree, data, c)
    def evaluate(tree, data, labels, c):
        for _ in range(3):
            charge_backtest(data); calls.append('base')
        identifier = expression_hash(tree)
        r = platform(1. if identifier in fixed else 2., delta=-.0005, checked=False)
        r.update(position_membership_id=identifier, scoring_period={'total_return': .1, 'sharpe': 1.})
        r['baseline_incremental']['kind'] = 'fixed_baseline' if identifier in fixed else 'incremental_child'
        data.fitness_diagnostics[identifier] = r
        return {'score': (0., 0., -node_count(tree)), 'eligible': False,
                'reasons': ('paired net improvement over fixed baseline is insufficient',),
                'values': data.opens, 'direction': 1}
    def parameter(tree, direction, data, c, metrics):
        n = len(neighboring_trees(tree, c.parameter_perturbation))
        for _ in range(n * 2):
            charge_backtest(data); calls.append('parameter')
        checks.append(expression_hash(tree))
        return {**platform(2., q25=1.)['training_parameter_stability'], 'applicable': bool(n),
                'variants': [], 'backtest_count': n * 2, 'penalty_units': 0.,
                'all_neighbors_valid': True, 'positive_fraction': 0.,
                'neighbor_objective_q25': 0., 'neighbor_temporal_q25': .001}
    def common(child, parents, data, c, *, include_neighbors=True):
        if include_neighbors and any('training_parameter_stability' not in data.fitness_diagnostics.get(i, {})
                                     for i in [child, *parents]):
            return {'status': 'pending'}
        values = {i: {'delta': -.0005 if i == child else -.001, 'scale': .001,
                      'accounts': {a: -.0005 if i == child else -.001 for a in ('all_costs', 'trading_net')}}
                  for i in [child, *parents]}
        return {'status': 'measured', 'parameter_platform': include_neighbors,
                'comparison_spec': {'anchor_id': 'fixed'}, 'platforms': values}
    monkeypatch.setattr(baselines, 'fixed_baselines', lambda c: bank)
    monkeypatch.setattr(baselines, 'common_feedback_evidence', common)
    monkeypatch.setattr(cf, 'training_parameter_stability', parameter)
    monkeypatch.setattr(ev, '_training_evaluate', training)
    c = cfg(population=8, generations=3, evaluate_candidate=evaluate,
            exploration_parameter_backtest_budget=4, parameter_learning_fraction=.5, **overrides)
    return ev.search(panel(), c), calls, observed, checks


def test_failed_scheduled_candidates_leave_short_batches_without_random_refill(monkeypatch):
    r, calls, observed, checks = simulated(monkeypatch, fail_proposals=True)
    assert any(g.get('batch_shortfall', 0) for g in r.generation_log)
    # Exactly one evaluation per scheduled formula; failure cannot trigger a
    # hidden refill loop generating unscheduled random formulas.
    for g in r.generation_log:
        assert g['attempted_trees'] <= g['scheduled_proposals']
    assert not r.candidates and r.research_diagnostics['fresh_edit_frontier']['random_replacement_of_failed_edits'] is False
    assert len(calls) <= 240
    assert len(observed) == len(set(observed))


def test_completion_borrows_above_soft_target_without_exceeding_learning_or_real_caps(monkeypatch):
    r, calls, observed, checks = simulated(monkeypatch)
    schedule = r.research_diagnostics['decision_parameter_schedule']
    assert schedule['learning_soft_limit'] == 4 and schedule['learning_hard_limit'] == 120
    assert 4 < schedule['learning_calls'] <= 120
    assert schedule['borrowed_completion_calls'] > 0 and any(t['completion'] for t in schedule['tasks'])
    assert sum(t['actual_calls'] for t in schedule['tasks']) == schedule['learning_calls']
    assert r.research_diagnostics['backtest_budget']['used'] == len(calls) <= 240
    assert not r.candidates  # Exploring negative excess never admits it.
    for g in r.generation_log:
        assert max(g.get('parent_uses', {}).values(), default=0) <= 4
        assert max(g.get('parent_family_uses', {}).values(), default=0) <= 4
        assert g.get('mutation_statistics', {}).get('no_fresh_legal_edit', 0) == 0
    for t in schedule['tasks']:
        assert t['actual_calls'] <= t['estimated_calls']


@pytest.mark.parametrize('change', [
    {'fresh_edit_parent_selection': 1}, {'semantic_local_variation': False},
    {'feedback_batch_size': None}, {'decision_value_parameter_checks': 1},
    {'parameter_learning_fraction': 0}, {'parameter_learning_fraction': 1},
    {'parameter_learning_fraction': True}, {'parameter_learning_fraction': float('nan')}])
def test_invalid_flags_and_learning_shares_are_rejected(change):
    with pytest.raises((ValueError, TypeError)):
        cfg(**change)


def test_base_comparison_reuses_certified_ledgers_without_claiming_a_parameter_pass():
    from Genetic_Algorithm.baselines import common_feedback_evidence
    from test_incremental_variation_guidance import accounts_fixture
    c, data, parent, child, _, _ = accounts_fixture()
    ids = [expression_hash(t) for t in (parent, child)]
    for i in ids:
        data.fitness_diagnostics[i].pop('training_parameter_stability')
    assert common_feedback_evidence(ids[1], [ids[0]], data, c)['status'] == 'pending'
    base = common_feedback_evidence(ids[1], [ids[0]], data, c, include_neighbors=False)
    assert base['status'] == 'measured' and base['additional_backtests'] == 0
    assert base['parameter_platform'] is False
    assert base['platforms'][ids[1]]['delta'] == pytest.approx(.001)
    # Decision evidence cannot mutate missing parameter certification into a pass.
    assert 'training_parameter_stability' not in data.fitness_diagnostics[ids[1]]


def test_niche_probes_are_bounded_per_generation_and_regression_is_not_progress(monkeypatch):
    r, *_ = simulated(monkeypatch)
    tasks = r.research_diagnostics['decision_parameter_schedule']['tasks']
    probes = [(t['generation'], t['mechanism']) for t in tasks if t['purpose'] == 'learning_probe']
    assert probes and len(probes) == len(set(probes))
    assert all(t['actual_calls'] <= t['estimated_calls'] for t in tasks)


def test_admission_priority_requires_positive_absolute_evidence():
    records = {'child': platform(1., checked=False)}
    task = parameter_decision('child', [], records, {}, cfg(), base_eligible=True)
    assert task['purpose'] == 'admission'
    records['child']['exploration_validity_passed'] = False
    assert parameter_decision('child', [], records, {}, cfg(), base_eligible=True)['purpose'] == 'skip'


def test_new_parent_dispatches_are_unique_and_match_the_recorded_contributors(monkeypatch):
    r, *_ = simulated(monkeypatch)
    rows = [x for g in r.generation_log for x in g.get('variation_lineage', [])]
    assert rows and all(x['operation'] != 'no_fresh_legal_edit' and not x['cached_before_proposal'] for x in rows)
    assert len({x['child'] for x in rows}) == len(rows)
    for x in rows:
        if x.get('partner_id') and x['partner_id'] != x['parents'][0]:
            assert x['partner_id'] in x['parents'] and x['contributing_parents'] == 2


@pytest.mark.parametrize('frontier,decision', [(False, False), (True, False), (False, True)])
def test_the_two_changes_can_be_disabled_independently_for_controls(monkeypatch, frontier, decision):
    r, calls, *_ = simulated(monkeypatch, fresh_edit_parent_selection=frontier,
                             decision_value_parameter_checks=decision)
    assert ('fresh_edit_frontier' in r.research_diagnostics) is frontier
    assert ('decision_parameter_schedule' in r.research_diagnostics) is decision
    assert r.research_diagnostics['backtest_budget']['used'] == len(calls) <= 240


def test_whole_cohort_is_deferred_when_the_remaining_real_budget_is_tight(monkeypatch):
    r, calls, *_ = simulated(monkeypatch, search_backtest_budget=52, feedback_completion_reserve=8)
    b = r.research_diagnostics['backtest_budget']
    d = r.research_diagnostics['decision_parameter_schedule']
    assert b['used'] == len(calls) <= 52 and b['remaining'] >= 0
    assert d['learning_calls'] <= d['learning_hard_limit'] == 26
    assert any(t.get('deferred') for t in d['latest_decisions'].values())
    assert not r.candidates


def test_admission_keeps_budget_for_its_remaining_regime_gate(monkeypatch):
    import Genetic_Algorithm.baselines as baselines
    import Genetic_Algorithm.cost_fitness as cf
    from Genetic_Algorithm.incremental import neighboring_trees
    data = panel(); calls = []
    fixed = [Node('return_1d'), Node('rolling_mean_available', (Node('return_1d'),), window=20)]
    fixed_ids = {expression_hash(t) for t in fixed}
    def evaluate(tree, subject, labels, c):
        for _ in range(3):
            charge_backtest(subject); calls.append('base')
        identifier = expression_hash(tree); eligible = identifier not in fixed_ids
        rec = platform(2., checked=False)
        rec.update(scoring_period={'total_return': .1, 'sharpe': 2.}, position_membership_id=identifier)
        rec['baseline_incremental'] = {'kind': 'independent_discovery' if eligible else 'fixed_baseline'}
        subject.fitness_diagnostics[identifier] = rec
        subject.selection_evidence[identifier] = (subject.opens.mean(axis=1).pct_change().fillna(0.), subject.opens)
        return {'score': (2. if eligible else 0., 1., -node_count(tree)), 'eligible': eligible,
                'reasons': () if eligible else ('fixed rejected',), 'values': subject.opens, 'direction': 1}
    def parameter(tree, direction, subject, c, metrics):
        n = len(neighboring_trees(tree, c.parameter_perturbation))
        for _ in range(2 * n):
            charge_backtest(subject); calls.append('parameter')
        return {**platform(q25=1.)['training_parameter_stability'], 'applicable': bool(n),
                'variants': [], 'backtest_count': 2 * n, 'penalty_units': 0., 'all_neighbors_valid': True,
                'positive_fraction': 1., 'neighbor_objective_q25': 1., 'neighbor_temporal_q25': .001}
    def dual(values, subject, *args, **kwargs):
        charge_backtest(subject); calls.append('regime')
        return {}
    monkeypatch.setattr(baselines, 'fixed_baselines', lambda c: fixed)
    monkeypatch.setattr(cf, 'training_parameter_stability', parameter)
    monkeypatch.setattr(cf, 'training_regime_context', lambda *args: {'thresholds': {}})
    monkeypatch.setattr(cf, 'cross_regime_evidence', lambda *args, **kwargs: {'passed': True})
    monkeypatch.setattr(cf, 'evaluate_dual_window', dual)
    c = cfg(population=4, generations=2, evaluate_candidate=evaluate, cross_regime_elites=True,
            feedback_completion_reserve=8, search_backtest_budget=36)
    r = ev.search(data, c)
    assert r.candidates and 'regime' in calls
    assert all(x.expression_id not in fixed_ids and r.fitness_diagnostics[x.expression_id]['cross_regime_selection']['passed']
               for x in r.candidates)
    assert r.research_diagnostics['backtest_budget']['used'] == len(calls) <= 36
    assert any(t['purpose'] == 'admission' for t in r.research_diagnostics['decision_parameter_schedule']['tasks'])
