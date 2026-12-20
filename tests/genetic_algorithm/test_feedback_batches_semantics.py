"""Budget closure, per-generation quotas and meaning-preserving local edits."""
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import Genetic_Algorithm.evolution as ev
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count
from Genetic_Algorithm.search_budget import accounting_budget, backtest_category, charge_backtest, current_budget
from test_incremental_variation_guidance import cfg as previous_config
from test_incremental_variation_guidance import feedback_records
from test_robust_exploration_guidance import row
from test_robust_exploration_guidance import platform
from test_baseline_evidence import panel


def cfg(**changes):
    return previous_config(**{'feedback_batch_size': 4, 'feedback_completion_reserve': 12,
                              'search_backtest_budget': 240, 'search_evaluation_budget': 512,
                              'semantic_local_variation': True, **changes})


def test_role_change_is_discovery_and_mean_to_median_is_local():
    c = cfg(search_space='intraday')
    parent = Node('rolling_mean_available', (Node('return_autocorr_5m_daily_v3'),), window=20)
    edits = ev.semantic_edits(parent, c)
    local = edits['smoothing_change']
    assert Node('rolling_median_available', parent.children, window=20) in local
    std = Node('rolling_std_available', parent.children, window=20)
    assert std not in local and std in edits['discovery_scale']
    assert ev.statistic_role(parent) == 'signal' and ev.statistic_role(std) == 'dispersion'
    assert 'signal_pair' not in edits and 'discovery_pair' not in edits
    assert 'discovery_context_gate' in edits


def test_only_predeclared_confirmation_pairs_are_generated_by_local_pairing():
    c = cfg(search_space='daily')
    parent = Node('rolling_mean_available', (Node('taker_base_ratio'),), window=20)
    pairs = ev.semantic_edits(parent, c)['discovery_pair']
    assert pairs and all(t.op == 'add' and ev.terminal_fields(t) ==
                         frozenset({'taker_base_ratio', 'taker_quote_ratio'}) for t in pairs)
    # Legacy formula support and the old switch are preserved.
    assert 'signal_pair' in ev.local_edits(parent, replace(c, semantic_local_variation=False))


def test_local_channel_never_silently_falls_back_to_a_mechanism_change():
    c = cfg(search_space='intraday')
    parent = Node('rolling_mean_available', (Node('return_autocorr_5m_daily_v3'),), window=20)
    edits = ev.semantic_edits(parent, c)
    known = {expression_hash(t) for k, ts in edits.items() if not k.startswith('discovery_') for t in ts}
    detail = {}
    result = ev._variation(parent, parent, np.random.default_rng(7), c, Counter(), detail,
                           guidance={'exclude_ids': known, 'variation_channel': 'local',
                                     'failure_type': 'incremental', 'feedback': ev_feedback(c)})
    assert result == parent and detail['operation'] == 'no_fresh_legal_edit'


def test_dispersion_inside_a_context_branch_is_still_a_mechanism_change():
    c = cfg(search_space='intraday')
    signal = Node('rolling_mean_available', (Node('return_autocorr_5m_daily_v3'),), window=20)
    parent = ev.local_edits(signal, c)['context_gate'][0]
    edits = ev.semantic_edits(parent, c)
    for op, trees in edits.items():
        if not op.startswith('discovery_'):
            assert all(ev.mechanism_signature(t) == ev.mechanism_signature(parent) for t in trees)
    assert any(ev.mechanism_signature(t) != ev.mechanism_signature(parent)
               for op, trees in edits.items() if op.startswith('discovery_') for t in trees)


def test_new_local_and_discovery_formulas_are_cutoff_invariant():
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    c = cfg(search_space='intraday'); data = panel(); frame = data.features['close']
    rng = np.random.default_rng(41)
    features = {name: pd.DataFrame(rng.uniform(.1, 2., frame.shape), index=frame.index, columns=frame.columns)
                for name in stage_fields(c)}
    cutoff = pd.Timestamp('2024-09-30')
    count = 0
    for signal in ('return_autocorr_5m_daily_v3', 'volume_return_corr_5m_daily_v3'):
        parent = Node('rolling_mean_available', (Node(signal),), window=20)
        for trees in ev.semantic_edits(parent, c).values():
            for tree in trees:
                full = evaluate_tree(tree, features, data.eligible).loc[:cutoff]
                truncated = evaluate_tree(tree, {k: v.loc[:cutoff] for k, v in features.items()},
                                          data.eligible.loc[:cutoff])
                np.testing.assert_allclose(full, truncated, atol=1e-12, rtol=1e-12, equal_nan=True)
                count += 1
    assert count > 10


def ev_feedback(c):
    from Genetic_Algorithm.research import VariationFeedback
    return VariationFeedback(c)


def test_batch_feedback_waits_for_the_normal_regime_gate_before_success():
    c = cfg(reference_factor=None, cross_regime_elites=True)
    feedback = ev_feedback(c)
    records = feedback_records(child_delta=.001)
    feedback.observe([row()], records)
    assert feedback.report()['pending_outcomes'] == 1 and not feedback.report()['outcomes']
    records['child']['cross_regime_selection'] = {'passed': False}
    feedback.observe([], records)
    assert feedback.report()['pending_outcomes'] == 0
    assert not feedback.report()['outcomes'][0]['productive']


def simulated_search(monkeypatch, **changes):
    import Genetic_Algorithm.baselines as baselines
    import Genetic_Algorithm.cost_fitness as cf
    from Genetic_Algorithm.incremental import neighboring_trees
    observations, checks, calls = [], [], []
    neighbor_quality = changes.pop('_neighbor_quality', .8)
    original = ev._variation
    def variation(*args, **kwargs):
        feedback = kwargs['guidance']['feedback']
        observations.append(len(feedback.completed))
        return original(*args, **kwargs)
    def evaluate(tree, data, labels, c):
        assert data.stage.end.year == 2024
        for _ in range(3):
            charge_backtest(data); calls.append('base')
        fid = expression_hash(tree)
        rec = platform(1., checked=False)
        rec.update(position_membership_id=fid, scoring_period={'total_return': .1, 'sharpe': 1.})
        data.fitness_diagnostics[fid] = rec
        return {'score': (0., 0., -node_count(tree)), 'eligible': False, 'reasons': ('incremental',),
                'values': data.opens, 'direction': 1}
    def parameter(tree, direction, data, c, metrics):
        n = len(neighboring_trees(tree, c.parameter_perturbation))
        for _ in range(2 * n):
            charge_backtest(data); calls.append('parameter')
        checks.append(expression_hash(tree))
        return {**platform(q25=neighbor_quality)['training_parameter_stability'], 'applicable': bool(n),
                'variants': [], 'backtest_count': 2 * n, 'penalty_units': 0.,
                'all_neighbors_valid': True, 'positive_fraction': float(neighbor_quality > 0),
                'neighbor_objective_q25': neighbor_quality, 'neighbor_temporal_q25': .001}
    def common(child, parents, data, c):
        if any('training_parameter_stability' not in data.fitness_diagnostics[k] for k in [child, *parents]):
            return {'status': 'pending'}
        return {'status': 'measured', 'comparison_spec': {'anchor_id': 'fixed'},
                'platforms': {k: {'delta': -.001, 'scale': .001,
                                 'accounts': {'all_costs': -.001, 'trading_net': -.001}}
                              for k in [child, *parents]}}
    monkeypatch.setattr(ev, '_variation', variation)
    monkeypatch.setattr(cf, 'training_parameter_stability', parameter)
    monkeypatch.setattr(baselines, 'common_feedback_evidence', common)
    options = dict(population=8, generations=4, search_space='daily', reference_factor=None,
                   evaluate_candidate=evaluate, exploration_parameter_check_top_k=1,
                   exploration_parameter_backtest_budget=160)
    options.update(changes)
    result = ev.search(panel(), cfg(**options))
    return result, observations, checks, calls


def test_feedback_updates_inside_a_generation_and_completes_positive_pending_children(monkeypatch):
    result, observations, checks, calls = simulated_search(monkeypatch)
    assert observations and max(observations) > observations[0]
    assert any(g.get('completed_batches', 0) == 2 for g in result.generation_log[1:])
    feedback = result.research_diagnostics['diagnostic_variation']
    assert feedback['pending_outcomes'] == 0
    assert checks and not result.candidates  # Positive exploration quality is not elite admission.
    budget = result.research_diagnostics['backtest_budget']
    assert budget['used'] == len(calls) <= 240
    assert sum(budget['calls_by_category'].values()) == budget['used']
    for g in result.generation_log:
        assert max(g.get('parent_uses', {'unused': 0}).values(), default=0) <= 4
        assert g.get('discovery_variations', 0) <= 1
        batches = g.get('feedback_batches', [])
        if batches:
            assert g['unique_evaluations'] == sum(b['unique_evaluations'] for b in batches)


def test_real_budget_is_primary_while_explicit_base_safety_cap_is_still_honored(monkeypatch):
    result, _, _, calls = simulated_search(monkeypatch, search_evaluation_budget=28)
    assert result.evaluations == 28 and len(calls) <= 240
    assert result.research_diagnostics['feedback_schedule']['stop_reason'] == 'base_evaluation_safety_cap'
    assert result.research_diagnostics['feedback_schedule']['pending_at_end'] == 0


def test_failed_parameter_child_does_not_receive_an_unchecked_elite_slot(monkeypatch):
    result, _, _, calls = simulated_search(monkeypatch, _neighbor_quality=-1.)
    assert not result.candidates and len(calls) <= 240
    assert any(o['status'] == 'parameter_platform_failed'
               for o in result.research_diagnostics['diagnostic_variation']['outcomes'])
    assert result.research_diagnostics['backtest_budget']['remaining'] >= 0


def test_categories_count_only_real_calls_and_restore_the_previous_phase():
    data = panel()
    with accounting_budget(data, 10) as budget:
        with backtest_category('reference_library'):
            charge_backtest(data)
            with backtest_category('parameter_neighbors'):
                charge_backtest(data)
            charge_backtest(data)
        assert budget.calls_by_category == {'reference_library': 2, 'parameter_neighbors': 1}
        assert budget.category == 'base_fitness'
    assert current_budget() is None


def test_exact_rank_alias_is_skipped_before_another_backtest(monkeypatch):
    import Genetic_Algorithm.cost_fitness as cf
    data = panel()
    data.features['open'] = data.features['close'] * 2
    # A positive scaling has identical cross-sectional ranks and tie structure.
    data.baseline_evidence.update(ready=True)
    calls = []
    def score(*args, **kwargs):
        calls.append(1)
        return (1., 0., -1), True, (), 1, {}
    monkeypatch.setattr(cf, 'score_all_costs', score)
    c = cfg(search_space='daily')
    ev._training_evaluate(Node('close'), data, c)
    with pytest.raises(ev.CandidateInvalidError, match='rank alias'):
        ev._training_evaluate(Node('open'), data, c)
    assert len(calls) == 1
    rec = data.fitness_diagnostics[expression_hash(Node('open'))]
    assert rec['training_backtest_calls'] == 0 and not rec['exploration_validity_passed']


@pytest.mark.parametrize('changes', [
    {'feedback_batch_size': True}, {'feedback_batch_size': 0},
    {'search_backtest_budget': None}, {'incremental_variation_feedback': False},
    {'feedback_completion_reserve': True}, {'feedback_completion_reserve': 240},
    {'semantic_local_variation': 1}, {'mechanism_local_variation': False},
    {'mechanism_discovery_fraction': 0}, {'mechanism_discovery_fraction': True}])
def test_invalid_schedule_and_semantic_flags_are_rejected(changes):
    with pytest.raises((ValueError, TypeError)):
        cfg(**changes)
