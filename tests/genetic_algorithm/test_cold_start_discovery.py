from dataclasses import asdict, replace

import numpy as np
import pytest

import Genetic_Algorithm.evolution as ev
from Genetic_Algorithm.diagnostic_experiment import load_design, synthetic_control_cases, comparison_configs
from Genetic_Algorithm.daily_intraday.expression import expression_hash
from test_frontier_decision_budget import simulated


def test_empty_breeding_batch_does_not_cancel_later_scheduled_immigrants(monkeypatch):
    monkeypatch.setattr(ev.FreshEditFrontier, 'plan', lambda *a, **k: ({}, {}))
    old, old_calls, _, _ = simulated(monkeypatch, feedback_batch_size=1)
    new, new_calls, _, _ = simulated(monkeypatch, feedback_batch_size=1,
                                   scheduled_discovery_continuation=True)
    assert len(new_calls) > len(old_calls)
    assert len(old.generation_log) == 1  # The first breeding slot used to end the search.
    policy = new.research_diagnostics['scheduled_discovery']
    assert policy['empty_batch_count'] > 0 and policy['last_scheduled_generation'] == 2
    assert max(g['generation'] for g in new.generation_log) == 2
    assert all(not g.get('variation_lineage') and not g.get('parent_uses') for g in new.generation_log)
    assert new.research_diagnostics['search_strategy']['stop_reason'] == 'generation_ceiling'
    assert not new.candidates


def test_pair_entry_needs_no_parent_and_obeys_real_call_subcap(monkeypatch):
    monkeypatch.setattr(ev.FreshEditFrontier, 'plan', lambda *a, **k: ({}, {}))
    r, calls, observed, _ = simulated(monkeypatch, feedback_batch_size=1,
        scheduled_discovery_continuation=True, symmetric_interaction_templates=True,
        pair_discovery_budget_fraction=.05)
    p = r.research_diagnostics['pair_discovery']
    assert p['parents_required'] is False and p['proposal_expression_ids']
    assert 0 < p['actual_base_account_calls'] <= p['base_account_call_cap'] == 12
    assert p['actual_base_account_calls'] == sum(p['calls_by_expression'].values())
    assert set(p['calls_by_expression']) <= set(observed)
    assert len(p['proposal_expression_ids']) == len(set(p['proposal_expression_ids']))
    assert r.research_diagnostics['backtest_budget']['used'] == len(calls) <= 240
    assert all(not g.get('variation_lineage') for g in r.generation_log)
    assert not r.candidates  # Independent discovery does not bypass profitability or robustness.


def test_invalid_pairs_are_finite_failures_without_fake_calls_or_parent_credit(monkeypatch):
    monkeypatch.setattr(ev.FreshEditFrontier, 'plan', lambda *a, **k: ({}, {}))
    r, _, observed, _ = simulated(monkeypatch, fail_proposals=True, feedback_batch_size=1,
        scheduled_discovery_continuation=True, symmetric_interaction_templates=True,
        pair_discovery_budget_fraction=.1)
    p = r.research_diagnostics['pair_discovery']
    assert p['proposal_expression_ids'] and p['actual_base_account_calls'] == 0
    assert len(observed) == len(set(observed))
    assert all(g['attempted_trees'] <= g['scheduled_proposals'] for g in r.generation_log)


def test_pair_queue_is_finite_unique_same_group_and_prefix_causal():
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from test_baseline_evidence import panel
    d, base = load_design('Genetic_Algorithm/configs/cold_start_discovery_experiment.json')
    c = synthetic_control_cases(base, d)[-1][1]
    trees = ev.pair_discovery_templates(c)
    assert trees and trees == ev.pair_discovery_templates(c)
    assert len(trees) == len({expression_hash(t) for t in trees})
    assert all(ev.symmetric_roles(t) for t in trees)
    assert not c.initial_trees
    data = panel(); axes = data.features['close']; rng = np.random.default_rng(7)
    features = {f: axes * 0 + rng.uniform(.1, 2., axes.shape) for f in stage_fields(c)}
    cutoff = axes.index[len(axes) // 2]
    for tree in trees:
        ev._semantic_valid(tree, c)
        full = evaluate_tree(tree, features, data.eligible).loc[:cutoff]
        truncated = evaluate_tree(tree, {k: v.loc[:cutoff] for k, v in features.items()}, data.eligible.loc[:cutoff])
        np.testing.assert_allclose(full, truncated, atol=0, rtol=0, equal_nan=True)


def test_frozen_48_task_design_is_sequential_ablation_with_same_gates():
    d, c = load_design('Genetic_Algorithm/configs/cold_start_discovery_experiment.json')
    cases = synthetic_control_cases(c, d)
    assert d['synthetic_only'] and len(cases) == len({n for n, _, _ in cases}) == 48
    comparison_configs(c, d)  # Launcher planning must work even though market execution is disabled.
    for i in range(0, len(cases), 4):
        random, old, continuation, pairs = cases[i:i+4]
        a, b, z = [asdict(t[1]) for t in (old, continuation, pairs)]
        assert {k for k in a if a[k] != b[k]} == {'scheduled_discovery_continuation'}
        assert {k for k in b if b[k] != z[k]} == {'pair_discovery_budget_fraction'}
        assert random[2] == old[2] == continuation[2] == pairs[2]
        assert z['training_min_state_days'] == 45 and z['return_correlation_limit'] == .6
        assert z['search_backtest_budget'] == 512 and z['pair_discovery_budget_fraction'] == .2
        assert z['feedback_batch_size'] == 1 and z['research_cycle_budget_fraction'] == .35


@pytest.mark.parametrize('changes', [dict(scheduled_discovery_continuation=1),
    dict(pair_discovery_budget_fraction=True), dict(pair_discovery_budget_fraction=float('nan')),
    dict(pair_discovery_budget_fraction=.31), dict(symmetric_interaction_templates=False),
    dict(scheduled_discovery_continuation=False), dict(search_strategy='random')])
def test_bad_pair_configuration_rejected(changes):
    _, c = load_design('Genetic_Algorithm/configs/cold_start_discovery_experiment.json')
    with pytest.raises((TypeError, ValueError)):
        replace(c, **changes)
