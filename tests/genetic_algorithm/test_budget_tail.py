"""Cost-state refusals and bounded tail work must not hide fresh exploration."""
import pytest

from Genetic_Algorithm.search_budget import CohortDemandCache, BudgetTailStagnation


def test_balance_ten_repeated_expensive_cohort_is_estimated_once():
    cache = CohortDemandCache()
    calls = []
    def estimate():
        calls.append(1)
        return {'affordable': False, 'required_calls': 15}
    for _ in range(228):
        row, _ = cache.check((10, 'same_pending'), ('child', ('parent',)), estimate)
        assert not row['affordable']
    assert len(calls) == 1
    assert cache.report()['rejection_cache_hits'] == 227
    # The same formula with an already checked parent can now fit.
    row, fresh = cache.check((10, 'same_pending'), ('child', ()),
                             lambda: {'affordable': True, 'required_calls': 9})
    assert fresh and row['affordable']


@pytest.mark.parametrize('new_state', [(11, 'pending'), (10, 'completed'), (10, 'released_cycle')])
def test_cost_state_change_invalidates_a_refusal(new_state):
    cache = CohortDemandCache()
    cache.check((10, 'pending'), 'child', lambda: {'affordable': False})
    row, fresh = cache.check(new_state, 'child', lambda: {'affordable': True})
    assert fresh and row['affordable']


def test_a_complete_generation_of_empty_batches_does_not_cancel_later_discovery():
    tail = BudgetTailStagnation(3)
    assert not tail.observe((0, 118), (0, 118), budget_rejected=True)
    # A later registered independent slot/generation reaches an affordable tree.
    assert not tail.observe((0, 118), (1, 121), budget_rejected=True)
    assert tail.stagnant == 0
    assert not tail.observe((1, 121), (1, 121), budget_rejected=True)
    assert not tail.observe((1, 121), (1, 121), budget_rejected=True)
    assert tail.observe((1, 121), (1, 121), budget_rejected=True)
    # Parent checks release cost without a fresh base evaluation.
    assert not tail.observe((1, 121), (1, 123), budget_rejected=True)


def test_structural_failure_is_not_misreported_as_cost_stagnation():
    tail = BudgetTailStagnation(2)
    for _ in range(5):
        assert not tail.observe('same', 'same', budget_rejected=False)


def test_search_stops_after_complete_generations_and_does_not_spend_on_rejected_cohorts(monkeypatch):
    import test_frontier_decision_budget as fixture
    import Genetic_Algorithm.search_budget as sb
    original_cfg, original_demand = fixture.cfg, sb.completion_demand
    def configured(**kwargs):
        return original_cfg(**{**kwargs, 'generations': 12, 'stagnation_patience': 3, 'scheduled_discovery_continuation': True})
    def unavailable(tasks, **kwargs):
        result = original_demand(tasks, **kwargs)
        if any(kind == 'base' for (kind, _), _ in tasks):
            result['total_calls'] += 1000
        return result
    monkeypatch.setattr(fixture, 'cfg', configured)
    monkeypatch.setattr(sb, 'completion_demand', unavailable)
    result, calls, observed, _ = fixture.simulated(monkeypatch, demand_feedback_reserve=True,
                                                 search_backtest_budget=80)
    research = result.research_diagnostics
    assert research['search_strategy']['stop_reason'] == 'bounded_unaffordable_cohort_stagnation'
    assert research['scheduled_discovery']['last_scheduled_generation'] <= 4
    assert research['demand_feedback_reserve']['tail_policy']['grammar_exhaustion_proved'] is False
    assert len(set(observed)) == 2  # Only the two fixed preparation accounts.
    assert research['backtest_budget']['used'] == len(calls) <= 80
    assert all(not g.get('parent_uses') for g in result.generation_log)
    checks = research['demand_feedback_reserve']['tail_policy']['generation_checks']
    assert 3 <= len(checks) <= 4 and all(r['new_evaluations'] == 0 and r['cost_rejections'] for r in checks)
    assert checks[-1]['stagnant_generations'] == 3
    assert all(r['elapsed_ns'] > 0 for r in checks)


def test_empty_parent_frontier_preserves_later_registered_independent_slots(monkeypatch):
    import Genetic_Algorithm.evolution as ev
    from test_frontier_decision_budget import simulated
    monkeypatch.setattr(ev.FreshEditFrontier, 'plan', lambda *args, **kwargs: ({}, {}))
    result, calls, observed, _ = simulated(monkeypatch, feedback_batch_size=1,
        scheduled_discovery_continuation=True, demand_feedback_reserve=True)
    research = result.research_diagnostics
    assert research['scheduled_discovery']['empty_batch_count'] > 0
    assert research['scheduled_discovery']['last_scheduled_generation'] == 2
    assert len(set(observed)) > 2  # Independent formulas reached despite empty breeding slots.
    assert any(g['generation'] > 0 and g['unique_evaluations'] for g in result.generation_log)
    assert all(not g.get('variation_lineage') and not g.get('parent_uses') for g in result.generation_log)
    assert research['backtest_budget']['used'] == len(calls) <= 240
