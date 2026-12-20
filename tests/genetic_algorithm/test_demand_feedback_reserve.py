"""Whole-cohort demand keeps pending work safe without a fixed empty reserve."""
from dataclasses import replace

import pytest

from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.search_budget import completion_demand, accounting_budget, backtest_total_limit
from test_frontier_decision_budget import cfg, simulated


def test_default_and_strict_opt_in():
    assert SearchConfig().demand_feedback_reserve is False
    assert cfg(demand_feedback_reserve=True).demand_feedback_reserve
    for value in (1, 'true', None):
        with pytest.raises(TypeError):
            cfg(demand_feedback_reserve=value)
    with pytest.raises(ValueError, match='decision-value'):
        cfg(demand_feedback_reserve=True, decision_value_parameter_checks=False)


def test_shared_parents_and_cycle_topups_are_not_double_reserved():
    tasks = [(('parameters', 'child'), 4), (('parameters', 'parent'), 4),
             (('parameters', 'parent'), 4), (('regime', 'child'), 1)]
    d = completion_demand(tasks, cycle_remaining={'child': 7, 'other': 3}, pending_calls=3)
    assert d['task_calls'] == 9
    assert d['cycle_topup_calls'] == 5
    assert d['total_calls'] == 17
    assert d['cache_discount'] is False
    assert len(d['tasks']) == 3


def test_empty_feedback_still_keeps_final_pending_capacity():
    assert completion_demand([], pending_calls=3)['total_calls'] == 3
    assert completion_demand([], cycle_remaining={'child': 7}, pending_calls=3)['total_calls'] == 10


@pytest.mark.parametrize('bad', [-1, 1.5, True])
def test_bad_cost_estimates_fail_closed(bad):
    with pytest.raises(ValueError):
        completion_demand([(('parameters', 'child'), bad)])


def test_total_cap_and_preparation_remain_physical_limits():
    with backtest_total_limit(12), accounting_budget(object(), 100, separate_preparation=True) as b:
        b.preparing = True
        for _ in range(8):
            b.charge()
        b.preparing = False
        demand = completion_demand([], pending_calls=3)
        assert b.can_afford(1 + demand['total_calls'])
        assert not b.can_afford(2 + demand['total_calls'])


def test_search_accounts_real_calls_and_records_every_cohort_guard(monkeypatch):
    result, calls, *_ = simulated(monkeypatch, demand_feedback_reserve=True,
                                  search_backtest_budget=80, feedback_completion_reserve=24)
    research = result.research_diagnostics
    assert research['backtest_budget']['used'] == len(calls) <= 80
    rows = research['demand_feedback_reserve']['decisions']
    assert rows and any(r['candidate_id'] for r in rows)
    assert all(r['required_calls'] >= r['demand']['total_calls'] for r in rows)
    assert all(r['required_calls'] <= r['remaining'] for r in rows if r['affordable'])
    assert research['feedback_schedule']['pending_at_end'] == 0
    tasks = research['decision_parameter_schedule']['tasks']
    assert all(t['actual_calls'] <= t['estimated_calls'] for t in tasks)


def test_disabled_mode_preserves_saved_search_shape(monkeypatch):
    result, calls, *_ = simulated(monkeypatch, demand_feedback_reserve=False,
                                  search_backtest_budget=80, feedback_completion_reserve=24)
    assert 'demand_feedback_reserve' not in result.research_diagnostics
    assert result.research_diagnostics['backtest_budget']['used'] == len(calls) <= 80


def test_tail_completion_resumes_without_creating_parent_quota(monkeypatch):
    results = []
    for enabled in (False, True):
        with monkeypatch.context() as scoped:
            result, calls, _, checks = simulated(scoped, demand_feedback_reserve=enabled,
                search_backtest_budget=80, feedback_completion_reserve=24)
            assert result.research_diagnostics['backtest_budget']['used'] == len(calls) <= 80
            assert not result.candidates
            for generation in result.generation_log:
                assert max(generation.get('parent_uses', {}).values(), default=0) <= 4
            results.append((result, len(checks)))
    old, new = results
    assert old[0].research_diagnostics['feedback_schedule']['pending_at_end'] > 0
    assert new[0].research_diagnostics['feedback_schedule']['pending_at_end'] == 0
    assert new[1] > old[1]
    closures = new[0].research_diagnostics['demand_feedback_reserve']['completion_phases']
    assert closures and all(c['phase'] == 'demand_reserve_completion' for c in closures)
