"""Synthetic interruption/accounting regressions; no market inputs."""
import json
from types import SimpleNamespace

import pytest

from Genetic_Algorithm import evolution as ev
from Genetic_Algorithm import search_budget as sb
from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.expression import Node, expression_hash


@pytest.mark.parametrize('outcome', ['budget', 'invalid', 'interrupt', 'complete'])
@pytest.mark.parametrize('phase', ['search', 'preparation'])
def test_candidate_attempt_retains_paid_calls_and_completion_state(monkeypatch, tmp_path, outcome, phase):
    data = SimpleNamespace(stage=Stage('train', '2024-01-01', '2024-12-31'),
                           fitness_diagnostics={})
    tree = Node('close')
    identifier = expression_hash(tree)
    original = KeyboardInterrupt('synthetic interruption')

    def evaluate(*args):
        sb.run_accounted_backtest(data, lambda: None)
        if outcome == 'budget':
            for _ in range(3):
                sb.run_accounted_backtest(data, lambda: None)
        if outcome == 'invalid':
            raise ev.CandidateInvalidError('synthetic invalid account')
        if outcome == 'interrupt':
            raise original
        return (1.,), True, (), None, 1

    monkeypatch.setattr(ev, '_training_evaluate', evaluate)
    cfg = SearchConfig(population=1, generations=1, max_depth=0, max_nodes=1,
                       max_attempts=1, initial_trees=(tree,),
                       search_evaluation_budget=1)
    path = tmp_path / 'events.jsonl'
    with sb.backtest_telemetry(path, arm='synthetic', seed=cfg.seed), sb.accounting_budget(data, 3, separate_preparation=True) as budget:
        budget.preparing = phase == 'preparation'
        budget.preparation_limit = 3
        if outcome == 'interrupt':
            with pytest.raises(KeyboardInterrupt) as caught:
                ev._search(data, cfg)
            assert caught.value is original
        else:
            result = ev._search(data, cfg)
            assert bool(result.candidates) == (outcome == 'complete')
            assert not result.pending_candidates
    record = data.fitness_diagnostics[identifier]['training_evaluation']
    expected = {'budget': 'partial_budget_exhausted', 'invalid': 'invalid',
                'interrupt': 'interrupted', 'complete': 'complete'}[outcome]
    assert record['status'] == expected
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    paid = [row for row in rows if row['event'] == 'call_start']
    assert len(paid) == (3 if outcome == 'budget' else 1)
    assert all(row['candidate_id'] == identifier for row in paid)
    end = next(row for row in rows if row['event'] == 'candidate_evaluation')
    assert end['candidate_id'] == identifier
    assert end['evaluation'] == {**record, 'actual_calls': len(paid),
                                 'search_calls': len(paid) if phase == 'search' else 0,
                                 'preparation_calls': len(paid) if phase == 'preparation' else 0}
    assert data.fitness_diagnostics[identifier]['training_backtest_calls'] == len(paid)


@pytest.mark.parametrize('interrupt', [False, True])
def test_cycle_overrun_records_details_without_masking_interruption(tmp_path, interrupt):
    data = SimpleNamespace(stage=Stage('train', '2024-01-01', '2024-12-31'))
    original = KeyboardInterrupt('synthetic interruption')
    path = tmp_path / 'cycle.jsonl'
    with sb.backtest_telemetry(path, arm='synthetic', seed=7), sb.accounting_budget(data, 10) as budget:
        cycle = sb.ResearchCycleBudget(budget, .35)
        assert cycle.reserve('child', 2)
        with pytest.raises(KeyboardInterrupt if interrupt else RuntimeError) as caught:
            with sb.research_cycle(cycle, 'child'):
                for _ in range(3):
                    sb.run_accounted_backtest(data, lambda: None)
                if interrupt:
                    raise original
        if interrupt:
            assert caught.value is original
        else:
            assert type(caught.value).__name__ == 'ResearchCycleReservationExceeded'
        record = cycle.report()['failures']['child']
        assert record['actual_calls'] == budget.used == cycle.spent == 3
        assert record['reserved_calls'] == 2 and record['scope'] == 'search_calls'
        assert record['original_error_type'] == ('KeyboardInterrupt' if interrupt else None)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert next(row for row in rows if row['event'] == 'research_cycle_failure')['failure'] == record


def test_cycle_scope_excludes_separately_charged_preparation():
    budget = sb.BacktestBudget(object(), 10, separate_preparation=True)
    cycle = sb.ResearchCycleBudget(budget, .35)
    assert cycle.reserve('child', 2)
    with sb.research_cycle(cycle, 'child'):
        budget.preparing = True
        for _ in range(4):
            budget.charge()
        budget.preparing = False
        budget.charge()
    assert budget.preparation_used == 4 and budget.used == cycle.spent == 1
    assert cycle.report()['scope'] == 'search_calls'


def test_invalid_candidate_cannot_hide_a_cycle_overrun():
    budget = sb.BacktestBudget(object(), 10)
    cycle = sb.ResearchCycleBudget(budget, .35)
    assert cycle.reserve('child', 2)
    original = ev.CandidateInvalidError('invalid after paid calls')
    with pytest.raises(sb.ResearchCycleReservationExceeded) as caught:
        with sb.research_cycle(cycle, 'child'):
            for _ in range(3):
                budget.charge()
            raise original
    assert caught.value.__cause__ is original
    assert caught.value.details['actual_calls'] == budget.used == 3


def test_retried_invalid_formula_retains_all_paid_calls(monkeypatch):
    data = SimpleNamespace(fitness_diagnostics={})
    tree = Node('close')
    def invalid(*args):
        sb.charge_backtest(data)
        raise ev.CandidateInvalidError('synthetic invalid account')
    monkeypatch.setattr(ev, '_training_evaluate', invalid)
    cfg = SearchConfig(population=1, generations=1, max_depth=0, max_nodes=1,
                       max_attempts=2, initial_trees=(tree,), search_evaluation_budget=2)
    with sb.accounting_budget(data, 4) as budget:
        result = ev._search(data, cfg)
        assert budget.used == 2
    assert result.evaluations == 2 and not result.candidates
    assert data.fitness_diagnostics[expression_hash(tree)]['training_backtest_calls'] == 2


def test_candidate_call_totals_are_scoped_to_one_search(monkeypatch):
    data = SimpleNamespace(fitness_diagnostics={})
    tree = Node('close')
    def evaluate(*args):
        sb.charge_backtest(data)
        return (1.,), True, (), None, 1
    monkeypatch.setattr(ev, '_training_evaluate', evaluate)
    cfg = SearchConfig(population=1, generations=1, max_depth=0, max_nodes=1,
                       initial_trees=(tree,), search_evaluation_budget=1)
    for _ in range(2):
        with sb.accounting_budget(data, 3) as budget:
            ev._search(data, cfg)
            assert data.fitness_diagnostics[expression_hash(tree)]['training_backtest_calls'] == budget.used == 1
