"""Telemetry must preserve results, exception identity, costs and scope boundaries."""
import json
from types import SimpleNamespace

import pytest

from Genetic_Algorithm.config import Stage
from Genetic_Algorithm import search_budget as sb
from Genetic_Algorithm.search_budget import (
    accounting_budget, backtest_category, backtest_identity, backtest_telemetry,
    run_accounted_backtest, BacktestBudgetExhausted,
)
from scripts.verify_ga_telemetry import synthetic_case, verify


def stage_data():
    return SimpleNamespace(stage=Stage('walk_forward_train', '2024-01-01', '2024-06-30'),
                           fingerprint='synthetic', audit={'accounting_fingerprint': 'accounting'})


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_default_path_has_no_telemetry_clock_hash_or_io(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('disabled telemetry performed work')
    monkeypatch.setattr(sb, 'perf_counter_ns', forbidden)
    monkeypatch.setattr(sb.hashlib, 'sha256', forbidden)
    data = stage_data()
    marker = object()
    with accounting_budget(data, 2) as budget:
        with backtest_category('base_fitness', candidate_id='candidate'):
            assert run_accounted_backtest(data, lambda: marker) is marker
            sb.record_cache_event(data, kind='candidate', status='hit', key='candidate')
        assert budget.used == 1 and 'telemetry' not in budget.report()


def test_nested_attribution_charges_once_and_restores_parent_context(tmp_path):
    path = tmp_path / 'events.jsonl'
    data, marker = stage_data(), object()
    with backtest_telemetry(path, arm='arm', seed=7) as recorder, accounting_budget(data, 3) as budget:
        with backtest_category('outer', candidate_id='parent'):
            with backtest_category('parameter_neighbors'), backtest_identity(reference_id='reference'):
                assert run_accounted_backtest(data, lambda: marker) is marker
            run_accounted_backtest(data, lambda: marker)
        assert budget.calls_by_category == {'parameter_neighbors': 1, 'outer': 1}
    starts = [r for r in events(path) if r['event'] == 'call_start']
    assert [(r['call_sequence'], r['category'], r['candidate_id']) for r in starts] == [
        (1, 'parameter_neighbors', 'parent'), (2, 'outer', 'parent')]
    assert starts[0]['reference_id'] == 'reference' and 'reference_id' not in starts[1]
    assert recorder.report()['complete'] and recorder.calls == 2
    assert sb.current_budget() is None and not sb.telemetry_enabled()


def test_exception_and_budget_exhaustion_do_not_change_charges(tmp_path):
    path, data = tmp_path / 'events.jsonl', stage_data()
    original = ValueError('intentional synthetic failure')
    def fail():
        raise original
    with backtest_telemetry(path, arm='failure', seed=7), accounting_budget(data, 1) as budget:
        with pytest.raises(ValueError) as raised:
            run_accounted_backtest(data, fail)
        assert raised.value is original and budget.used == 1
        with pytest.raises(BacktestBudgetExhausted):
            run_accounted_backtest(data, lambda: pytest.fail('must not run'))
        assert budget.used == 1
    rows = events(path)
    assert len([r for r in rows if r['event'] == 'call_start']) == 1
    end = next(r for r in rows if r['event'] == 'call_end')
    assert end['outcome'] == 'raised' and end['error_type'] == 'ValueError'
    assert 'intentional synthetic failure' not in path.read_text()
    assert next(r for r in rows if r['event'] == 'budget_rejected')['actual_call'] is False


def test_writer_failure_is_explicit_and_does_not_mask_work_or_exception(tmp_path, monkeypatch):
    data, marker = stage_data(), object()
    with backtest_telemetry(tmp_path / 'events.jsonl', arm='io_failure', seed=7) as recorder:
        def fail_write(*args):
            raise OSError('synthetic full disk')
        monkeypatch.setattr(recorder.handle, 'write', fail_write)
        with accounting_budget(data, 2) as budget:
            assert run_accounted_backtest(data, lambda: marker) is marker
            error = RuntimeError('calculation failed')
            def fail():
                raise error
            with pytest.raises(RuntimeError) as raised:
                run_accounted_backtest(data, fail)
            assert raised.value is error
            assert budget.used == 2
    assert recorder.failures == 1 and not recorder.report()['complete']
    assert sb.current_budget() is None and not sb.telemetry_enabled()


def test_no_overwrite_or_nested_session(tmp_path):
    path = tmp_path / 'events.jsonl'
    with backtest_telemetry(path, arm='one', seed=7):
        with pytest.raises(ValueError, match='nested'):
            with backtest_telemetry(tmp_path / 'nested.jsonl', arm='two', seed=7):
                pytest.fail('nested session started')
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        with backtest_telemetry(path, arm='one', seed=7):
            pytest.fail('overwrote existing telemetry')
    assert path.read_bytes() == before and not (tmp_path / 'nested.jsonl').exists()


def test_wrong_dataset_and_nontraining_context_are_not_recorded(tmp_path):
    path, data = tmp_path / 'events.jsonl', stage_data()
    other = stage_data()
    with backtest_telemetry(path, arm='scope', seed=7) as recorder, accounting_budget(data, 2) as budget:
        run_accounted_backtest(other, lambda: None)
        assert budget.used == 0
        data.stage = Stage('walk_forward_validation', '2025-07-01', '2025-09-30')
        run_accounted_backtest(data, lambda: None)
        assert budget.used == 1 and recorder.skipped == 2
    assert not [r for r in events(path) if r['event'] == 'call_start']
    assert not recorder.report()['complete']


def test_search_scope_seed_is_checked_before_search_work(tmp_path):
    data = stage_data()
    with backtest_telemetry(tmp_path / 'events.jsonl', arm='seed', seed=7):
        with pytest.raises(ValueError, match='seed differs'):
            sb.validate_telemetry_search(8, data)
        with pytest.raises(ValueError, match='enabled backtest accounting'):
            sb.validate_telemetry_search(7, data, accounting_enabled=False)
        data.stage = Stage('test', '2026-01-01', '2026-01-02')
        with pytest.raises(ValueError, match='bounded training'):
            sb.validate_telemetry_search(7, data)


def test_preparation_cache_identity_changes_are_visible_without_new_cache_semantics(tmp_path):
    from Genetic_Algorithm.cost_fitness import evaluate_dual_window
    path = tmp_path / 'events.jsonl'
    data, cfg, values = synthetic_case()
    with backtest_telemetry(path, arm='cache_identity', seed=cfg.seed), accounting_budget(data, 10, separate_preparation=True) as budget:
        budget.preparing = True
        with backtest_category('fixed_baselines', candidate_id='base'):
            for direction in (1, 1, -1):
                evaluate_dual_window(values, data, cfg, direction, data.stage.start, data.stage.end)
        assert budget.preparation_used == 2 and budget.used == 0 and budget.cache_hits == 1
    cache = [r for r in events(path) if r['event'] == 'cache' and r['status'] in {'hit', 'miss'}]
    assert [r['status'] for r in cache] == ['miss', 'hit', 'miss']
    assert cache[0]['cache_key_digest'] == cache[1]['cache_key_digest'] != cache[2]['cache_key_digest']
    assert all(r['candidate_id'] == 'base' for r in cache)


def test_real_synthetic_ledgers_are_exactly_equal_and_no_raw_values_are_logged(tmp_path):
    result = verify(tmp_path / 'verification')
    assert result['passed'] and result['total_synthetic_backtest_calls'] == 6
    rows = events(tmp_path / 'verification/training.jsonl')
    prohibited = {'returns', 'ledger', 'positions', 'values', 'metrics', 'factor', 'future_ret'}
    assert all(not prohibited.intersection(row) for row in rows)
    assert all(r.get('profile', {}).get('rebalance_days', 3) == 3 for r in rows)
    assert rows[-1]['complete']


def test_search_trajectory_and_qualification_are_unchanged_with_telemetry(tmp_path, monkeypatch):
    from test_frontier_decision_budget import simulated

    def strip_telemetry(value):
        if isinstance(value, dict):
            return {k: strip_telemetry(v) for k, v in value.items() if k != 'telemetry'}
        if isinstance(value, (list, tuple)):
            return [strip_telemetry(v) for v in value]
        return value

    # The fixture simulates calls with charge_backtest, without invoking a real ledger.
    # Such charges must be visible as incomplete physical-call coverage, not fake timings.
    with monkeypatch.context() as first:
        old, old_calls, old_observed, old_checks = simulated(first, seed=7)
    with monkeypatch.context() as second:
        with backtest_telemetry(tmp_path / 'search.jsonl', arm='simulated_search', seed=7) as recorder:
            new, new_calls, new_observed, new_checks = simulated(second, seed=7)
    assert old_calls == new_calls and old_observed == new_observed and old_checks == new_checks
    assert old.candidates == new.candidates and old.pending_candidates == new.pending_candidates
    assert old.fitness_diagnostics == new.fitness_diagnostics
    assert strip_telemetry(old.generation_log) == strip_telemetry(new.generation_log)
    assert strip_telemetry(old.research_diagnostics) == strip_telemetry(new.research_diagnostics)
    assert recorder.charges == len(new_calls) > 0 and recorder.calls == 0
    assert not recorder.report()['complete']
