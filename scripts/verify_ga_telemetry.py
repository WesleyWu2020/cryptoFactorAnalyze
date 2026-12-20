"""Verify telemetry on deterministic synthetic ledgers; never load market files."""
from contextlib import nullcontext
from types import SimpleNamespace
from pathlib import Path
import argparse
import hashlib
import json
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.cost_fitness import evaluate_cost_window, evaluate_dual_window
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.diagnostic_controls import make_synthetic_stage, SyntheticControlSpec
from Genetic_Algorithm.search_budget import accounting_budget, backtest_category, backtest_telemetry


def synthetic_case():
    stage = Stage('walk_forward_train', '2024-01-01', '2024-06-30')
    dates = pd.date_range(stage.start - pd.Timedelta(days=240), stage.end, name='date')
    columns = pd.Index([f'CONTROL{i:02d}USDT' for i in range(50)], name='instrument')
    unused = pd.DataFrame(np.nan, index=dates, columns=columns)
    template = StageData(stage, {'close': unused}, unused, unused, unused.loc[stage.start:], 'axes-only', {})
    data = make_synthetic_stage(template, SyntheticControlSpec(42001, .003, state_schedule='independent_periodic_v1'))
    cfg = SearchConfig(seed=42001, fitness_mode='all_costs_sharpe', hold_days=3,
                       n_groups=5, render_reports=False)
    # Enable only the existing fold-local preparation cache, not other search policies.
    cfg = SimpleNamespace(**{**cfg.__dict__, 'behavior_account_search': True})
    values = data.features['close'].pct_change(fill_method=None).loc[data.opens.index]
    return data, cfg, values


def assert_same(left, right):
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    elif isinstance(left, pd.Series):
        pd.testing.assert_series_equal(left, right, check_exact=True)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    else:
        assert left == right


def verify(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    outcomes, budgets, timings = [], [], []
    for enabled in (False, True):
        data, cfg, values = synthetic_case()
        scope = backtest_telemetry(output / 'training.jsonl', arm='synthetic_fixed_sequence', seed=cfg.seed) if enabled else nullcontext()
        started = perf_counter_ns()
        with scope as recorder, accounting_budget(data, 20, separate_preparation=True) as budget:
            budget.preparing = True
            with backtest_category('fixed_baselines', candidate_id='fixed_synthetic_signal'):
                first = evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end, include_positions=True)
                cached = evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end, include_positions=True)
                funded = evaluate_cost_window(values, data, cfg, 1, data.stage.start, data.stage.end, include_positions=True)
            budget.preparing = False
            with backtest_category('training_regime_checks', candidate_id='fixed_synthetic_signal'):
                uncached = evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end, include_positions=True)
            assert_same(first, cached)
            assert_same(first, uncached)
            for scenario in ('trading_net', 'all_costs'):
                assert first[scenario]['ledger'].index.equals(cached[scenario]['ledger'].index)
            outcomes.append((first, cached, funded, uncached))
            report = budget.report()
            report.pop('telemetry', None)
            budgets.append(report)
        timings.append(perf_counter_ns() - started)
        if recorder is not None:
            assert recorder.report()['complete'] and recorder.calls == budget.used + budget.preparation_used == 3
    assert_same(outcomes[0], outcomes[1])
    assert budgets[0] == budgets[1]
    events = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
    starts, ends = [[r for r in events if r['event'] == name] for name in ('call_start', 'call_end')]
    assert len(starts) == len(ends) == 3
    assert [r['call_sequence'] for r in starts] == [1, 2, 3]
    assert [r['call_sequence'] for r in ends] == [1, 2, 3]
    assert all(r['outcome'] == 'returned' and r['elapsed_ns'] >= 0 for r in ends)
    assert events[-1]['event'] == 'session_end' and events[-1]['complete']
    result = {'kind': 'synthetic_telemetry_equivalence_v1', 'passed': True,
              'source': 'deterministic synthetic data, 2024-01-01 to 2024-06-30',
              'market_data_loaded': False, 'validation_outcomes_loaded': False, 'uses_2026': False,
              'ledger_metrics_returns_and_weighted_positions_exactly_equal': True,
              'budgets_exactly_equal': True, 'budget': budgets[0],
              'physical_calls_per_run': 3, 'total_synthetic_backtest_calls': 6,
              'session_complete': True, 'elapsed_ns': {'disabled': timings[0], 'enabled': timings[1]},
              'timing_scope': 'single sequential pair including cold initialization; not a speed benchmark',
              'telemetry_bytes_sha256': hashlib.sha256((output / 'training.jsonl').read_bytes()).hexdigest()}
    write_artifact(output / 'verification.json', result, immutable=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.output_dir), ensure_ascii=False), flush=True)
