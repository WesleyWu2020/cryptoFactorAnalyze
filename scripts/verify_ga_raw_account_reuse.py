"""Check raw-account reuse on fixed synthetic signals without market data."""
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns
import argparse
import hashlib
import json
import resource
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec, make_synthetic_stage, oracle_tree
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import expression_hash, node_count
from Genetic_Algorithm.cost_fitness import (score_all_costs, evaluate_cost_window, evaluate_dual_window,
                                          training_regime_context, training_regime_check)
from Genetic_Algorithm.search_budget import accounting_budget, backtest_category, backtest_telemetry
from factor_common.labels import make_labels
from scripts.verify_ga_telemetry import assert_same


def configuration():
    return SearchConfig(fitness_mode='all_costs_sharpe', hold_days=3, n_groups=5, render_reports=False,
        chronological_search=True, chronological_promotion=True, constrained_templates=True,
        baseline_guided_search=True, quality_diversity_elites=True, layered_elites=True,
        training_parameter_stability=True, robust_net_objective=True, parameter_plateau_fitness=True,
        cross_regime_elites=True, temporal_state_selection=True, training_reference_objective='similarity_only',
        stability_mode='continuous_leave_best_out', search_backtest_budget=64)


def synthetic_inputs(spec):
    stage = Stage('walk_forward_train', '2024-01-01', '2024-12-31')
    dates = pd.date_range(stage.start - pd.Timedelta(days=240), stage.end, name='date')
    columns = pd.Index([f'CONTROL{i:02d}USDT' for i in range(50)], name='instrument')
    blank = pd.DataFrame(np.nan, index=dates, columns=columns)
    template = StageData(stage, {'close': blank}, blank, blank, blank.loc[stage.start:], 'synthetic-axes', {})
    return make_synthetic_stage(template, spec)


def verify(output):
    root = Path(__file__).resolve().parents[1]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = configuration()
    spec = SyntheticControlSpec(42001, .003, state_schedule='independent_periodic_v1')
    tree = oracle_tree(spec)
    sources = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in (
        'Genetic_Algorithm/config.py', 'Genetic_Algorithm/cost_fitness.py', 'Genetic_Algorithm/search_budget.py',
        'Genetic_Algorithm/evolution.py', 'factor_common/backtest.py', 'scripts/verify_ga_raw_account_reuse.py')}
    write_artifact(output / 'plan.json', {
        'kind': 'synthetic_raw_account_reuse_fixed_sequence_v1', 'config': asdict(base), 'synthetic_spec': asdict(spec),
        'candidate_expression_id': expression_hash(tree), 'order': [False, True, True, False],
        'sequence': ['base score', 'dual scoring window with positions', 'funded full window with positions',
                     'funded scoring window with positions', 'regime check'],
        'source_sha256': sources, 'market_data_loaded': False, 'validation_outcomes_loaded': False,
        'acceptance': 'exact equality of ledgers/returns/positions, score/direction/reasons and state-check outcome; fewer actual calls',
    }, immutable=True)
    reference, rows = None, []
    for index, enabled in enumerate((False, True, True, False)):
        data, cfg = synthetic_inputs(spec), replace(base, raw_account_reuse=enabled)
        values = evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index]
        labels = make_labels(data.opens, cfg.hold_days)
        context = training_regime_context(data, cfg)
        start = (data.stage.start.to_period('Q') + 1).start_time
        log = output / f'run_{index:02d}.jsonl'
        started = perf_counter_ns()
        with backtest_telemetry(log, arm=f'synthetic_reuse_{enabled}', seed=cfg.seed) as recorder:
            with accounting_budget(data, cfg.search_backtest_budget) as budget:
                with backtest_category('base_fitness', candidate_id=expression_hash(tree)):
                    score = score_all_costs(values, labels, data, cfg, node_count(tree), baseline_tree=tree)
                    assert score[3] in (-1, 1) and 'score' in score[4], score[2]
                    dual = evaluate_dual_window(values, data, cfg, score[3], start, data.stage.end, include_positions=True)
                    full = evaluate_cost_window(values, data, cfg, score[3], data.stage.start, data.stage.end, include_positions=True)
                    funded = evaluate_cost_window(values, data, cfg, score[3], start, data.stage.end, include_positions=True)
                with backtest_category('training_regime_checks', candidate_id=expression_hash(tree)):
                    regime = training_regime_check(values, data, cfg, score[3], context)
                actual = (score, dual, full, funded, regime)
                if reference is None:
                    reference = actual
                else:
                    assert_same(reference, actual)
                report = budget.report()
        elapsed = perf_counter_ns() - started
        assert recorder.report()['complete']
        events = [json.loads(line) for line in log.read_text().splitlines()]
        starts = sum(e['event'] == 'call_start' for e in events)
        ends = [e for e in events if e['event'] == 'call_end']
        assert starts == len(ends) == report['used'] and all(e['outcome'] == 'returned' for e in ends)
        rows.append({'enabled': enabled, 'actual_calls': report['used'], 'elapsed_ns': elapsed,
                     'backtest_elapsed_ns': sum(e['elapsed_ns'] for e in ends),
                     'score': list(score[0]), 'eligible': score[1], 'direction': score[3], 'reasons': list(score[2]),
                     'regime_status': regime['status'], 'raw_cache': report.get('raw_account_reuse'),
                     'telemetry_sha256': hashlib.sha256(log.read_bytes()).hexdigest()})
    off = [r for r in rows if not r['enabled']]
    on = [r for r in rows if r['enabled']]
    assert len({r['actual_calls'] for r in off}) == len({r['actual_calls'] for r in on}) == 1
    assert on[0]['actual_calls'] < off[0]['actual_calls']
    for path, digest in sources.items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {'kind': 'synthetic_raw_account_reuse_equivalence_v1', 'passed': True,
              'market_data_loaded': False, 'validation_outcomes_loaded': False, 'uses_2026': False,
              'exact_score_direction_reasons_ledgers_returns_positions_and_regime_equality': True,
              'physical_calls_per_sequence': {'disabled': off[0]['actual_calls'], 'enabled': on[0]['actual_calls']},
              'total_synthetic_backtest_calls': sum(r['actual_calls'] for r in rows), 'runs': rows,
              'process_lifetime_peak_rss_bytes': peak if sys.platform == 'darwin' else peak * 1024,
              'timing_scope': 'two interleaved runs per mode; fixed synthetic sequence, not full market search or alpha evidence',
              'sources_unchanged_during_verification': True}
    write_artifact(output / 'verification.json', result, immutable=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.output_dir), ensure_ascii=False), flush=True)
