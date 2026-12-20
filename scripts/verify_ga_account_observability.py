"""Compare saved pre-change fitness with observations on synthetic accounts only."""
import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Genetic_Algorithm import cost_fitness as current
from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec, oracle_tree
from Genetic_Algorithm.daily_intraday.expression import expression_hash, node_count
from Genetic_Algorithm.search_budget import accounting_budget
from factor_common.labels import make_labels
from scripts.verify_ga_raw_account_reuse import configuration, synthetic_inputs
from scripts.verify_ga_telemetry import assert_same


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-cost', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('Genetic_Algorithm._pre_observation_cost', args.reference_cost)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    config = replace(configuration(), raw_account_reuse=True)
    synthetic = SyntheticControlSpec(42001, .003, state_schedule='independent_periodic_v1')
    tree = oracle_tree(synthetic)
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
               [args.reference_cost, Path(__file__), Path('Genetic_Algorithm/cost_fitness.py'),
                Path('Genetic_Algorithm/account_diagnostics.py')]}
    write_artifact(output / 'plan.json', {'kind': 'synthetic_account_observability_equivalence_v1',
        'source_hashes': sources, 'config': asdict(config), 'synthetic_spec': asdict(synthetic),
        'market_data_loaded': False, 'candidate_id': expression_hash(tree),
        'comparison': 'score/direction/reasons/all pre-existing diagnostics/ledgers/positions/calls identical'}, immutable=True)
    reference, rows = None, []
    for name, engine in [('before', legacy), ('after', current)]:
        data = synthetic_inputs(synthetic)
        values = evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index]
        labels = make_labels(data.opens, config.hold_days)
        start = (data.stage.start.to_period('Q') + 1).start_time
        with accounting_budget(data, config.search_backtest_budget) as budget:
            score = engine.score_all_costs(values, labels, data, config, node_count(tree), baseline_tree=tree)
            dual = engine.evaluate_dual_window(values, data, config, score[3], start, data.stage.end, include_positions=True)
            full = engine.evaluate_cost_window(values, data, config, score[3], data.stage.start, data.stage.end, include_positions=True)
            report = budget.report()
        diagnostics = dict(score[4])
        observations = diagnostics.pop('account_observability', None)
        comparable = (score[:4], diagnostics, dual, full, report)
        if reference is None:
            reference = comparable
        else:
            assert_same(reference, comparable)
            assert observations and observations['physical_call_delta'] == 2
            assert observations['accounts'] and all(a['status'] == 'AVAILABLE' for a in observations['accounts'])
            for a in observations['accounts']:
                assert set(a['scenarios']) == {'gross', 'trading_net', 'all_costs'}
        rows.append({'engine': name, 'budget': report, 'score': score[:4], 'account_observability': observations})
        print(f'{name}: {budget.used} calls, direction={score[3]}, eligible={score[1]}', flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in sources.items())
    write_artifact(output / 'verification.json', {'status': 'passed', 'source_hashes': sources, 'rows': rows,
        'exact_preexisting_outputs_and_physical_calls_equal': True,
        'market_data_loaded': False, 'market_backtest_calls': 0, 'market_label_queries': 0,
        'real_synthetic_backtest_calls': sum(r['budget']['used'] for r in rows),
        'selection_inputs_unchanged': True, 'full_market_search_or_alpha_proved': False}, immutable=True)


if __name__ == '__main__':
    main()
