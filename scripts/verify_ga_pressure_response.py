"""Synthetic bank -> cutoff -> export/loader -> real 3-day dual-account checks."""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.cost_fitness import evaluate_dual_window
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import expression_hash
from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec
from Genetic_Algorithm.export import export_factor
from Genetic_Algorithm.pressure_response import research_bank
from Genetic_Algorithm.search_budget import accounting_budget, backtest_telemetry
from factor_common.loader import load_factor
from scripts.verify_ga_raw_account_reuse import configuration, synthetic_inputs


def verify(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = replace(configuration(), seed=42001, raw_account_reuse=True)
    sources = ['Genetic_Algorithm/pressure_response.py', 'Genetic_Algorithm/evolution.py',
               'Genetic_Algorithm/search_budget.py', 'factor_common/data_provider.py',
               'factor_common/loader.py', 'Genetic_Algorithm/export.py', 'scripts/verify_ga_pressure_response.py']
    write_artifact(output / 'plan.json', {'kind': 'synthetic_pressure_response_verification_v1',
        'seed': cfg.seed, 'candidate_ids': {k: expression_hash(t) for k, t in research_bank().items()},
        'source_sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
        'market_data_loaded': False, 'hold_days': 3, 'n_groups': 5,
        'fee_per_side': .0005, 'slippage_per_side': .001,
        'acceptance': 'prefix and loader exact equality including NaNs; all real account calls reconcile; no alpha claim'}, immutable=True)
    data = synthetic_inputs(SyntheticControlSpec(42001, .003, state_schedule='independent_periodic_v1'))
    axes = data.features['close']
    rng = np.random.default_rng(cfg.seed)
    pressure = pd.DataFrame(np.tanh(rng.normal(size=axes.shape)), index=axes.index, columns=axes.columns)
    response = pd.DataFrame(rng.normal(size=axes.shape), index=axes.index, columns=axes.columns)
    data.features.update(event_pressure_5m_daily_v4=pressure, event_response_5m_daily_v4=response)
    rows = {}
    with backtest_telemetry(output / 'telemetry.jsonl', arm='synthetic_pressure_response', seed=cfg.seed) as recorder:
        with accounting_budget(data, 16) as budget:
            for name, tree in research_bank().items():
                full = evaluate_tree(tree, data.features, data.eligible)
                cutoffs = []
                for day in ('2024-06-30', '2024-09-30', '2024-11-30'):
                    prefix = evaluate_tree(tree, {k: v.loc[:day] for k, v in data.features.items()}, data.eligible.loc[:day])
                    pd.testing.assert_frame_equal(full.loc[:day], prefix)
                    delta = np.abs(full.loc[:day].to_numpy() - prefix.to_numpy())
                    maximum = float(np.nanmax(delta)) if np.isfinite(delta).any() else 0.
                    cutoffs.append({'cutoff': day, 'max_abs_diff': maximum, 'nan_mask_equal': True})
                exported = export_factor({'tree': tree}, output / 'exports', direction=1)
                loaded = load_factor(exported.path).calc_factor({**data.features, '__eligible__': data.eligible})
                pd.testing.assert_frame_equal(full, loaded)
                signal = full.loc[data.opens.index]
                dual = evaluate_dual_window(signal, data, cfg, 1, '2024-04-01', '2024-12-31', include_positions=True)
                assert dual['all_costs']['returns'].index.equals(dual['trading_net']['returns'].index)
                rows[name] = {'cutoffs': cutoffs, 'loader_exact': True,
                              'ledger_days': len(dual['all_costs']['returns']), 'direction': 1}
            physical_calls = budget.used
    assert physical_calls == 5 and recorder.report()['complete']
    write_artifact(output / 'verification.json', {'status': 'passed', 'rows': rows,
        'real_synthetic_backtest_calls': physical_calls, 'telemetry': recorder.report(),
        'market_data_loaded': False, 'validation_outcomes_loaded': False,
        'independent_factor_effectiveness_established': False}, immutable=True)
    print(f'Five bank members, 15 exact cutoff checks, loader equality, {physical_calls} real synthetic backtests passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    verify(parser.parse_args().output)
