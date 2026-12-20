"""Replay two frozen training accounts once, retaining all raw cash-flow tables.

Run in a fresh python -B process. Business imports come exclusively from the
specified immutable runtime; this observer never changes that snapshot.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_inputs(root, manifest):
    for row in manifest['files']:
        path = root / row['path']
        if (not path.resolve().is_relative_to(root) or path.stat().st_nlink != 1
                or path.stat().st_mode & 0o222 or path.stat().st_size != row['size']
                or digest(path) != row['sha256']):
            raise ValueError(f'frozen input changed: {row["path"]}')


def cashflow_summary(ledger, initial_equity):
    """Reconcile each account's cash units, without subtracting CAGR values."""
    import numpy as np
    import pandas as pd
    fields = ['price_pnl', 'fee', 'slippage', 'funding_cashflow', 'trade_notional']
    if ledger.empty or not np.isfinite(ledger[['equity', 'return', *fields]].to_numpy()).all():
        raise ValueError('empty or nonfinite ledger')
    previous = ledger['equity'].shift(1, fill_value=initial_equity)
    expected = ledger['price_pnl'] + ledger['funding_cashflow'] - ledger['fee'] - ledger['slippage']
    residual = float((ledger['equity'] - previous - expected).abs().max())
    if residual > max(1e-8, initial_equity * 1e-10):
        raise ValueError('cash-flow ledger does not reconcile')
    if not np.allclose(ledger['return'], ledger['equity'] / previous - 1, rtol=1e-10, atol=1e-12):
        raise ValueError('return ledger does not reconcile')
    return {'cash_unit': 'account quote currency', 'initial_equity': initial_equity,
            'final_equity': float(ledger['equity'].iloc[-1]),
            **{k: float(ledger[k].sum()) for k in fields}, 'max_cashflow_residual': residual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origin', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    origin, output = args.origin.resolve(), args.output.resolve()
    runtime, inputs = Path(str(origin) + '.runtime'), Path(str(origin) + '.inputs')
    sys.path.insert(0, str(runtime))
    import numpy as np
    import pandas as pd
    from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
    from Genetic_Algorithm.runtime_snapshot import verify_runtime_snapshot
    from Genetic_Algorithm.pressure_response_experiment import load_design
    from Genetic_Algorithm.pressure_response import research_bank
    from Genetic_Algorithm.daily_intraday.expression import expression_hash
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.cost_fitness import _run_window_backtest, cost_profile, _cacheable_raw_account
    from Genetic_Algorithm.search_budget import accounting_budget, backtest_telemetry, backtest_category
    from factor_common.metrics import _ledger_summary
    if any(not Path(sys.modules[n].__file__).resolve().is_relative_to(runtime)
           for n in ('Genetic_Algorithm.cost_fitness', 'factor_common.backtest', 'Genetic_Algorithm.data')):
        raise ValueError('business modules must come from frozen runtime')
    frozen_runtime = verify_runtime_snapshot(runtime)
    frozen_inputs = read_verified_manifest(inputs / 'snapshot.json')
    original = read_verified_manifest(origin / 'summary.json')
    training_summary = read_verified_manifest(origin / 'training/summary.json')
    training_plan = read_verified_manifest(origin / 'training/experiment.json')
    if (original['training_summary_sha256'] != training_summary['sha256']
            or training_summary['plan_sha256'] != training_plan['sha256']):
        raise ValueError('origin training policy commitment changed')
    signal_policy = training_plan.get('signal_eligibility')
    _, cfg, _ = load_design(runtime / 'launch_config.json')
    if (not frozen_inputs['training_only'] or frozen_inputs['last_loaded_stage_end'][:10] != '2025-06-30'
            or cfg.hold_days != 3 or cfg.n_groups != 5):
        raise ValueError('unexpected frozen protocol')
    bank = {name: research_bank()[name] for name in ('interaction', 'response')}
    identities = {name: {'expression_id': expression_hash(tree), 'ast': asdict(tree),
                        'direction': original['rows'][name]['diagnostics']['direction']}
                  for name, tree in bank.items()}
    if any(row['direction'] != 1 or row['expression_id'] != original['rows'][name]['expression_id']
           for name, row in identities.items()):
        raise ValueError('candidate or direction changed')
    scope = {'kind': 'post_result_fixed_pressure_account_diagnosis_v1', 'origin': str(origin),
             'runtime_sha256': frozen_runtime['sha256'], 'inputs_sha256': frozen_inputs['sha256'],
             'original_summary_sha256': original['sha256'], 'observer_sha256': digest(__file__),
             'candidates': identities, 'scoring_start': cfg.research_stage_plan.scoring_start,
             'scoring_end': cfg.research_stage_plan.scoring_end, 'physical_call_limit': 2,
             'profile': asdict(cost_profile(cfg, 1)), 'validation_outcomes_loaded': False,
             'uses_2026': False, 'registration': 'post-result exploratory diagnosis; no unseen OOS claim',
             'stop': 'exactly one raw account per frozen formula; fail without retry or retuning',
             'outcome_actions': {'gross_nonpositive': 'investigate prediction/timing; no cost-only repair',
                 'gross_positive_net_nonpositive': 'investigate one turnover change at original costs/horizon',
                 'invalid': 'repair measurement before mechanism inference'}}
    check_inputs(inputs, frozen_inputs)
    if args.prepare:
        output.mkdir(parents=True, exist_ok=False)
        write_artifact(output / 'plan.json', {**scope, 'frozen_at': datetime.now(timezone.utc).isoformat()}, immutable=True)
        print(f'Frozen two-call plan: {output}', flush=True)
        return
    plan = read_verified_manifest(output / 'plan.json')
    if any(plan[k] != v for k, v in json.loads(json.dumps(scope)).items()):
        raise ValueError('diagnostic plan changed')
    write_artifact(output / 'started.json', {'at': datetime.now(timezone.utc).isoformat(),
                   'plan_sha256': plan['sha256']}, immutable=True)
    try:
        data = load_stage(inputs / 'crypto_quant.h5', cfg.research_stage_plan.training_stage,
                          cfg.max_history, stage_fields(cfg), include_accounting=True, bounded_intraday=True,
                          **({'signal_eligibility': signal_policy} if signal_policy else {}))
        write_artifact(output / 'data_audit.json', {'fingerprint': data.fingerprint, 'audit': data.audit}, immutable=True)
        rows = {}
        with backtest_telemetry(output / 'telemetry.jsonl', arm='fixed_account_diagnosis', seed=cfg.seed) as recorder:
            with accounting_budget(data, 2) as budget:
                for name, tree in bank.items():
                    signal = evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index]
                    # Exact frozen evaluator recipe, including final label maturity.
                    start, end = pd.Timestamp(scope['scoring_start']), pd.Timestamp(scope['scoring_end'])
                    panel = signal.loc[start:end].copy()
                    signal_end = end - pd.Timedelta(days=1 + cfg.hold_days)
                    panel.loc[panel.index > signal_end] = np.nan
                    with backtest_category('fixed_account_diagnosis', candidate_id=expression_hash(tree)):
                        raw = _run_window_backtest(panel, data, cfg, cost_profile(cfg, 1), start, end, signal_end, 'dual')
                    candidate_dir = output / name
                    candidate_dir.mkdir()
                    for field, value in raw.items():
                        if field != 'scenarios':
                            if isinstance(value, pd.DataFrame):
                                value.to_parquet(candidate_dir / f'{field}.parquet')
                            else:
                                write_artifact(candidate_dir / f'{field}.json', {'value': value}, immutable=True)
                    row = {}
                    for scenario, account in raw['scenarios'].items():
                        target = candidate_dir / scenario
                        target.mkdir()
                        metadata = {}
                        for key, value in account.items():
                            if isinstance(value, pd.DataFrame):
                                value.to_parquet(target / f'{key}.parquet')
                            else:
                                metadata[key] = value
                        write_artifact(target / 'metadata.json', metadata, immutable=True)
                        metrics = _ledger_summary(account['ledger'], periods_per_year=365)
                        if scenario in ('trading_net', 'all_costs'):
                            expected = original['rows'][name]['diagnostics']['three_day_accounts'][scenario]
                            for key, value in expected.items():
                                if value is not None and not np.isclose(metrics[key], value, rtol=1e-10, atol=1e-12):
                                    raise ValueError(f'frozen replay differs: {name}/{scenario}/{key}')
                        row[scenario] = {'metrics': metrics, 'cashflows': cashflow_summary(account['ledger'], scope['profile']['initial_equity'])}
                    if not _cacheable_raw_account(raw, end):
                        raise ValueError('incomplete or unliquidated raw account')
                    axes = [a['ledger'].index for a in raw['scenarios'].values()]
                    if not all(axes[0].equals(a) for a in axes):
                        raise ValueError('scenario dates differ')
                    rows[name] = row
                    write_artifact(output / f'{name}_summary.json', row, immutable=True)
                    print(f'{name}: raw tables saved; frozen net metrics reproduced', flush=True)
                calls = budget.used
        if calls != 2 or not recorder.report()['complete']:
            raise ValueError('two physical calls did not reconcile')
        check_inputs(inputs, frozen_inputs)
        if verify_runtime_snapshot(runtime) != frozen_runtime:
            raise ValueError('origin runtime changed')
        if read_verified_manifest(origin / 'summary.json') != original:
            raise ValueError('origin result changed')
        files = {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}
        write_artifact(output / 'summary.json', {'status': 'diagnosis_complete', 'rows': rows,
            'physical_calls': calls, 'telemetry': recorder.report(), 'plan_sha256': plan['sha256'],
            'artifact_hashes': files, 'origin_unchanged': True, 'uses_2026': False,
            'validation_outcomes_loaded': False, 'new_factor_certified': False}, immutable=True)
        print(f'Completed {calls} physical calls: {output}', flush=True)
    except Exception as exc:
        write_artifact(output / 'failure.json', {'error_type': type(exc).__name__, 'error': str(exc)}, immutable=True)
        raise


if __name__ == '__main__':
    main()
