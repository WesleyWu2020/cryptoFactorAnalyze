"""Paired RankIC/net-Sharpe selection on a frozen portfolio research panel.

Both selectors share regression training and validation predictions. This is
an offline model-selection experiment, not a direct Sharpe training loss.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from html import escape
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from factor_common.metrics import _daily_ic, summarize_returns
from factor_common.reporting import _chart_block, _line_chart
from factor_common.validation import scan_future_leaks
from portfolio.fixed_artifacts import TABLES
from portfolio.fixed_audit import compare_matrix
from portfolio.improvement import common_universe
from portfolio.main_walkforward import file_hash, read_panel
from portfolio.portfolio_builder.composite import composite_targets
from portfolio.portfolio_builder.fixed_weights import combine_targets
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows

from .artifacts import _json_safe, _package_versions, write_json
from .config import Config, Fold
from .dataset import FeatureMap, rank_panel, stack_matrix
from .models import candidate_bank, fit_model
from .scoring import rank_candidates
from .targets import build_targets, partition_masks
from .training import save_quarter
from .validation import static_scan


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'reports/portfolio/quarterly_sharpe_oos_20260701_20261002'
LABELS = {'ml_rankic': 'ML 按RankIC选择', 'ml_sharpe': 'ML 按净夏普选择',
          'equal': '七因子等权', 'expanding': '原Expanding最大夏普'}
PERIODS = {
    '2025': ('2025-01-01', '2025-12-31'),
    '2026H1': ('2026-01-01', '2026-06-30'),
    '2026Q3': ('2026-07-01', '2026-09-30'),
    'recent94': ('2026-07-01', '2026-10-02'),
    '2026YTD': ('2026-01-01', '2026-10-02'),
    'full': ('2025-01-01', '2026-10-02'),
}
LIMITATION = ('DEVELOPMENT_DIAGNOSTIC：2026已查看，因子名单回溯发现；'
              '季度模型因果正确不等于整体策略未见样本外。两ML方案仅候选选择标准不同，'
              '回归损失与RMSE早停相同；不是直接夏普损失训练。'
              '同币池、5组、总名义敞口50%、次日open、手续费5bps、滑点10bps、实际资金费。'
              '2026-10-02开盘清仓含终止成本，365天年化、无风险利率零。'
              '未建模盘口冲击、保证金和强平；有限候选不保证最优。')


def feature_panel(panel):
    """Use only same-date common factor availability and cross-sectional ranks."""
    common = common_universe(panel)
    eligible = stack_matrix(common)
    index = eligible.index[eligible.to_numpy(dtype=bool)]
    frame = pd.DataFrame({name: rank_panel(stack_matrix(values.where(common))).reindex(index)
                          for name, values in panel.values.items()}, index=index)
    return frame.sort_index(), common


def execution_fold(window):
    """Model available on D-1 for execution D; last evidence is D-2."""
    effective = pd.Timestamp(window['effective_date'])
    return Fold(str(effective.to_period('Q')), pd.Timestamp(window['train_start']),
                effective - pd.DateOffset(months=3) - pd.Timedelta(days=1),
                effective - pd.Timedelta(days=1),
                pd.Timestamp(window['test_end']) - pd.Timedelta(days=1))


def prepare(panel, fold, config, feature_frame=None):
    known = fold.retrain_at - pd.Timedelta(days=1)
    history = panel.slice(fold.history_start, known)
    frame, common = feature_panel(history)
    if feature_frame is not None:
        # The baseline seven-factor pool remains fixed. Extra missing features
        # must not shrink the training, label or tradable cross section.
        frame = feature_frame.reindex(frame.index)
    masks = partition_masks(frame.index, fold, config.holding_days)
    features = FeatureMap.fit(frame.loc[masks['fit']], config.coverage)
    if not set(panel.names).issubset(features.factors):
        raise ValueError('paired experiment requires all baseline features admitted')
    X, present = features.transform(frame)
    targets = build_targets(history.opens, common, config).reindex(X.index)
    supervised = present & targets.target.notna()
    rows = {name: X.index[mask & supervised.to_numpy()] for name, mask in masks.items()}
    for name, minimum in [('fit', config.min_fit_dates), ('validation', config.min_val_dates)]:
        if rows[name].get_level_values('date').nunique() < minimum:
            raise ValueError(f'insufficient {name} dates')
    exits = {name: targets.loc[index, 'exit_date'].max() for name, index in rows.items()}
    if not exits['fit'] < fold.validation_start or not exits['refit'] < fold.retrain_at:
        raise AssertionError('supervised target crosses knowledge boundary')
    known_frame = X.loc[rows['refit']].copy()
    known_frame['target'] = targets.loc[rows['refit'], 'target']
    from hashlib import sha256
    digest = sha256(pd.util.hash_pandas_object(known_frame, index=True).values.tobytes()).hexdigest()
    audit = {'quarter': fold.quarter, 'effective_date': fold.retrain_at + pd.Timedelta(days=1),
             'prediction_start': fold.retrain_at, 'knowledge_end': known,
             'validation_start': fold.validation_start, 'max_label_exit': exits,
             'rows': {name: len(index) for name, index in rows.items()},
             'selected_factors': list(features.factors), 'training_data_sha256': digest,
             'feature_admission': features.diagnostics}
    return X, targets, rows, features, audit


def score_targets(panel, score):
    """Apply exactly the existing portfolio grouping and exposure constraints."""
    score = score.reindex(index=panel.opens.index, columns=panel.opens.columns)
    score = score.where(common_universe(panel))
    unit, diagnostics = composite_targets(score, replace(panel.profile, gross_exposure=1., factor_direction=1),
                                         panel.config.min_valid_instruments)
    target, risk = combine_targets({'ml': unit}, {'ml': 1.}, panel.config)
    return target, diagnostics, risk


def choose(records, selector):
    if selector not in ('rankic', 'sharpe'):
        raise ValueError('unknown selector')
    return rank_candidates(records, ic_weight=float(selector == 'rankic'),
                           sharpe_weight=float(selector == 'sharpe'))


def fit_pair(panel, fold, config, directory=None, prediction_end=None, feature_frame=None):
    """Train each candidate once, then select/refit both with the same evidence."""
    X, targets, rows, features, audit = prepare(panel, fold, config, feature_frame)
    known = fold.retrain_at - pd.Timedelta(days=1)
    validation = panel.slice(fold.validation_start, known)
    # End signals two days before final liquidation, matching original engine.
    signal_end = known - pd.Timedelta(days=2)
    dates = X.index.get_level_values('date')
    inference_rows = X.index[(dates >= fold.validation_start) & (dates <= signal_end)]
    records, params_by_id = [], {}
    for identifier, params in candidate_bank('lightgbm', config):
        started = time.monotonic()
        model = fit_model('lightgbm', params, X.loc[rows['fit']], targets.loc[rows['fit'], 'target'], config,
                          X_val=X.loc[rows['validation']], y_val=targets.loc[rows['validation'], 'target'])
        predictions = pd.Series(model.predict(X.loc[inference_rows]), index=inference_rows).unstack('instrument')
        prediction_targets, _, _ = score_targets(validation, predictions)
        accounting = account_targets(validation, prediction_targets, signal_start=fold.validation_start,
                                     signal_end=signal_end, net_only=True)
        net = accounting['scenarios']['all_costs']
        if net['status'] != 'complete' or not net['diagnostics']['liquidation_reached']:
            raise ValueError(f'incomplete candidate validation {identifier}: {net["diagnostics"]}')
        if net['ledger'].index[-1] > known:
            raise AssertionError('validation account crosses knowledge cutoff')
        labels = targets.raw_return.unstack('instrument').reindex_like(predictions)
        ic = _daily_ic(predictions, labels).set_index('date')
        ic = ic.loc[ic.n_pairs.ge(config.min_pairs) & np.isfinite(ic.rank_ic)]
        if len(ic) < config.min_val_dates:
            raise ValueError('insufficient validation IC dates')
        metrics = summarize_returns(net['ledger']['return'], periods_per_year=365)
        record = {'candidate_id': identifier, 'params_json': json.dumps(params, sort_keys=True),
                  'rounds': model.rounds, 'status': 'valid', 'mean_rank_ic': float(ic.rank_ic.mean()),
                  'net_sharpe': metrics['sharpe'], 'net_return': metrics['total_return'],
                  'max_drawdown': metrics['max_drawdown'], 'ic_dates': len(ic),
                  'validation_ledger_end': net['ledger'].index[-1], 'seconds': time.monotonic() - started}
        if not np.isfinite(record['net_sharpe']):
            raise ValueError('nonfinite validation Sharpe')
        records.append(record)
        params_by_id[identifier] = params
        print(f'  {fold.quarter}/{identifier}: IC={record["mean_rank_ic"]:.4f} '
              f'SR={record["net_sharpe"]:.3f} rounds={model.rounds} {record["seconds"]:.1f}s', flush=True)

    stop = min(fold.prediction_end, pd.Timestamp(prediction_end)) if prediction_end is not None else fold.prediction_end
    infer = panel.slice(fold.retrain_at, stop)
    prediction_frame, common = feature_panel(infer)
    if feature_frame is not None:
        prediction_frame = feature_frame.reindex(prediction_frame.index)
    prediction_X, present = features.transform(prediction_frame)
    results = {}
    for selector in ('rankic', 'sharpe'):
        winner, table = choose(records, selector)
        row = table.loc[table.candidate_id.eq(str(winner))].iloc[0]
        params = params_by_id[str(winner)]
        model = fit_model('lightgbm', params, X.loc[rows['refit']], targets.loc[rows['refit'], 'target'],
                          config, rounds=int(row['rounds']))
        predictions = pd.Series(model.predict(prediction_X.loc[present]),
                                index=prediction_X.index[present], name='factor').reset_index()
        identity = f'{fold.quarter}_{selector}_{winner}_{audit["training_data_sha256"][:12]}'
        predictions['model_id'] = identity
        predictions['quarter'] = fold.quarter
        predictions['trained_before'] = fold.retrain_at
        receipt = _json_safe({**audit, 'selector': selector, 'winner': str(winner), 'params': params,
                             'rounds': int(row['rounds']), 'model_id': identity,
                             'validation_rank_ic': float(row.mean_rank_ic),
                             'validation_net_sharpe': float(row.net_sharpe)})
        coverage = common.sum(axis=1).rename('eligible').to_frame()
        coverage['predicted'] = predictions.groupby('date').size()
        coverage['coverage'] = coverage.predicted / coverage.eligible
        if directory is not None:
            save_quarter(Path(directory) / f'ml_{selector}' / fold.quarter, model, table, receipt,
                         predictions, coverage.reset_index())
            pd.DataFrame({'feature': model.columns,
                          'gain': model.estimator.booster_.feature_importance(importance_type='gain'),
                          'split': model.estimator.booster_.feature_importance(importance_type='split')}).to_csv(
                Path(directory) / f'ml_{selector}' / fold.quarter / 'feature_importance.csv', index=False)
        results[selector] = {'predictions': predictions, 'receipt': receipt, 'candidates': table}
        print(f'  SELECT {selector}: {winner}', flush=True)
    return results


def summarize(accounts, scores, panel, out, decisions):
    rows, quarter_rows, ic_rows, attribution_rows = [], [], [], []
    raw_labels = build_targets(panel.opens, common_universe(panel), Config(holding_days=1)).raw_return.unstack('instrument')
    for mode, accounting in accounts.items():
        score = scores[mode].reindex_like(raw_labels)
        ic = _daily_ic(score, raw_labels).set_index('date')
        ic['mode'] = mode
        ic_rows.append(ic)
        for scenario, account in accounting['scenarios'].items():
            ledger = account['ledger']
            if account['status'] != 'complete':
                raise ValueError(f'incomplete final account {mode}/{scenario}')
            for period, (start, end) in PERIODS.items():
                part = ledger.loc[start:end]
                metrics = summarize_returns(part['return'], periods_per_year=365)
                before = part.equity.iloc[0] / (1 + part['return'].iloc[0])
                turnover = part.trade_notional / (part.equity + part.fee + part.slippage)
                # Execution dates correspond to the preceding day's signals.
                signal_ic = ic.loc[pd.Timestamp(start) - pd.Timedelta(days=1):pd.Timestamp(end) - pd.Timedelta(days=2)]
                rows.append({'mode': mode, 'label': LABELS[mode], 'scenario': scenario, 'period': period,
                             'status': account['status'], **metrics, 'turnover': float(turnover.mean()),
                             'mean_rank_ic': float(signal_ic.rank_ic.mean())})
                if scenario == 'all_costs':
                    attribution_rows.append({'mode': mode, 'period': period,
                        **{name: float(part[name].sum() / before * 100) for name in
                           ['price_pnl', 'funding_cashflow', 'fee', 'slippage']},
                        'net_return_pp': metrics['total_return'] * 100})
            if scenario == 'all_costs':
                for quarter, part in ledger.groupby(ledger.index.to_period('Q')):
                    quarter_rows.append({'mode': mode, 'quarter': str(quarter),
                                         **summarize_returns(part['return'], periods_per_year=365)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(quarter_rows).to_csv(out / 'quarter_metrics.csv', index=False)
    pd.concat(ic_rows).to_parquet(out / 'daily_ic.parquet')
    pd.DataFrame(attribution_rows).to_csv(out / 'cost_attribution.csv', index=False)
    decision_frame = pd.DataFrame(decisions)
    decision_frame.to_csv(out / 'quarter_decisions.csv', index=False)
    curves = pd.DataFrame({mode: a['scenarios']['all_costs']['ledger'].equity for mode, a in accounts.items()})
    curves.to_csv(out / 'net_equity.csv', index_label='date')
    display_curves = pd.concat([pd.DataFrame(1., index=[curves.index[0]-pd.Timedelta(days=1)], columns=curves.columns), curves])
    chart = _line_chart('连续账户净值（含全部成本）', display_curves.index.strftime('%Y-%m-%d').tolist(),
                        {LABELS[k]: display_curves[k].tolist() for k in display_curves}, y_name='NAV')
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>ML RankIC与净夏普选择对比</title>',
            '<script src="https://assets.pyecharts.org/assets/v5/echarts.min.js"></script>',
            '<style>body{font:15px system-ui;margin:30px;color:#182838}p{line-height:1.7;max-width:1150px}'
            'table{border-collapse:collapse;font-size:13px}th,td{padding:8px;border:1px solid #ddd}.chart{height:470px}</style>',
            '<h1>ML RankIC 与组合净夏普选择对比</h1>', f'<p>{escape(LIMITATION)}</p>', _chart_block('ml_comparison_nav', chart)]
    markdown = ['# ML RankIC 与组合净夏普选择对比', '', LIMITATION, '']
    for period in PERIODS:
        part = metrics.loc[metrics.period.eq(period) & metrics.scenario.eq('all_costs'),
                           ['label', 'total_return', 'sharpe', 'max_drawdown', 'turnover', 'mean_rank_ic']].copy()
        part[['total_return', 'max_drawdown', 'turnover']] *= 100
        part.columns = ['方案', '净收益%', '净夏普', '最大回撤%', '日均换手%', 'RankIC']
        html += [f'<h2>{period}</h2>', part.to_html(index=False, float_format=lambda x: f'{x:.4f}')]
        markdown += [f'**{period}**', '', markdown_table(part), '']
    html += ['<h2>季度选择</h2>', decision_frame.to_html(index=False), '</html>']
    markdown += ['**季度选择**', '', markdown_table(decision_frame), '']
    (out / 'report.html').write_text(''.join(html), encoding='utf8')
    (out / 'assessment.md').write_text('\n'.join(markdown), encoding='utf8')
    return metrics


def markdown_table(frame):
    """Render this report without the optional tabulate dependency."""
    header = '| ' + ' | '.join(map(str, frame.columns)) + ' |'
    separator = '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append('| ' + ' | '.join(f'{x:.4f}' if isinstance(x, float) else str(x) for x in row) + ' |')
    return '\n'.join([header, separator, *rows])


def run(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'state.json').exists():
        raise FileExistsError('use a fresh experiment output directory')
    write_json(out / 'state.json', {'status': 'running'})
    original = json.loads((source / 'experiment.json').read_text())
    strategy = load_strategy_config(original['strategy_config'])
    if file_hash(original['strategy_config']) != original['strategy_config_sha256']:
        raise ValueError('original strategy configuration changed')
    panel = read_panel(strategy, source / 'inputs/panel')
    raw_store = source / 'inputs/crypto_quant.h5'
    raw_available = raw_store.is_file()
    if raw_available and file_hash(raw_store) != original['h5_sha256']:
        raise ValueError('frozen market store changed')
    critical = {path: digest for path, digest in original['code_hashes'].items()
                if any(token in path for token in ['/factor_common/', '/portfolio/', '/daily_pipeline/config.py'])
                or path in [str(member.path) for member in strategy.factors]}
    for path, digest in critical.items():
        if file_hash(path) != digest:
            raise ValueError(f'original critical source changed: {path}')
    config = Config(end='2026-10-02', holding_days=1, ic_weight=1., sharpe_weight=0.)
    search = SearchConfig(**original['search'])
    source_files = sorted((ROOT / 'ML_factor_mining').glob('*.py'))
    fingerprint = {str(path): file_hash(path) for path in source_files}
    fingerprint[original['strategy_config']] = file_hash(original['strategy_config'])
    input_files = [source / 'inputs/panel/metadata.json', source / 'audit.json']
    if raw_available:
        input_files.append(raw_store)
    input_files += sorted((source / 'inputs/panel').glob('*.parquet'))
    for mode in ('equal', 'expanding'):
        input_files += [source / mode / 'targets.parquet', source / mode / 'weights.parquet',
                        source / mode / 'all_costs/ledger.parquet']
    input_hashes = {str(path): file_hash(path) for path in input_files}
    plan = out / 'PLAN.md'
    experiment = {'classification': 'DEVELOPMENT_DIAGNOSTIC', 'strict_strategy_oos': False,
                  'source_run': str(source), 'source_manifest_sha256': file_hash(source / 'manifest.json'),
                  'plan_sha256': file_hash(plan) if plan.exists() else None,
                  'config': _json_safe(config), 'candidates': candidate_bank('lightgbm', config),
                  'source_hashes': {**critical, **fingerprint}, 'input_hashes': input_hashes,
                  'raw_h5_available': raw_available, 'historical_raw_h5_sha256': original['h5_sha256'],
                  'versions': _package_versions(),
                  'limitation': LIMITATION}
    write_json(out / 'experiment.json', experiment)
    score_matrices = {k: pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
                      for k in ('ml_rankic', 'ml_sharpe')}
    decisions, fits = [], {}
    windows = quarterly_windows(search, 'expanding')
    for window in windows:
        fold = execution_fold(window)
        print(f'FIT {fold.quarter}, knowledge={fold.retrain_at-pd.Timedelta(days=1)}', flush=True)
        pair = fit_pair(panel, fold, config, out)
        fits[fold.quarter] = pair
        for selector, result in pair.items():
            mode = f'ml_{selector}'
            values = result['predictions'].pivot(index='date', columns='instrument', values='factor')
            score_matrices[mode].loc[values.index, values.columns] = values
            receipt = result['receipt']
            decisions.append({key: receipt[key] for key in ['quarter', 'selector', 'effective_date', 'knowledge_end',
                             'winner', 'rounds', 'validation_rank_ic', 'validation_net_sharpe']})
    accounts, targets = {}, {}
    test_panel = panel.slice('2024-12-31', '2026-10-02')
    for mode, score in score_matrices.items():
        target, _, _ = score_targets(test_panel, score)
        targets[mode] = target
        accounts[mode] = account_targets(test_panel, target, signal_start='2024-12-31', signal_end='2026-09-30')
    for mode in ('equal', 'expanding'):
        target = pd.read_parquet(source / mode / 'targets.parquet').reindex_like(test_panel.opens)
        targets[mode] = target
        accounts[mode] = account_targets(test_panel, target, signal_start='2024-12-31', signal_end='2026-09-30')
        pd.testing.assert_frame_equal(accounts[mode]['scenarios']['all_costs']['ledger'],
                                      pd.read_parquet(source / mode / 'all_costs/ledger.parquet'), check_freq=False)
        weights = pd.read_parquet(source / mode / 'weights.parquet').reindex(
            index=panel.opens.index, columns=panel.names).ffill().fillna(1 / len(panel.names))
        composite = sum(panel.standardized[name].mul(weights[name], axis=0) for name in panel.names)
        score_matrices[mode] = composite.where(common_universe(panel))
    for mode, accounting in accounts.items():
        directory = out / mode
        directory.mkdir(exist_ok=True)
        targets[mode].to_parquet(directory / 'targets.parquet')
        score_matrices[mode].to_parquet(directory / 'scores.parquet')
        for scenario, account in accounting['scenarios'].items():
            if account['status'] != 'complete':
                raise ValueError(f'incomplete {mode}/{scenario}')
            scenario_dir = directory / scenario
            scenario_dir.mkdir(exist_ok=True)
            for table in TABLES:
                account[table].to_parquet(scenario_dir / f'{table}.parquet')
            write_json(scenario_dir / 'diagnostics.json', _json_safe(account['diagnostics']))
    metrics = summarize(accounts, score_matrices, panel, out, decisions)
    print(metrics.loc[metrics.period.eq('2026YTD') & metrics.scenario.eq('all_costs')].to_string(index=False), flush=True)

    # Freshly retrain real Q3 after physically cutting all future panel inputs.
    cutoff = pd.Timestamp('2026-07-15')
    fold = execution_fold(next(w for w in windows if w['effective_date'] == '2026-07-01'))
    replay = fit_pair(panel.slice('2024-01-01', cutoff), fold, config, prediction_end=cutoff)
    replay_checks = {}
    for selector, result in replay.items():
        frozen = fits[fold.quarter][selector]
        assert result['receipt'] == frozen['receipt']
        fields = ['candidate_id', 'params_json', 'rounds', 'status', 'mean_rank_ic', 'net_sharpe',
                  'net_return', 'max_drawdown', 'ic_dates', 'validation_ledger_end', 'selection_score']
        pd.testing.assert_frame_equal(result['candidates'][fields], frozen['candidates'][fields])
        full = frozen['predictions'].loc[frozen['predictions'].date.le(cutoff)].reset_index(drop=True)
        pd.testing.assert_frame_equal(full, result['predictions'])
        short_panel = panel.slice(fold.retrain_at, cutoff)
        short_score = result['predictions'].pivot(index='date', columns='instrument', values='factor')
        short_target, _, _ = score_targets(short_panel, short_score)
        replay_checks[selector] = compare_matrix(targets[f'ml_{selector}'].loc[fold.retrain_at:], short_target, cutoff)
    raw_cutoff = pd.Timestamp('2026-06-29')
    # Recompute ML feature preprocessing from a physically truncated frozen
    # panel. Raw factor recomputation is separate and cannot be asserted when
    # the original HDF5 has been removed. Retain the historical audit receipt.
    truncated = panel.slice('2024-01-01', raw_cutoff)
    feature_full, _ = feature_panel(panel)
    feature_cut, _ = feature_panel(truncated)
    pd.testing.assert_frame_equal(feature_full.loc[:raw_cutoff], feature_cut)
    findings = static_scan(source_files)
    factor_findings = scan_future_leaks([member.path for member in strategy.factors])
    for path, digest in experiment['source_hashes'].items():
        if file_hash(path) != digest:
            raise ValueError(f'source changed during experiment: {path}')
    for path, digest in input_hashes.items():
        if file_hash(path) != digest:
            raise ValueError(f'input changed during experiment: {path}')
    audit = {'status': 'passed', 'model_cutoff': str(cutoff.date()), 'fresh_candidate_replay': 6,
             'fresh_winner_replay': 2, 'predictions_max_abs_diff': 0., 'features_max_abs_diff': 0.,
             'target_prefix': replay_checks, 'feature_cutoff': str(raw_cutoff.date()),
             'raw_factor_recomputed_this_run': False,
             'raw_factor_evidence': 'prior frozen experiment audit.json; original HDF5 unavailable' if not raw_available
                                    else 'prior frozen experiment audit.json; reused unchanged factor cache',
             'ml_static_findings': findings,
             'factor_static_findings': factor_findings, 'baseline_ledger_exact': True}
    if findings['findings'] or factor_findings:
        raise ValueError(f'static findings: {findings} {factor_findings}')
    write_json(out / 'audit.json', _json_safe(audit))
    write_json(out / 'state.json', {'status': 'complete', 'quarters': len(windows), 'candidate_evaluations': len(windows)*6,
                                 'winner_refits': len(windows)*2, 'cost_accounts': 12, 'audit_status': 'passed'})
    print(f'COMPLETE {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.source, args.output)
    except Exception as exc:
        import traceback
        write_json(args.output / 'state.json', {'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
