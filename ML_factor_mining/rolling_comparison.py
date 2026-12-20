"""Registered 12-month rolling versus expanding quarterly Ridge comparison.

Every inner fit/refit and outer fit has its own chronological lookback. Feature
screening remains on the inherited one-day target, independent of the chosen
holding horizon. Labels never enter prediction-time portfolio construction.
"""
from __future__ import annotations

from html import escape
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from factor_common.backtest import run_target_backtest
from factor_common.metrics import summarize_returns
from portfolio.fixed_artifacts import TABLES
from portfolio.improvement import common_universe
from portfolio.main_improvement import price_attribution
from portfolio.main_walkforward import file_hash, read_panel
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from . import comparison as paired
from . import robust_comparison as robust
from . import target_execution_comparison as execution
from .artifacts import _json_safe, _package_versions, write_json
from .config import Config
from .dataset import FeatureMap
from .models import fit_model, load_model
from .training import save_quarter
from .validation import static_scan

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'reports/portfolio/ml_target_execution_20261004'
ROBUST_PARENT = ROOT / 'reports/portfolio/ml_robust_selection_20261003'
MODES = ('expanding', 'rolling')
LABELS = {'expanding_plain': 'ML Expanding / 原始交易', 'rolling_plain': 'ML Rolling12 / 原始交易',
          'expanding_gated': 'ML Expanding / 门控交易', 'rolling_gated': 'ML Rolling12 / 门控交易',
          'portfolio_expanding': '原7因子Expanding配权', 'equal': '原7因子等权'}
CONTROLS = {'expanding_plain': 'target', 'expanding_gated': 'combined',
            'portfolio_expanding': 'expanding', 'equal': 'equal'}
GLOBAL_START = pd.Timestamp('2024-01-01')
BANK = execution.candidate_bank('magnitude')
LIMITATION = ('DEVELOPMENT_DIAGNOSTIC：2025/2026均已反复研究；季度因果正确不能恢复未见资格。'
    '只比较12个月Rolling与Expanding，每季度训练；6个收益幅度Ridge候选、1/3/5日持有期、'
    '相同特征筛选和交易规则。主比较为rolling_gated对expanding_gated，plain为必要归因对照。'
    '手续费5bp/滑点10bp每边、实际资金费、次日开盘，2026-10-02开盘清仓。'
    '使用冻结日频输入及哈希匹配的历史factor_common隔离副本。'
    '实际敞口可随价格漂移；无盘口冲击、保证金和强平模拟。')


def history_start(boundary, mode):
    if mode not in MODES:
        raise ValueError('unknown training window')
    return GLOBAL_START if mode == 'expanding' else max(GLOBAL_START, pd.Timestamp(boundary) - pd.DateOffset(months=12))


def inner_masks(index, window, horizon, mode):
    masks = robust.temporal_masks(index, window, GLOBAL_START, horizon)
    dates = index.get_level_values('date')
    masks['fit'] &= dates >= history_start(window.stop_start, mode)
    masks['inner_refit'] &= dates >= history_start(window.score_start, mode)
    return masks


def supervised_rows(index, labels, masks):
    valid = labels.target.notna().to_numpy()
    return {key: index[mask & valid] for key, mask in masks.items()}


def screen(frame, one_day, rows, config):
    features, table = robust.screen_features(frame.loc[rows], one_day.loc[rows], config)
    return features, table


def fit_fold(panel, frame, fold, mode, directory=None, prediction_end=None):
    history = panel.slice(GLOBAL_START, fold.retrain_at - pd.Timedelta(days=1))
    common_frame, _ = paired.feature_panel(history)
    data = frame.reindex(common_frame.index)
    common = common_universe(history)
    configs = {h: Config(holding_days=h, target_type='raw_return') for h in execution.HORIZONS}
    label_sets = {h: paired.build_targets(history.opens, common, cfg).reindex(data.index)
                  for h, cfg in configs.items()}
    one_day = label_sets[1]
    windows, records, calibrations, screens = [], [], {}, []
    for number, window in enumerate(robust.validation_windows(fold, True)):
        screen_rows = supervised_rows(data.index, one_day, inner_masks(data.index, window, 1, mode))['fit']
        features, screening = screen(data, one_day, screen_rows, configs[1])
        screens.append(screening.assign(phase='inner_fit', window=number))
        if mode == 'expanding':
            old = json.loads((ROBUST_PARENT / 'combined_sharpe' / fold.quarter / 'audit.json').read_text())
            if features.factors != tuple(old['windows'][number]['selected_factors']):
                raise AssertionError('expanding inner feature screen differs from frozen control')
        X = robust.transform(features, data)
        for horizon, config in configs.items():
            labels = label_sets[horizon]
            rows = supervised_rows(data.index, labels, inner_masks(data.index, window, horizon, mode))
            for key, minimum in [('fit', 120), ('stop', 30), ('score', 45)]:
                if rows[key].get_level_values('date').nunique() < minimum:
                    raise ValueError(f'insufficient {mode}/{fold.quarter}/{horizon}/{key}')
            limits = {'fit': window.stop_start, 'stop': window.score_start,
                      'inner_refit': window.score_start, 'score': window.end_exclusive}
            if any(labels.loc[rows[key], 'exit_date'].max() >= limit for key, limit in limits.items()):
                raise AssertionError('supervised label crosses chronological boundary')
            fit_y, bounds = execution.clip_training_target(labels.loc[rows['fit'], 'target'], 'magnitude')
            refit_y, _ = execution.clip_training_target(labels.loc[rows['inner_refit'], 'target'], 'magnitude', bounds)
            windows.append(_json_safe({'window': number, 'horizon': horizon,
                'selected_factors': features.factors, 'screen_diagnostics': features.diagnostics,
                'fit_start': history_start(window.stop_start, mode),
                'refit_start': history_start(window.score_start, mode), 'bounds': bounds,
                'fit_sha256': robust.digest_frame(pd.concat([X.loc[rows['fit']], fit_y], axis=1)),
                'refit_sha256': robust.digest_frame(pd.concat([X.loc[rows['inner_refit']], refit_y], axis=1)),
                'rows': {key: len(value) for key, value in rows.items()},
                'dates': {key: value.get_level_values('date').nunique() for key, value in rows.items()},
                'max_label_exit': {key: labels.loc[value, 'exit_date'].max() for key, value in rows.items()}}))
            end = window.end_exclusive - pd.Timedelta(days=3)
            infer_end = window.end_exclusive - pd.Timedelta(days=horizon + 2)
            dates = data.index.get_level_values('date')
            infer = data.index[(dates >= window.score_start) & (dates <= infer_end)]
            eval_panel = panel.slice(window.score_start, window.end_exclusive - pd.Timedelta(days=1))
            for identifier, _, params in execution.candidate_bank('magnitude', horizon):
                tuned = fit_model('ridge', params, X.loc[rows['fit']], fit_y, config)
                calibration = execution.calibrate(pd.Series(tuned.predict(X.loc[rows['stop']]), index=rows['stop']),
                                                  labels.loc[rows['stop'], 'raw_return'])
                calibrations.setdefault(identifier, []).append(calibration)
                model = fit_model('ridge', params, X.loc[rows['inner_refit']], refit_y, config)
                score = pd.Series(model.predict(X.loc[infer]), index=infer).unstack('instrument').reindex_like(eval_panel.opens)
                target, _ = execution.execution_path(eval_panel, score, execution.return_units(score, calibration),
                    [{'start': window.score_start, 'end': infer_end, 'horizon': horizon, 'stable': True}])
                account = account_targets(eval_panel, target, signal_start=window.score_start,
                                          signal_end=end, net_only=True)['scenarios']['all_costs']
                if account['status'] != 'complete' or not account['diagnostics']['liquidation_reached']:
                    raise ValueError('incomplete candidate account')
                if account['ledger'].index[-1] >= window.end_exclusive:
                    raise AssertionError('candidate ledger crosses selection boundary')
                metrics = summarize_returns(account['ledger']['return'], periods_per_year=365)
                pred = pd.Series(model.predict(X.loc[rows['score']]), index=rows['score'])
                ic = robust.feature_ic(pred.to_frame('prediction'), labels.loc[rows['score'], 'raw_return'])
                if not np.isfinite([metrics['sharpe'], ic.prediction.mean()]).all():
                    raise ValueError('nonfinite candidate evidence')
                records.append(_json_safe({'candidate_id': identifier, 'family': 'magnitude', 'horizon': horizon,
                    'window': number, 'net_sharpe': metrics['sharpe'], 'net_return': metrics['total_return'],
                    'max_drawdown': metrics['max_drawdown'], 'mean_rank_ic': float(ic.prediction.mean()),
                    'calibration': calibration, 'score_start': window.score_start,
                    'score_end_exclusive': window.end_exclusive, 'ledger_end': account['ledger'].index[-1]}))
        print(f'FIT {mode}/{fold.quarter}/inner{number}: {len(features.factors)} features', flush=True)
    dates = data.index.get_level_values('date')
    start = history_start(fold.retrain_at, mode)
    screen_rows = data.index[(dates >= start) & one_day.target.notna().to_numpy() & one_day.exit_date.lt(fold.retrain_at).to_numpy()]
    features, screening = screen(data, one_day, screen_rows, configs[1])
    screens.append(screening.assign(phase='outer', window=-1))
    if mode == 'expanding':
        old = json.loads((ROBUST_PARENT / 'combined_sharpe' / fold.quarter / 'audit.json').read_text())
        if features.factors != tuple(old['selected_factors']):
            raise AssertionError('expanding outer feature screen differs from frozen control')
    stop = min(fold.prediction_end, pd.Timestamp(prediction_end)) if prediction_end is not None else fold.prediction_end
    predict_X = robust.transform(features, frame.loc[fold.retrain_at:stop])
    final = {}
    for horizon, config in configs.items():
        labels = label_sets[horizon]
        mature = data.index[(dates >= start) & labels.target.notna().to_numpy() & labels.exit_date.lt(fold.retrain_at).to_numpy()]
        X = robust.transform(features, data.loc[mature])
        y, bounds = execution.clip_training_target(labels.loc[mature, 'target'], 'magnitude')
        digest = robust.digest_frame(pd.concat([X, y], axis=1))
        for identifier, _, params in execution.candidate_bank('magnitude', horizon):
            calibration = {key: float(np.median([item[key] for item in calibrations[identifier]])) for key in ('slope', 'cap')}
            model = fit_model('ridge', params, X, y, config)
            predictions = pd.Series(model.predict(predict_X), index=predict_X.index, name='factor').reset_index()
            score = predictions.pivot(index='date', columns='instrument', values='factor')
            receipt = _json_safe({'quarter': fold.quarter, 'mode': mode, 'candidate_id': identifier,
                'horizon': horizon, 'params': params, 'calibration': calibration, 'bounds': bounds,
                'selected_factors': features.factors, 'feature_screen': features.diagnostics,
                'training_sha256': digest, 'outer_rows': len(mature),
                'outer_dates': mature.get_level_values('date').nunique(), 'history_start': start,
                'max_label_exit': labels.loc[mature, 'exit_date'].max(),
                'knowledge_end': fold.retrain_at - pd.Timedelta(days=1),
                'effective_date': fold.retrain_at + pd.Timedelta(days=1)})
            if directory is not None:
                dest = Path(directory) / 'models' / mode / fold.quarter / identifier
                save_quarter(dest, model, pd.DataFrame([r for r in records if r['candidate_id'] == identifier]),
                             receipt, predictions, predictions.groupby('date').size().rename('predicted').reset_index())
                np.testing.assert_allclose(model.predict(predict_X), load_model(dest).predict(predict_X), rtol=0, atol=1e-12)
            final[identifier] = {'receipt': receipt, 'score': score, 'forecast': execution.return_units(score, calibration)}
    winner, candidates, stable = execution.choose(records, 'magnitude')
    if directory is not None:
        dest = Path(directory) / 'models' / mode / fold.quarter
        write_json(dest / 'windows.json', windows)
        pd.concat(screens, ignore_index=True).to_parquet(dest / 'feature_screen.parquet')
        pd.DataFrame(records).to_parquet(dest / 'window_candidates.parquet')
    print(f'SELECT {mode}/{fold.quarter}: {winner}, stable={stable}', flush=True)
    return {'windows': windows, 'records': pd.DataFrame(records), 'final': final,
            'winner': winner, 'candidates': candidates, 'stable': stable}


def build_paths(panel, fits):
    scores, targets, policies = {}, {}, []
    for mode in MODES:
        score = pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
        forecast = score.copy()
        specs = []
        for quarter, pair in fits.items():
            result = pair[mode]
            chosen = result['final'][result['winner']]
            part = chosen['score']
            score.loc[part.index, part.columns] = part
            forecast.loc[part.index, part.columns] = chosen['forecast']
            specs.append({'quarter': quarter, 'start': part.index.min(), 'end': part.index.max(),
                          'horizon': chosen['receipt']['horizon'], 'stable': result['stable']})
        for layer in ('plain', 'gated'):
            name = f'{mode}_{layer}'
            scores[name] = score.copy()
            targets[name], policy = execution.execution_path(panel, score, forecast, specs, gated=layer == 'gated')
            policies.append(policy.assign(mode=name))
    return scores, targets, pd.concat(policies, ignore_index=True)


def load_inputs(out):
    parent = json.loads((PARENT / 'experiment.json').read_text())
    source = Path(parent['source_run'])
    original = json.loads((source / 'experiment.json').read_text())
    runtime = json.loads((out / 'runtime.json').read_text())
    critical, mapping = {}, []
    for path, expected in original['code_hashes'].items():
        if not (any(t in path for t in ('/factor_common/', '/portfolio/', '/daily_pipeline/config.py'))):
            continue
        actual = Path(path)
        if actual.is_relative_to(ROOT / 'factor_common'):
            actual = out / 'runtime' / actual.relative_to(ROOT)
            module_name = '.'.join(Path(path).relative_to(ROOT).with_suffix('').parts)
            if module_name.endswith('.__init__'):
                module_name = module_name[:-9]
            active = Path(importlib.import_module(module_name).__file__).resolve()
            if active != actual.resolve():
                raise ValueError(f'use isolated launcher; unexpected active module {active}')
        if file_hash(actual) != expected:
            raise ValueError(f'critical source changed: {actual}')
        critical[str(actual)] = expected
        mapping.append({'original': path, 'active': str(actual), 'sha256': expected})
    if file_hash(original['strategy_config']) != original['strategy_config_sha256']:
        raise ValueError('strategy configuration changed')
    needed = [out / 'PLAN.md', out / 'runtime.json', PARENT / 'experiment.json', PARENT / 'audit.json',
              source / 'experiment.json', ROOT / 'reports/portfolio/ml_feature_breadth_20261003/inputs/features.parquet']
    needed += list((source / 'inputs/panel').glob('*'))
    needed += list((ROBUST_PARENT / 'combined_sharpe').glob('202*Q*/audit.json'))
    for name in CONTROLS.values():
        needed += [PARENT / name / 'scores.parquet', PARENT / name / 'targets.parquet']
        needed += [PARENT / name / cost / 'ledger.parquet' for cost in ('gross', 'trading_net', 'all_costs')]
    for directory in (PARENT, ROBUST_PARENT):
        manifest = json.loads((directory / 'manifest.json').read_text())['artifact_hashes']
        for path in needed:
            if path.is_relative_to(directory):
                key = str(path.relative_to(directory))
                if key not in manifest or file_hash(path) != manifest[key]:
                    raise ValueError(f'unverified inherited artifact: {path}')
        if json.loads((directory / 'audit.json').read_text())['status'] != 'passed':
            raise ValueError('parent audit did not pass')
    breadth = Path(needed[5]).parent.parent
    breadth_manifest = json.loads((breadth / 'manifest.json').read_text())['artifact_hashes']
    if file_hash(needed[5]) != breadth_manifest['inputs/features.parquet']:
        raise ValueError('feature snapshot changed')
    hashes = {str(path): file_hash(path) for path in needed if path.is_file()}
    code = {**critical, **runtime['files'], str(Path(__file__)): file_hash(__file__),
            str(ROOT / 'scripts/run_ml_rolling_comparison.py'): file_hash(ROOT / 'scripts/run_ml_rolling_comparison.py'),
            **{str(path): file_hash(path) for path in (ROOT / 'ML_factor_mining').glob('*.py')}}
    panel = read_panel(load_strategy_config(original['strategy_config']), source / 'inputs/panel')
    return panel, pd.read_parquet(needed[5]), original, hashes, code, mapping


def verify_sources(experiment):
    for path, digest in {**experiment['input_hashes'], **experiment['source_hashes']}.items():
        if file_hash(path) != digest:
            raise ValueError(f'input/source changed during run: {path}')


def audit(panel, frame, original, fits, targets, accounts):
    checks, ledgers = [], []
    windows = quarterly_windows(SearchConfig(**original['search']), 'expanding')
    for quarter, cutoff in [('2025Q2', '2025-04-15'), ('2026Q3', '2026-07-15')]:
        cut = pd.Timestamp(cutoff)
        short = panel.slice(GLOBAL_START, cut)
        fold = paired.execution_fold(next(w for w in windows if str(pd.Timestamp(w['effective_date']).to_period('Q')) == quarter))
        replay = {mode: fit_fold(short, frame.loc[:cut], fold, mode, prediction_end=cut) for mode in MODES}
        for mode in MODES:
            full, fresh = fits[quarter][mode], replay[mode]
            if fresh['windows'] != full['windows'] or fresh['winner'] != full['winner'] or fresh['stable'] != full['stable']:
                raise AssertionError('cutoff screening/selection differs')
            pd.testing.assert_frame_equal(fresh['records'], full['records'], atol=1e-12, rtol=0)
            for identifier, result in fresh['final'].items():
                if result['receipt'] != full['final'][identifier]['receipt']:
                    raise AssertionError('cutoff training receipt differs')
                old = full['final'][identifier]['score'].loc[:cut].reindex(columns=panel.opens.columns)
                new = result['score'].reindex(columns=panel.opens.columns)
                pd.testing.assert_frame_equal(old, new, atol=1e-12, rtol=0, check_freq=False)
                pd.testing.assert_frame_equal(old.rank(axis=1), new.rank(axis=1), check_exact=True, check_freq=False)
                checks.append({'quarter': quarter, 'mode': mode, 'candidate': identifier,
                               'max_abs_diff': float(np.nanmax(np.abs(old.to_numpy() - new.to_numpy())))})
        _, replay_targets, _ = build_paths(short, {quarter: replay})
        short_test = panel.slice('2024-12-31', cut)
        for mode, target in replay_targets.items():
            pd.testing.assert_frame_equal(targets[mode].loc[fold.retrain_at:cut], target.loc[fold.retrain_at:cut],
                                          check_exact=True, check_freq=False)
            prefix = targets[mode].reindex_like(short_test.opens).copy()
            prefix.loc[fold.retrain_at:cut] = target.loc[fold.retrain_at:cut]
            partial = run_target_backtest(prefix, short_test.opens, short_test.events, short_test.quality,
                short_test.profile, signal_start='2024-12-31', signal_end='2026-09-30',
                settlement_prices=short_test.settlements, scenario_names=('all_costs',))
            ledger = partial['scenarios']['all_costs']['ledger'].loc[:cut - pd.Timedelta(days=1)]
            pd.testing.assert_frame_equal(accounts[mode]['scenarios']['all_costs']['ledger'].loc[ledger.index],
                                          ledger, check_exact=True, check_freq=False)
            ledgers.append({'quarter': quarter, 'mode': mode, 'max_abs_diff': 0.})
    scan = static_scan([Path(__file__), ROOT / 'scripts/run_ml_rolling_comparison.py'])
    if scan['findings']:
        raise ValueError('static future-leak scan failed')
    return {'status': 'passed', 'cutoff_predictions': checks, 'cutoff_ledger_prefixes': ledgers,
            'cutoff_targets_max_abs_diff': 0., 'static': scan,
            'fresh_audit_candidate_evaluations': 72, 'fresh_audit_inner_refits': 72,
            'fresh_audit_outer_refits': 24, 'fresh_audit_feature_screens': 16,
            'raw_factor_audit_reused': str(ROBUST_PARENT / 'audit.json'), 'raw_factors_recomputed': False}


def audit_saved(out):
    experiment = json.loads((out / 'experiment.json').read_text())
    verify_sources(experiment)
    panel, frame, original, _, _, _ = load_inputs(out)
    fits, accounts = {}, {}
    native = []
    for quarter_dir in sorted((out / 'models/expanding').glob('202*Q*')):
        quarter = quarter_dir.name
        fits[quarter] = {}
        for mode in MODES:
            dest = out / 'models' / mode / quarter
            records = pd.read_parquet(dest / 'window_candidates.parquet')
            final = {}
            for model_dir in sorted(dest.glob('magnitude_*')):
                receipt = json.loads((model_dir / 'audit.json').read_text())
                predictions = pd.read_parquet(model_dir / 'predictions.parquet')
                index = predictions.set_index(['date', 'instrument']).index
                X = robust.transform(FeatureMap(tuple(receipt['selected_factors'])), frame.reindex(index))
                predicted = load_model(model_dir).predict(X)
                np.testing.assert_allclose(predicted, predictions.factor, atol=1e-12, rtol=0)
                native.append({'mode': mode, 'quarter': quarter, 'candidate': receipt['candidate_id'],
                               'max_abs_diff': float(np.max(np.abs(predicted - predictions.factor)))})
                score = predictions.pivot(index='date', columns='instrument', values='factor')
                final[receipt['candidate_id']] = {'receipt': receipt, 'score': score,
                                                'forecast': execution.return_units(score, receipt['calibration'])}
            winner, candidates, stable = execution.choose(records.to_dict('records'), 'magnitude')
            fits[quarter][mode] = {'records': records, 'windows': json.loads((dest / 'windows.json').read_text()),
                'winner': winner, 'candidates': candidates, 'stable': stable, 'final': final}
    _, targets, _ = build_paths(panel, fits)
    for mode in LABELS:
        accounts[mode] = {'scenarios': {'all_costs': {'ledger': pd.read_parquet(out / mode / 'all_costs/ledger.parquet')}}}
        if mode in targets:
            saved = pd.read_parquet(out / mode / 'targets.parquet')
            pd.testing.assert_frame_equal(targets[mode].reindex_like(saved), saved, check_exact=True, check_freq=False)
    checked = audit(panel, frame, original, fits, targets, accounts)
    checked['native_models'] = native
    checked['controls_exact'] = {}
    test = panel.slice('2024-12-31', '2026-10-02')
    for mode, old in CONTROLS.items():
        saved = pd.read_parquet(out / mode / 'targets.parquet')
        accounting = account_targets(test, saved, signal_start='2024-12-31', signal_end='2026-09-30')
        for cost, account in accounting['scenarios'].items():
            pd.testing.assert_frame_equal(account['ledger'], pd.read_parquet(PARENT / old / cost / 'ledger.parquet'),
                                          check_exact=True, check_freq=False)
            pd.testing.assert_frame_equal(account['ledger'], pd.read_parquet(out / mode / cost / 'ledger.parquet'),
                                          check_exact=True, check_freq=False)
        checked['controls_exact'][mode] = 0.
    verify_sources(experiment)
    write_json(out / 'audit.json', _json_safe(checked))
    write_json(out / 'state.json', {'status': 'complete', 'quarters': 8, 'candidate_evaluations': 288,
        'inner_refits': 288, 'outer_refits': 96, 'feature_screens': 64, 'cost_accounts': 18, 'audit_status': 'passed'})
    analyze(out, panel, accounts)
    print('AUDIT COMPLETE', out, flush=True)


def analyze(out, panel, accounts):
    # Supplement metrics with actual exposure and reconciled cash attribution.
    exposures, rows, coin_rows, returns = [], [], [], {}
    for mode in LABELS:
        account = {key: pd.read_parquet(out / mode / 'all_costs' / f'{key}.parquet') for key in TABLES}
        ledger = account['ledger']
        returns[mode] = ledger['return']
        longs, shorts, coins = price_attribution(panel, account)
        dollars = account['positions'] * account['valuation_prices']
        gross = dollars.abs().sum(axis=1) / (ledger.equity + ledger.fee + ledger.slippage)
        for period, (start, end) in paired.PERIODS.items():
            part = ledger.loc[start:end]
            before = part.equity.iloc[0] / (1 + part['return'].iloc[0])
            row = {'mode': mode, 'period': period,
                'long_pp': float(longs.loc[start:end].sum().sum() / before * 100),
                'short_pp': float(shorts.loc[start:end].sum().sum() / before * 100),
                'funding_pp': float(part.funding_cashflow.sum() / before * 100),
                'fee_pp': float(-part.fee.sum() / before * 100),
                'slippage_pp': float(-part.slippage.sum() / before * 100),
                'net_pp': float((part.equity.iloc[-1] / before - 1) * 100)}
            np.testing.assert_allclose(sum(row[k] for k in ('long_pp', 'short_pp', 'funding_pp', 'fee_pp', 'slippage_pp')),
                                       row['net_pp'], atol=1e-8, rtol=0)
            per_coin = coins.loc[start:end].sum() / before * 100
            np.testing.assert_allclose(per_coin.sum(), row['net_pp'], atol=1e-8, rtol=0)
            rows.append(row)
            coin_rows.extend({'mode': mode, 'period': period, 'instrument': coin, 'net_pp': float(value)}
                             for coin, value in per_coin.items())
            exposures.append({'mode': mode, 'period': period, 'mean_actual_gross': float(gross.loc[start:end].mean()),
                'max_actual_gross': float(gross.loc[start:end].max()), 'cash_fraction': float(gross.loc[start:end].lt(1e-12).mean()),
                'held_days': int(gross.loc[start:end].ge(1e-12).sum()), 'best_coin': per_coin.idxmax(),
                'best_coin_pp': float(per_coin.max()), 'other_coins_pp': float(per_coin.sum() - per_coin.max())})
    exposure = pd.DataFrame(exposures)
    exposure.to_csv(out / 'exposure.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'attribution.csv', index=False)
    pd.DataFrame(coin_rows).to_csv(out / 'coin_attribution.csv', index=False)
    original = json.loads((out / 'experiment.json').read_text())
    helper = Path(original['source_run']) / 'diagnosis_20261003/analyze.py'
    spec = importlib.util.spec_from_file_location('rolling_statistics', helper)
    stats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stats)
    inference = {}
    for period in ('2025', '2026YTD', 'recent94'):
        start, end = paired.PERIODS[period]
        for layer in ('plain', 'gated'):
            difference = (returns[f'rolling_{layer}'] - returns[f'expanding_{layer}']).loc[start:end]
            inference[f'{period}:{layer}'] = stats.mean_inference(difference, lag=7)
    write_json(out / 'inference.json', _json_safe({'classification': 'DIAGNOSTIC_ONLY', 'hac_lag': 7,
        'multiplicity_adjusted': False, 'search_adjusted': False, 'statistics': inference}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for period, ax in zip(('2025', '2026YTD'), axes[0]):
        start, end = paired.PERIODS[period]
        for mode in LABELS:
            curve = (1 + returns[mode].loc[start:end]).cumprod()
            ax.plot(curve.index, curve.values, label=mode, linewidth=1.3)
        ax.set_title(f'{period}: all-cost NAV')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    metrics = pd.read_csv(out / 'metrics.csv')
    table = metrics.loc[metrics.period.eq('2026YTD')].pivot(index='mode', columns='scenario', values='total_return')
    (table.reindex(LABELS) * 100).plot.bar(ax=axes[1, 0], rot=25)
    axes[1, 0].set_title('2026YTD: return by cost scenario (%)')
    e = exposure.loc[exposure.period.eq('2026YTD')].set_index('mode').reindex(LABELS)
    axes[1, 1].bar(list(LABELS), e.mean_actual_gross * 100, label='mean gross (%)')
    axes[1, 1].bar(list(LABELS), e.cash_fraction * 100, alpha=.5, label='cash days (%)')
    axes[1, 1].tick_params(axis='x', rotation=25)
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title('Actual exposure and abstention')
    fig.savefig(out / 'rolling_comparison.png', dpi=140)
    plt.close(fig)
    decisions = pd.read_csv(out / 'quarter_decisions.csv')
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>Rolling / Expanding ML 对照</title>',
        '<style>body{font:15px system-ui;margin:28px;color:#182838}p{max-width:1250px;line-height:1.7}'
        'table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #ddd;padding:7px}.scroll{overflow:auto}</style>',
        '<h1>季度 ML：12个月 Rolling 与 Expanding</h1>', f'<p>{escape(LIMITATION)}</p>',
        '<p>内层fit、内层refit、外层fit分别以自身截止时点向前取12个月；最早仅使用2024年以来可得数据。'
        '筛选仍基于成熟1日收益，最多16特征，覆盖/相关/增量规则不变；不按新期限重筛。'
        '每次独立重算，Expanding特征名单须复现父实验。超参数和期限只由历史三个2月窗口选择。'
        'plain保留原始交易，gated保留历史稳定性门控与成本缓冲。下一季度才使用新模型。</p>'
        '<img src="rolling_comparison.png" style="width:100%;max-width:1450px">']
    markdown = ['# 季度ML：Rolling与Expanding', '', LIMITATION, '']
    for period in ('2025', '2026H1', '2026Q3', '2026YTD', 'recent94', 'full'):
        part = metrics.loc[metrics.period.eq(period) & metrics.scenario.eq('all_costs'),
                           ['mode', 'total_return', 'sharpe', 'max_drawdown', 'turnover', 'mean_rank_ic']]
        part = part.merge(exposure.loc[exposure.period.eq(period), ['mode', 'mean_actual_gross', 'cash_fraction', 'held_days']])
        part[['total_return', 'max_drawdown', 'turnover', 'mean_actual_gross', 'cash_fraction']] *= 100
        html += [f'<h2>{period}</h2><div class="scroll">', part.to_html(index=False, float_format=lambda v: f'{v:.4f}'), '</div>']
        markdown += [period, '', paired.markdown_table(part), '']
    html += ['<h2>季度选择</h2>', decisions.to_html(index=False),
        '<h2>2026YTD 多空与成本现金贡献（百分点）</h2>', pd.DataFrame(rows).query('period == "2026YTD"').to_html(index=False),
        '<p>RankIC采用所有方案共同的1日评估口径，非各自持有期IC。统计区间为HAC7诊断，'
        '未校正此前研究或模型选择；短期空仓/个别持有日的夏普不能证明持续盈利。</p></html>']
    (out / 'report.html').write_text(''.join(html), encoding='utf8')
    (out / 'assessment.md').write_text('\n'.join(markdown), encoding='utf8')
    write_json(out / 'manifest.json', {'status': 'complete', 'artifact_hashes': {
        str(path.relative_to(out)): file_hash(path) for path in sorted(out.rglob('*'))
        if path.is_file() and path.name != 'manifest.json' and path.suffix != '.log' and '__pycache__' not in path.parts}})


def run(out):
    if (out / 'state.json').exists():
        raise ValueError('use a fresh registered directory; saved audit has its own entry point')
    panel, frame, original, hashes, code, mapping = load_inputs(out)
    experiment = _json_safe({'classification': 'DEVELOPMENT_DIAGNOSTIC', 'strict_strategy_oos': False,
        'primary': 'rolling_gated_minus_expanding_gated', 'parent': str(PARENT),
        'source_run': json.loads((PARENT / 'experiment.json').read_text())['source_run'],
        'bank': BANK, 'rolling_months': 12, 'retrain_months': 3, 'input_hashes': hashes,
        'source_hashes': code, 'runtime_mapping': mapping, 'versions': _package_versions(), 'limitation': LIMITATION})
    write_json(out / 'experiment.json', experiment)
    (out / 'runner_source.py').write_text(Path(__file__).read_text())
    windows = quarterly_windows(SearchConfig(**original['search']), 'expanding')
    fits, decisions, candidates = {}, [], []
    for window in windows:
        fold = paired.execution_fold(window)
        fits[fold.quarter] = {}
        for mode in MODES:
            write_json(out / 'state.json', {'status': 'training', 'quarter': fold.quarter, 'mode': mode})
            result = fits[fold.quarter][mode] = fit_fold(panel, frame, fold, mode, out)
            chosen = result['final'][result['winner']]['receipt']
            decisions.append({'quarter': fold.quarter, 'mode': mode, 'winner': result['winner'], 'stable': result['stable'],
                'horizon': chosen['horizon'], 'history_start': chosen['history_start'],
                'knowledge_end': chosen['knowledge_end'], 'features': len(chosen['selected_factors']),
                'outer_dates': chosen['outer_dates'], 'outer_rows': chosen['outer_rows'],
                'calibration_slope': chosen['calibration']['slope']})
            candidates.append(result['records'].assign(mode=mode, quarter=fold.quarter))
            pd.concat(candidates, ignore_index=True).to_parquet(out / 'candidate_diagnostics.parquet')
            pd.DataFrame(decisions).to_csv(out / 'quarter_decisions.csv', index=False)
    scores, targets, policies = build_paths(panel, fits)
    policies.to_csv(out / 'policy_decisions.csv', index=False)
    accounts = {}
    test = panel.slice('2024-12-31', '2026-10-02')
    for mode in LABELS:
        if mode not in targets:
            old = CONTROLS[mode]
            scores[mode] = pd.read_parquet(PARENT / old / 'scores.parquet')
            targets[mode] = pd.read_parquet(PARENT / old / 'targets.parquet')
        target = targets[mode].reindex_like(test.opens)
        accounts[mode] = account_targets(test, target, signal_start='2024-12-31', signal_end='2026-09-30')
        if mode in CONTROLS:
            old = CONTROLS[mode]
            saved_score = pd.read_parquet(PARENT / old / 'scores.parquet')
            pd.testing.assert_frame_equal(scores[mode].reindex_like(saved_score), saved_score,
                                          atol=1e-12, rtol=0, check_freq=False)
            pd.testing.assert_frame_equal(target, pd.read_parquet(PARENT / old / 'targets.parquet'), check_exact=True, check_freq=False)
            for cost, account in accounts[mode]['scenarios'].items():
                pd.testing.assert_frame_equal(account['ledger'], pd.read_parquet(PARENT / old / cost / 'ledger.parquet'),
                                              check_exact=True, check_freq=False)
        dest = out / mode
        dest.mkdir()
        scores[mode].to_parquet(dest / 'scores.parquet')
        target.to_parquet(dest / 'targets.parquet')
        for cost, account in accounts[mode]['scenarios'].items():
            if account['status'] != 'complete' or not account['diagnostics']['liquidation_reached']:
                raise ValueError(f'incomplete final accounting {mode}/{cost}')
            sub = dest / cost
            sub.mkdir()
            for table in TABLES:
                account[table].to_parquet(sub / f'{table}.parquet')
            write_json(sub / 'diagnostics.json', _json_safe(account['diagnostics']))
    paired.LABELS.update(LABELS)
    paired.LIMITATION = LIMITATION
    paired.summarize(accounts, scores, panel, out, decisions)
    verify_sources(experiment)
    write_json(out / 'state.json', {'status': 'auditing'})
    audit_saved(out)
    print('COMPLETE', out, flush=True)
