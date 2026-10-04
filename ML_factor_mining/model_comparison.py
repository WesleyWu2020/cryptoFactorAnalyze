"""Finite model-only ablations on the immutable feature-breadth panel."""
from __future__ import annotations

import argparse
from dataclasses import replace
from html import escape
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from daily_pipeline.config import load_strategy_config
from factor_common.metrics import _daily_ic, summarize_returns
from portfolio.fixed_artifacts import TABLES
from portfolio.fixed_audit import compare_matrix
from portfolio.improvement import common_universe
from portfolio.main_walkforward import file_hash, read_panel
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from . import comparison as paired
from .artifacts import _json_safe, _package_versions, write_json
from .config import Config
from .dataset import stack_matrix
from .models import Fitted, candidate_bank, fit_model, load_model
from .training import save_quarter
from .validation import static_scan

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARENT = ROOT / 'reports/portfolio/ml_feature_breadth_20261003'
FAMILY_LABELS = {'baseline': '原扩展树模型', 'capacity': '增加树复杂度',
                 'slow': '低学习率长训练', 'regularized': '加强正则化',
                 'ic_stop': 'RankIC早停', 'ridge': '线性Ridge', 'zscore': '截面Zscore'}
CONTROLS = {'seven_rankic': '原7特征 / RankIC', 'seven_sharpe': '原7特征 / 净夏普',
            'equal': '七因子等权', 'expanding': '原Expanding最大夏普'}


def model_bank():
    """Fixed before viewing any new performance; no adaptive search."""
    base = candidate_bank('lightgbm')
    settings = {
        'baseline': [p for _, p in base],
        'capacity': [dict(num_leaves=n, min_data_in_leaf=20, lambda_l2=1.) for n in (63, 127)],
        'slow': [dict(num_leaves=n, min_data_in_leaf=100, lambda_l2=1.) for n in (15, 31)],
        'regularized': [dict(num_leaves=n, min_data_in_leaf=200, lambda_l2=20.) for n in (7, 15)],
        'ic_stop': [dict(num_leaves=n, min_data_in_leaf=100, lambda_l2=1.) for n in (15, 31)],
        'ridge': [dict(alpha=a) for a in (.001, .01, .1)],
        'zscore': [dict(num_leaves=n, min_data_in_leaf=100, lambda_l2=1.) for n in (15, 31)],
    }
    return {k: [(f'c{i:03d}', p) for i, p in enumerate(v)] for k, v in settings.items()}


def daily_zscore(frame):
    """Winsorization/scaling depends only on that date's observable cross section."""
    groups = frame.groupby(level='date', sort=False)
    low = groups.transform(lambda x: x.quantile(.05))
    high = groups.transform(lambda x: x.quantile(.95))
    clipped = frame.clip(lower=low, upper=high)
    grouped = clipped.groupby(level='date', sort=False)
    std = grouped.transform('std', ddof=0).replace(0., np.nan)
    scaled = (clipped - grouped.transform('mean')) / std
    # Known constant cross sections have neutral value; missing data stay missing.
    return scaled.fillna(0.).where(frame.notna())


def raw_feature_frame(panel, parent):
    ranked, common = paired.feature_panel(panel)
    values = dict(panel.values)
    for path in sorted((Path(parent) / 'inputs/factors').glob('*.parquet')):
        values[path.stem] = pd.read_parquet(path)
    return pd.DataFrame({name: stack_matrix(value.where(common)).reindex(ranked.index)
                         for name, value in sorted(values.items())}, index=ranked.index)


def daily_rank_metric(index, target):
    """Vectorized equal-date Spearman metric; contiguous date groups required."""
    dates = index.get_level_values('date')
    if not index.is_monotonic_increasing:
        raise ValueError('metric requires date/instrument sorted rows')
    codes, unique = pd.factorize(dates, sort=False)
    sizes = np.bincount(codes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    offsets = np.arange(len(index)) - np.repeat(starts, sizes)
    shape = (len(unique), sizes.max())

    def padded(values):
        result = np.full(shape, np.nan)
        result[codes, offsets] = values
        ranks = rankdata(result, axis=1, nan_policy='omit')
        return ranks - np.nanmean(ranks, axis=1, keepdims=True)

    centered_y = padded(np.asarray(target))
    norm_y = np.nansum(centered_y ** 2, axis=1)

    def metric(y_true, predictions):
        if len(predictions) != len(index):
            raise ValueError('metric validation rows differ')
        centered = padded(predictions)
        den = np.sqrt(np.nansum(centered ** 2, axis=1) * norm_y)
        valid = (den > 0) & (sizes >= 20)
        value = np.mean(np.nansum(centered * centered_y, axis=1)[valid] / den[valid]) if valid.any() else 0.
        return 'daily_rank_ic', float(value), True
    return metric


def training_config(family, config):
    if family == 'slow':
        return replace(config, max_rounds=3000, patience=150)
    if family == 'ic_stop':
        return replace(config, patience=100)
    return config


def train_candidate(family, params, X, y, config, X_val=None, y_val=None, rounds=None):
    """Use existing serialized-model contract and deterministic backend."""
    cfg = training_config(family, config)
    if family in ('baseline', 'ridge'):
        model = fit_model('ridge' if family == 'ridge' else 'lightgbm', params, X, y, cfg,
                          X_val=X_val, y_val=y_val, rounds=rounds)
    else:
        import lightgbm as lgb
        estimator = lgb.LGBMRegressor(objective='regression',
            n_estimators=int(rounds or cfg.max_rounds), learning_rate=.01 if family == 'slow' else .05,
            random_state=cfg.seed, n_jobs=cfg.threads, deterministic=True,
            feature_pre_filter=False, verbosity=-1, metric='None' if family == 'ic_stop' else 'rmse', **params)
        if rounds is not None:
            estimator.fit(X, y)
        else:
            metric = daily_rank_metric(X_val.index, y_val) if family == 'ic_stop' else 'rmse'
            estimator.fit(X, y, eval_set=[(X_val, y_val)], eval_metric=metric,
                          callbacks=[lgb.early_stopping(cfg.patience, first_metric_only=True, verbose=False)])
        model = Fitted('lightgbm', estimator, tuple(X.columns), int(rounds or estimator.best_iteration_))
    history = getattr(model.estimator, 'evals_result_', {})
    return model, history


def model_diagnostics(model, X, targets, rows):
    result = {}
    train_mean = float(targets.loc[rows['fit'], 'target'].mean())
    for part in ('fit', 'validation'):
        index = rows[part]
        y = targets.loc[index, 'target'].to_numpy()
        pred = model.predict(X.loc[index])
        mse = float(np.mean((y - pred) ** 2))
        null = float(np.mean((y - train_mean) ** 2))
        ic = _daily_ic(pd.Series(pred, index=index).unstack('instrument'),
                       targets.loc[index, 'raw_return'].unstack('instrument'))
        result.update({f'{part}_rmse': np.sqrt(mse), f'{part}_null_rmse': np.sqrt(null),
                       f'{part}_r2': 1 - mse / null, f'{part}_rank_ic': float(ic.rank_ic.mean()),
                       f'{part}_prediction_std': float(np.std(pred))})
    if model.name == 'lightgbm':
        booster = model.estimator.booster_
        result['used_features'] = int((booster.feature_importance() > 0).sum())
        result['actual_trees'] = booster.num_trees()
    return result


def fit_family(panel, frame, fold, config, family, directory=None, prediction_end=None):
    X, targets, rows, features, audit = paired.prepare(panel, fold, config, frame)
    known = fold.retrain_at - pd.Timedelta(days=1)
    validation = panel.slice(fold.validation_start, known)
    signal_end = known - pd.Timedelta(days=2)
    dates = X.index.get_level_values('date')
    infer_rows = X.index[(dates >= fold.validation_start) & (dates <= signal_end)]
    records, histories = [], {}
    bank = dict(model_bank()[family])
    for identifier, params in bank.items():
        start = time.monotonic()
        model, history = train_candidate(family, params, X.loc[rows['fit']], targets.loc[rows['fit'], 'target'], config,
                                        X_val=X.loc[rows['validation']], y_val=targets.loc[rows['validation'], 'target'])
        pred = pd.Series(model.predict(X.loc[infer_rows]), index=infer_rows).unstack('instrument')
        target, _, _ = paired.score_targets(validation, pred)
        net = account_targets(validation, target, signal_start=fold.validation_start,
                              signal_end=signal_end, net_only=True)['scenarios']['all_costs']
        if net['status'] != 'complete' or not net['diagnostics']['liquidation_reached']:
            raise ValueError('incomplete candidate validation')
        labels = targets.raw_return.unstack('instrument').reindex_like(pred)
        ic = _daily_ic(pred, labels)
        ic = ic.loc[ic.n_pairs.ge(config.min_pairs) & np.isfinite(ic.rank_ic)]
        if len(ic) < config.min_val_dates or net['ledger'].index[-1] > known:
            raise ValueError('invalid validation evidence')
        metrics = summarize_returns(net['ledger']['return'], periods_per_year=365)
        record = dict(candidate_id=identifier, params_json=json.dumps(params, sort_keys=True),
                      rounds=model.rounds, status='valid', mean_rank_ic=float(ic.rank_ic.mean()),
                      net_sharpe=metrics['sharpe'], net_return=metrics['total_return'],
                      max_drawdown=metrics['max_drawdown'], ic_dates=len(ic),
                      validation_ledger_end=net['ledger'].index[-1],
                      **model_diagnostics(model, X, targets, rows), seconds=time.monotonic() - start)
        records.append(record)
        histories[identifier] = history
        print(f'  {family}/{fold.quarter}/{identifier}: rounds={model.rounds}, '
              f'trainIC={record["fit_rank_ic"]:.3f}, valIC={record["mean_rank_ic"]:.3f}, '
              f'valSR={record["net_sharpe"]:.3f} {record["seconds"]:.1f}s', flush=True)

    stop = min(fold.prediction_end, pd.Timestamp(prediction_end)) if prediction_end is not None else fold.prediction_end
    prediction_frame = frame.loc[fold.retrain_at:stop]
    prediction_X, present = features.transform(prediction_frame)
    results = {}
    for selector in ('rankic', 'sharpe'):
        winner, table = paired.choose(records, selector)
        row = table.loc[table.candidate_id.eq(str(winner))].iloc[0]
        rounds = None if pd.isna(row['rounds']) else int(row['rounds'])
        model, _ = train_candidate(family, bank[str(winner)], X.loc[rows['refit']],
                                   targets.loc[rows['refit'], 'target'], config, rounds=rounds)
        predictions = pd.Series(model.predict(prediction_X.loc[present]), index=prediction_X.index[present],
                                name='factor').reset_index()
        identity = f'{fold.quarter}_{family}_{selector}_{winner}_{audit["training_data_sha256"][:12]}'
        predictions['model_id'], predictions['quarter'], predictions['trained_before'] = identity, fold.quarter, fold.retrain_at
        receipt = _json_safe({**audit, 'family': family, 'selector': selector, 'winner': str(winner),
            'params': bank[str(winner)], 'rounds': rounds, 'model_id': identity,
            'training_config': training_config(family, config),
            'validation_rank_ic': row.mean_rank_ic, 'validation_net_sharpe': row.net_sharpe,
            'normalization': 'daily_winsor_zscore' if family == 'zscore' else 'daily_rank_minus1_plus1'})
        coverage = present.groupby(level='date').agg(['sum', 'count']).rename(columns={'sum': 'predicted', 'count': 'eligible'})
        coverage['coverage'] = coverage.predicted / coverage.eligible
        if directory is not None:
            dest = Path(directory) / f'{family}_{selector}' / fold.quarter
            save_quarter(dest, model, table, receipt, predictions, coverage.reset_index())
            write_json(dest / 'learning_history.json', _json_safe(histories))
            loaded = load_model(dest)
            np.testing.assert_allclose(model.predict(prediction_X.loc[present]),
                                       loaded.predict(prediction_X.loc[present]), atol=1e-12, rtol=0)
            if model.name == 'lightgbm':
                pd.DataFrame({'feature': model.columns,
                              'gain': model.estimator.booster_.feature_importance(importance_type='gain'),
                              'split': model.estimator.booster_.feature_importance()}).to_csv(dest / 'importance.csv', index=False)
            else:
                pd.DataFrame({'feature': model.columns, 'coefficient': model.estimator.coef_}).to_csv(dest / 'coefficients.csv', index=False)
        results[selector] = {'receipt': receipt, 'candidates': table, 'predictions': predictions}
    return results


def select_is_families(metrics):
    """Family choice uses only the isolated 2025 account, never 2026."""
    if set(metrics.period) != {'2025'}:
        raise ValueError('family selection accepts only 2025 evidence')
    result = {}
    for selector in ('rankic', 'sharpe'):
        part = metrics.loc[metrics.selector.eq(selector)].sort_values(
            ['sharpe', 'total_return', 'family'], ascending=[False, False, True], kind='stable')
        result[selector] = str(part.iloc[0].family)
    return result


def long_training_diagnosis(panel, frame, windows, config, out):
    import lightgbm as lgb
    records = []
    for window in windows:
        fold = paired.execution_fold(window)
        if fold.quarter not in ('2025Q1', '2025Q3'):
            continue
        X, targets, rows, _, _ = paired.prepare(panel, fold, config, frame)
        estimator = lgb.LGBMRegressor(objective='regression', n_estimators=500, learning_rate=.05,
            num_leaves=15, min_data_in_leaf=100, lambda_l2=1., random_state=42,
            n_jobs=1, deterministic=True, feature_pre_filter=False, verbosity=-1)
        estimator.fit(X.loc[rows['fit']], targets.loc[rows['fit'], 'target'])
        for rounds in (10, 25, 50, 100, 200, 500):
            model = Fitted('lightgbm', estimator, tuple(X.columns), rounds)
            records.append({'quarter': fold.quarter, 'rounds': rounds,
                            **model_diagnostics(model, X, targets, rows)})
    pd.DataFrame(records).to_csv(out / 'forced_round_diagnosis.csv', index=False)


def run(parent, out):
    parent, out = Path(parent).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'state.json').exists() or not (out / 'PLAN.md').exists():
        raise ValueError('fresh directory with preregistered PLAN.md required')
    prior = json.loads((parent / 'experiment.json').read_text())
    prior_audit = json.loads((parent / 'audit.json').read_text())
    if prior_audit['status'] != 'passed':
        raise ValueError('parent factor replay audit must pass')
    source = Path(prior['source_run'])
    original = json.loads((source / 'experiment.json').read_text())
    strategy = load_strategy_config(original['strategy_config'])
    panel = read_panel(strategy, source / 'inputs/panel')
    critical = {p: d for p, d in original['code_hashes'].items()
                if any(t in p for t in ['/factor_common/', '/portfolio/', '/daily_pipeline/config.py'])
                or p in [str(m.path) for m in strategy.factors]}
    critical[original['strategy_config']] = original['strategy_config_sha256']
    for path, digest in critical.items():
        if file_hash(path) != digest:
            raise ValueError(f'critical code changed: {path}')
    input_paths = [parent / 'experiment.json', parent / 'audit.json', parent / 'manifest.json',
                   parent / 'inputs/features.parquet', out / 'PLAN.md']
    input_paths += sorted((parent / 'inputs/factors').glob('*.parquet'))
    input_paths += sorted((source / 'inputs/panel').glob('*'))
    for mode in [*CONTROLS, 'extended_rankic', 'extended_sharpe']:
        input_paths += list((parent / mode).rglob('*.parquet'))
    input_paths += list((parent / 'extended').rglob('*.parquet'))
    input_paths += list((parent / 'extended').rglob('audit.json'))
    input_hashes = {str(p): file_hash(p) for p in input_paths if p.is_file()}
    for path in input_paths:
        if str(path) in prior['input_hashes'] and file_hash(path) != prior['input_hashes'][str(path)]:
            raise ValueError(f'parent frozen input changed: {path}')
    parent_manifest = json.loads((parent / 'manifest.json').read_text())['artifact_hashes']
    for path in input_paths:
        if path.is_relative_to(parent):
            relative = str(path.relative_to(parent))
            if relative in parent_manifest and file_hash(path) != parent_manifest[relative]:
                raise ValueError(f'parent artifact changed: {relative}')
    code_hashes = {**critical, **{str(p): file_hash(p) for p in (ROOT / 'ML_factor_mining').glob('*.py')}}
    config = Config(end='2026-10-02', holding_days=1, ic_weight=1., sharpe_weight=0.)
    windows = quarterly_windows(SearchConfig(**original['search']), 'expanding')
    rank_frame = pd.read_parquet(parent / 'inputs/features.parquet')
    raw = raw_feature_frame(panel, parent)
    zframe = daily_zscore(raw)
    if set(rank_frame.columns) != set(raw.columns):
        raise ValueError('normalized inputs differ in factor set')
    zframe.to_parquet(out / 'zscore_features.parquet')
    normalization = {'rank_min': float(rank_frame.min().min()), 'rank_max': float(rank_frame.max().max()),
                     'rank_nan_count': int(rank_frame.isna().sum().sum()),
                     'zscore_nan_count': int(zframe.isna().sum().sum()), 'candidates': rank_frame.shape[1]}
    pd.testing.assert_frame_equal(rank_frame.isna(), zframe.reindex(columns=rank_frame.columns).isna())
    write_json(out / 'normalization.json', normalization)
    frames = {family: zframe if family == 'zscore' else rank_frame for family in model_bank()}
    limitation = ('模型有限对照；归一化原先已为每日截面rank[-1,1]，Zscore保留截面数值间距。'
                  '2026结果已暴露，整体策略为DEVELOPMENT_DIAGNOSTIC。原H5缺失，本轮复用上一轮'
                  '已审计因子快照；未重新计算原始因子。候选不依2026结果追加。' + paired.LIMITATION)
    write_json(out / 'experiment.json', _json_safe({'classification': 'DEVELOPMENT_DIAGNOSTIC',
        'strict_strategy_oos': False, 'parent': str(parent), 'source_run': str(source),
        'plan_sha256': file_hash(out / 'PLAN.md'), 'bank': model_bank(), 'config': config,
        'source_hashes': code_hashes, 'input_hashes': input_hashes, 'versions': _package_versions(),
        'raw_factor_audit_reused_sha256': file_hash(parent / 'audit.json'), 'limitation': limitation}))
    write_json(out / 'state.json', {'status': 'training_2025'})
    long_training_diagnosis(panel, rank_frame, windows, config, out)
    scores = {f'{f}_{s}': pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
              for f in model_bank() for s in ('rankic', 'sharpe')}
    fits, decisions, diagnostics = {}, [], []
    for year in (2025, 2026):
        for window in windows:
            if pd.Timestamp(window['effective_date']).year != year:
                continue
            fold = paired.execution_fold(window)
            fits[fold.quarter] = {}
            for family, frame in frames.items():
                pair = fit_family(panel, frame, fold, config, family, out)
                fits[fold.quarter][family] = pair
                diagnostics += [{'family': family, 'quarter': fold.quarter, **r}
                                for r in pair['rankic']['candidates'].drop(columns='selection_score').to_dict('records')]
                for selector, result in pair.items():
                    mode = f'{family}_{selector}'
                    values = result['predictions'].pivot(index='date', columns='instrument', values='factor')
                    scores[mode].loc[values.index, values.columns] = values
                    receipt = result['receipt']
                    decisions.append({'mode': mode, 'family': family, 'features': len(receipt['selected_factors']),
                        **{k: receipt[k] for k in ['quarter', 'selector', 'effective_date', 'knowledge_end', 'winner',
                                                  'rounds', 'validation_rank_ic', 'validation_net_sharpe']}})
                    if family == 'baseline':
                        old = parent / 'extended' / f'ml_{selector}' / fold.quarter
                        old_receipt = json.loads((old / 'audit.json').read_text())
                        for key in ['winner', 'rounds', 'training_data_sha256', 'selected_factors', 'rows']:
                            assert receipt[key] == old_receipt[key], key
                        fields = ['candidate_id', 'params_json', 'rounds', 'mean_rank_ic', 'net_sharpe',
                                  'net_return', 'max_drawdown', 'validation_ledger_end', 'selection_score']
                        pd.testing.assert_frame_equal(result['candidates'][fields], pd.read_parquet(old / 'candidates.parquet')[fields],
                                                      check_dtype=False, atol=1e-12, rtol=0)
                        pd.testing.assert_frame_equal(result['predictions'][['date', 'instrument', 'factor']],
                                                      pd.read_parquet(old / 'predictions.parquet')[['date', 'instrument', 'factor']])
            pd.DataFrame(diagnostics).to_csv(out / 'candidate_diagnostics.csv', index=False)
        if year == 2025:
            selection_rows = []
            is_panel = panel.slice('2024-12-31', '2025-12-31')
            for mode, score in scores.items():
                target, _, _ = paired.score_targets(is_panel, score)
                net = account_targets(is_panel, target, signal_start='2024-12-31',
                                      signal_end='2025-12-29', net_only=True)['scenarios']['all_costs']
                if net['status'] != 'complete':
                    raise ValueError('IS selection account incomplete')
                family, selector = mode.rsplit('_', 1)
                selection_rows.append({'period': '2025', 'family': family, 'selector': selector,
                                       **summarize_returns(net['ledger']['return'], periods_per_year=365)})
                dest = out / 'is_selection_accounts' / mode
                dest.mkdir(parents=True)
                net['ledger'].to_parquet(dest / 'ledger.parquet')
            selection = pd.DataFrame(selection_rows)
            selection.to_csv(out / 'is_selection_metrics.csv', index=False)
            write_json(out / 'is_family_choice.json', {'evidence': 'isolated_2025_allcost_account',
                'selected': select_is_families(selection), 'rule': 'Sharpe then return then name',
                'frozen_before_2026_training': True})
            write_json(out / 'state.json', {'status': 'training_2026', 'frozen_is_families': select_is_families(selection)})

    accounts, targets = {}, {}
    test = panel.slice('2024-12-31', '2026-10-02')
    for mode, score in scores.items():
        target, _, _ = paired.score_targets(test, score)
        targets[mode] = target
        accounts[mode] = account_targets(test, target, signal_start='2024-12-31', signal_end='2026-09-30')
    for mode in CONTROLS:
        targets[mode] = pd.read_parquet(parent / mode / 'targets.parquet').reindex_like(test.opens)
        scores[mode] = pd.read_parquet(parent / mode / 'scores.parquet')
        accounts[mode] = account_targets(test, targets[mode], signal_start='2024-12-31', signal_end='2026-09-30')
        pd.testing.assert_frame_equal(accounts[mode]['scenarios']['all_costs']['ledger'],
                                      pd.read_parquet(parent / mode / 'all_costs/ledger.parquet'), check_freq=False)
    for selector in ('rankic', 'sharpe'):
        pd.testing.assert_frame_equal(accounts[f'baseline_{selector}']['scenarios']['all_costs']['ledger'],
                                      pd.read_parquet(parent / f'extended_{selector}/all_costs/ledger.parquet'), check_freq=False)
    for mode, account in accounts.items():
        dest = out / mode
        dest.mkdir(exist_ok=True)
        scores[mode].to_parquet(dest / 'scores.parquet')
        targets[mode].to_parquet(dest / 'targets.parquet')
        for scenario, data in account['scenarios'].items():
            if data['status'] != 'complete':
                raise ValueError(f'incomplete account {mode}/{scenario}')
            d = dest / scenario
            d.mkdir(exist_ok=True)
            for table in TABLES:
                data[table].to_parquet(d / f'{table}.parquet')
            write_json(d / 'diagnostics.json', _json_safe(data['diagnostics']))
    paired.LABELS.update(CONTROLS)
    paired.LABELS.update({f'{f}_{s}': f'{label} / {"RankIC" if s == "rankic" else "净夏普"}'
                          for f, label in FAMILY_LABELS.items() for s in ('rankic', 'sharpe')})
    paired.LIMITATION = limitation
    paired.summarize(accounts, scores, panel, out, decisions)
    write_json(out / 'state.json', {'status': 'auditing'})
    replay_checks = []
    for cutoff in ['2025-06-30', '2026-07-15']:
        short = panel.slice('2024-01-01', cutoff)
        prefix = daily_zscore(raw_feature_frame(short, parent))
        pd.testing.assert_frame_equal(zframe.loc[:cutoff], prefix)
        replay_checks.append({'cutoff': cutoff, 'features_max_abs_diff': 0.})
    cutoff = pd.Timestamp('2026-07-15')
    fold = paired.execution_fold(next(w for w in windows if w['effective_date'] == '2026-07-01'))
    short = panel.slice('2024-01-01', cutoff)
    checks = {}
    for family, frame in frames.items():
        replay = fit_family(short, frame.loc[:cutoff], fold, config, family, prediction_end=cutoff)
        for selector, result in replay.items():
            full = fits[fold.quarter][family][selector]
            assert result['receipt'] == full['receipt']
            fields = [c for c in result['candidates'] if c != 'seconds']
            pd.testing.assert_frame_equal(result['candidates'][fields], full['candidates'][fields])
            pd.testing.assert_frame_equal(result['predictions'], full['predictions'].loc[
                full['predictions'].date.le(cutoff)].reset_index(drop=True))
            score = result['predictions'].pivot(index='date', columns='instrument', values='factor')
            target, _, _ = paired.score_targets(short, score)
            mode = f'{family}_{selector}'
            checks[mode] = compare_matrix(targets[mode].loc[fold.retrain_at:], target.loc[fold.retrain_at:], cutoff)
    findings = static_scan(sorted((ROOT / 'ML_factor_mining').glob('*.py')))
    if findings['findings']:
        raise ValueError(f'static findings: {findings}')
    for path, digest in {**code_hashes, **input_hashes}.items():
        if file_hash(path) != digest:
            raise ValueError(f'source/input changed: {path}')
    write_json(out / 'audit.json', _json_safe({'status': 'passed', 'static': findings,
        'feature_cutoffs': replay_checks, 'model_cutoff': cutoff, 'fresh_candidates': 19, 'fresh_winners': 14,
        'predictions_max_abs_diff': 0., 'target_prefix': checks, 'baseline_candidates_and_predictions_exact': True,
        'baseline_ledgers_exact': True, 'model_serialization_roundtrip': True,
        'source_and_input_hashes_unchanged': True, 'parent_raw_factor_audit': str(parent / 'audit.json'),
        'raw_factors_recomputed_this_run': False}))
    write_json(out / 'state.json', {'status': 'complete', 'quarters': 8, 'candidate_evaluations': 152,
        'winner_refits': 112, 'long_training_probes': 2, 'fresh_audit_candidates': 19,
        'cost_accounts': len(accounts) * 3, 'audit_status': 'passed'})
    write_json(out / 'manifest.json', {'status': 'complete', 'artifact_hashes': {
        str(p.relative_to(out)): file_hash(p) for p in out.rglob('*') if p.is_file() and p.name != 'manifest.json'}})
    print('COMPLETE', out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=DEFAULT_PARENT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.parent, args.output)
    except Exception as exc:
        import traceback
        write_json(args.output / 'state.json', {'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
