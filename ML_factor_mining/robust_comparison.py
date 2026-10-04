"""Finite fit-only screening and nested chronological model-selection ablation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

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
from .dataset import FeatureMap, MISSING_PREFIX
from .models import Fitted, candidate_bank, fit_model, load_model
from .training import save_quarter
from .validation import static_scan

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'reports/portfolio/ml_model_optimization_20261003'
ARMS = {'complexity': '筛选+低复杂度 / 单窗口', 'validation': '原特征+原树 / 多窗口',
        'combined': '筛选+低复杂度 / 多窗口'}
CONTROLS = {'baseline_rankic': '原扩展ML / RankIC', 'baseline_sharpe': '原扩展ML / 净夏普',
            'ridge_rankic': '上轮Ridge / RankIC', 'ridge_sharpe': '上轮Ridge / 净夏普',
            'seven_rankic': '原7特征ML / RankIC', 'seven_sharpe': '原7特征ML / 净夏普',
            'equal': '原七因子等权', 'expanding': '原Expanding配权'}


def compact_bank():
    return [('r01', 'ridge', {'alpha': .01}), ('r10', 'ridge', {'alpha': .1}),
            ('t07', 'lightgbm', {'num_leaves': 7, 'max_depth': 3, 'min_data_in_leaf': 200,
                               'lambda_l2': 20., 'lambda_l1': 1., 'feature_fraction': .8, 'max_bin': 63}),
            ('t15', 'lightgbm', {'num_leaves': 15, 'max_depth': 4, 'min_data_in_leaf': 200,
                               'lambda_l2': 20., 'lambda_l1': 1., 'feature_fraction': .8, 'max_bin': 63})]


def bank_for(arm):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    return [(i, 'lightgbm', p) for i, p in candidate_bank('lightgbm')] if arm == 'validation' else compact_bank()


def feature_ic(frame, target, min_pairs=20):
    """Equal-date Spearman per feature, retaining pair-specific missing masks."""
    values = frame.where(target.notna(), axis=0)
    y = pd.DataFrame(np.broadcast_to(target.to_numpy()[:, None], values.shape),
                     index=values.index, columns=values.columns).where(values.notna())
    xr, yr = values.groupby(level='date').rank(), y.groupby(level='date').rank()
    xc = xr - xr.groupby(level='date').transform('mean')
    yc = yr - yr.groupby(level='date').transform('mean')
    numer = (xc * yc).groupby(level='date').sum(min_count=1)
    denom = np.sqrt((xc ** 2).groupby(level='date').sum() * (yc ** 2).groupby(level='date').sum())
    counts = values.notna().groupby(level='date').sum()
    return (numer / denom).where(counts >= min_pairs)


def block_stats(daily):
    blocks = np.array_split(np.arange(len(daily)), 3)
    return np.array([daily.iloc[indices].mean() for indices in blocks])


def screen_features(frame, targets, config):
    """All supervised selection uses the supplied fitting rows, never validation."""
    if frame.index.difference(targets.index).size:
        raise ValueError('screen labels do not cover fitting rows')
    admission = FeatureMap.fit(frame, config.coverage)
    values = frame.loc[:, list(admission.factors)]
    daily = feature_ic(values, targets.loc[frame.index, 'raw_return'], config.min_pairs)
    blocks = block_stats(daily)
    means = np.mean(blocks, axis=0)
    deviations = np.std(blocks, axis=0, ddof=1)
    direction = np.where(means >= 0, 1., -1.)
    agree = ((blocks * direction) > 0).sum(axis=0)
    robust = np.abs(means) - .5 * deviations
    table = pd.DataFrame({'feature': values.columns, 'mean_ic': means, 'block_sd': deviations,
                          'robust_ic': robust, 'direction': direction, 'sign_blocks': agree})
    for i in range(3):
        table[f'block{i + 1}_ic'] = blocks[i]
    table = table.sort_values(['robust_ic', 'feature'], ascending=[False, True], kind='stable')
    # Average absolute same-date Spearman detects sign-inverted duplicates too.
    ranks = values.groupby(level='date').rank()
    sum_corr = np.zeros((len(values.columns), len(values.columns)))
    count_corr = np.zeros_like(sum_corr)
    for _, part in ranks.groupby(level='date', sort=False):
        corr = part.corr(min_periods=config.min_pairs).to_numpy()
        finite = np.isfinite(corr)
        sum_corr += np.where(finite, np.abs(corr), 0.)
        count_corr += finite
    corr = pd.DataFrame(np.divide(sum_corr, count_corr, out=np.zeros_like(sum_corr), where=count_corr > 0),
                        index=values.columns, columns=values.columns)
    selected, records = [], []
    for row in table.to_dict('records'):
        name = row['feature']
        reason = 'selected'
        overlap = float(corr.loc[name, selected].max()) if selected else 0.
        incremental = None
        if not np.isfinite(row['robust_ic']) or abs(row['mean_ic']) < .01 or row['robust_ic'] <= 0 or row['sign_blocks'] < 2:
            reason = 'weak_or_unstable_fit_ic'
        elif len(selected) >= 16:
            reason = 'fixed_feature_cap'
        elif overlap >= .85:
            reason = 'redundant_daily_rank'
        else:
            observed = values[name].notna()
            if selected:
                design = np.column_stack([np.ones(len(values)), values[selected].fillna(0.).to_numpy()])
                coef = np.linalg.lstsq(design[observed], values.loc[observed, name].to_numpy(), rcond=None)[0]
                residual = (values[name] - design @ coef).where(observed)
            else:
                residual = values[name]
            residual_ic = feature_ic(residual.to_frame(name), targets.loc[frame.index, 'raw_return'], config.min_pairs)
            inc_blocks = block_stats(residual_ic)[:, 0] * row['direction']
            incremental = float(np.mean(inc_blocks))
            if not np.isfinite(incremental) or incremental < .005 or (inc_blocks > 0).sum() < 2:
                reason = 'no_stable_residual_increment'
            else:
                selected.append(name)
        records.append({**{k: None if isinstance(v, float) and not np.isfinite(v) else v
                           for k, v in row.items()},
                        'max_daily_abs_corr': overlap, 'residual_ic': incremental, 'decision': reason})
    # Preserve existing neutral imputation and indicator contract; sorted order.
    features = FeatureMap(tuple(sorted(selected)), {'admission': admission.diagnostics,
                          'screen_rows': len(frame), 'screen_end': str(frame.index.get_level_values('date').max()),
                          'max_label_exit': str(targets.loc[frame.index, 'exit_date'].max()),
                          'abstain': not selected, 'screen': records})
    return features, pd.DataFrame(records)


def transform(features, frame):
    if features.factors:
        X, _ = features.transform(frame)
        return X
    # Constant fallback has a finite dummy input and yields identical predictions.
    return pd.DataFrame({'__abstain__': 0.}, index=frame.index)


def fit_candidate(name, params, X, y, config, X_val=None, y_val=None, rounds=None):
    if list(X.columns) == ['__abstain__']:
        return Fitted('ridge', {'coef': [0.], 'intercept': float(np.mean(y))}, tuple(X.columns), None)
    if name == 'ridge' or 'max_depth' not in params:
        return fit_model(name, params, X, y, config, X_val=X_val, y_val=y_val, rounds=rounds)
    import lightgbm as lgb
    estimator = lgb.LGBMRegressor(objective='regression', n_estimators=int(rounds or config.max_rounds),
        learning_rate=.05, random_state=config.seed, n_jobs=config.threads, deterministic=True,
        feature_pre_filter=False, verbosity=-1, **params)
    if rounds is None:
        estimator.fit(X, y, eval_X=X_val, eval_y=y_val,
                      callbacks=[lgb.early_stopping(config.patience, verbose=False)])
    else:
        estimator.fit(X, y)
    return Fitted('lightgbm', estimator, tuple(X.columns), int(rounds or estimator.best_iteration_))


@dataclass(frozen=True)
class ValidationWindow:
    score_start: pd.Timestamp
    end_exclusive: pd.Timestamp
    stop_start: pd.Timestamp
    nested: bool


def validation_windows(fold, multi):
    if not multi:
        return [ValidationWindow(fold.validation_start, fold.retrain_at, fold.validation_start, False)]
    edges = [fold.retrain_at - pd.DateOffset(months=m) for m in (6, 4, 2, 0)]
    return [ValidationWindow(start, end, start - pd.Timedelta(days=45), True)
            for start, end in zip(edges[:-1], edges[1:])]


def temporal_masks(index, window, history_start, holding_days=1):
    dates = index.get_level_values('date')
    exits = dates + pd.Timedelta(days=holding_days + 1)
    return {
        'fit': (dates >= history_start) & (exits < window.stop_start),
        'stop': (dates >= window.stop_start) & (exits < (window.score_start if window.nested else window.end_exclusive)),
        'inner_refit': (dates >= history_start) & (exits < window.score_start),
        'score': (dates >= window.score_start) & (exits < window.end_exclusive),
    }


def strategy_targets(panel, score):
    # A constant/abstaining forecast has no ranking information or position.
    informative = score.std(axis=1, ddof=0).gt(1e-12)
    return paired.score_targets(panel, score.where(informative, axis=0))


def diagnostics(model, X, labels, rows, prefix):
    y = labels.loc[rows, 'target'].to_numpy()
    pred = model.predict(X.loc[rows])
    ic = feature_ic(pd.Series(pred, index=rows).to_frame('prediction'), labels.loc[rows, 'raw_return'])
    mean_ic = float(ic.prediction.mean())
    return {f'{prefix}_rank_ic': mean_ic if np.isfinite(mean_ic) else None,
            f'{prefix}_rmse': float(np.sqrt(np.mean((y - pred) ** 2)))}


def complexity_key(name, params, identifier):
    return (0, -params['alpha'], identifier) if name == 'ridge' else (1, params['num_leaves'], identifier)


def stable_choose(records, bank, selector):
    if selector not in ('rankic', 'sharpe'):
        raise ValueError('unknown selector')
    metric = 'mean_rank_ic' if selector == 'rankic' else 'net_sharpe'
    tolerance = .005 if selector == 'rankic' else .10
    choices = []
    for identifier, name, params in bank:
        part = pd.DataFrame(records).loc[lambda x: x.candidate_id.eq(identifier)]
        vals = part[metric].to_numpy(dtype=float)
        if len(vals) != 3 or not np.isfinite(vals).all():
            raise ValueError('stable selection requires all three finite windows')
        mean, std, worst = float(vals.mean()), float(vals.std(ddof=1)), float(vals.min())
        choices.append({'candidate_id': identifier, 'status': 'valid', 'mean': mean, 'sd': std,
                        'worst': worst, 'positive_windows': int((vals > 0).sum()),
                        'stable': int((vals > 0).sum()) >= 2, 'utility': mean - .5 * std + .25 * worst,
                        'model': name, 'params_json': json.dumps(params, sort_keys=True),
                        'complexity': complexity_key(name, params, identifier)})
    table = pd.DataFrame(choices)
    eligible = table.loc[table.stable] if table.stable.any() else table
    best = float(eligible.utility.max())
    near = eligible.loc[eligible.utility.ge(best - tolerance)]
    winner = sorted(near.to_dict('records'), key=lambda r: r['complexity'])[0]['candidate_id']
    table['selected'] = table.candidate_id.eq(winner)
    table['selection_stable'] = bool(table.stable.any())
    return winner, table.drop(columns='complexity')


def digest_frame(frame):
    return sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()


def fit_arm(panel, frame, fold, config, arm, directory=None, prediction_end=None):
    screen = arm != 'validation'
    multi = arm != 'complexity'
    bank = bank_for(arm)
    known = fold.retrain_at - pd.Timedelta(days=1)
    history = panel.slice(fold.history_start, known)
    common_frame, _ = paired.feature_panel(history)
    data = frame.reindex(common_frame.index)
    labels = paired.build_targets(history.opens, common_universe(history), config).reindex(data.index)
    records, screens, window_receipts = [], [], []
    for number, window in enumerate(validation_windows(fold, multi)):
        masks = temporal_masks(data.index, window, fold.history_start, config.holding_days)
        rows = {k: data.index[mask & labels.target.notna().to_numpy()] for k, mask in masks.items()}
        for key, minimum in [('fit', config.min_fit_dates), ('stop', 30), ('score', config.min_val_dates)]:
            if rows[key].get_level_values('date').nunique() < minimum:
                raise ValueError(f'insufficient {arm}/{fold.quarter}/{number}/{key} dates')
        limits = {'fit': window.stop_start, 'stop': window.score_start if multi else window.end_exclusive,
                  'inner_refit': window.score_start, 'score': window.end_exclusive}
        for key in rows:
            if not rows[key].empty and not labels.loc[rows[key], 'exit_date'].max() < limits[key]:
                raise AssertionError(f'label crosses {key} boundary')
        features, decisions = screen_features(data.loc[rows['fit']], labels, config) if screen else (
            FeatureMap.fit(data.loc[rows['fit']], config.coverage), pd.DataFrame())
        if not decisions.empty:
            screens.append(decisions.assign(window=number, phase='inner_fit'))
        X = transform(features, data)
        receipt = _json_safe({'window': number, 'score_start': window.score_start, 'score_end_exclusive': window.end_exclusive,
            'early_stop_start': window.stop_start, 'nested': multi, 'selected_factors': features.factors,
            'rows': {k: len(v) for k, v in rows.items()},
            'max_label_exit': {k: labels.loc[v, 'exit_date'].max() for k, v in rows.items()},
            'fit_data_sha256': digest_frame(pd.concat([X.loc[rows['fit']], labels.loc[rows['fit'], ['target']]], axis=1)),
            'feature_screen': features.diagnostics})
        window_receipts.append(receipt)
        eval_panel = panel.slice(window.score_start, window.end_exclusive - pd.Timedelta(days=1))
        signal_end = window.end_exclusive - pd.Timedelta(days=3)
        dates = X.index.get_level_values('date')
        infer_rows = X.index[(dates >= window.score_start) & (dates <= signal_end)]
        for identifier, name, params in bank:
            started = time.monotonic()
            tuned = fit_candidate(name, params, X.loc[rows['fit']], labels.loc[rows['fit'], 'target'], config,
                                  X_val=X.loc[rows['stop']], y_val=labels.loc[rows['stop'], 'target'])
            diag = {**diagnostics(tuned, X, labels, rows['fit'], 'fit'),
                    **diagnostics(tuned, X, labels, rows['stop'], 'stop')}
            model = fit_candidate(name, params, X.loc[rows['inner_refit']], labels.loc[rows['inner_refit'], 'target'],
                                  config, rounds=tuned.rounds) if multi else tuned
            score = pd.Series(model.predict(X.loc[infer_rows]), index=infer_rows).unstack('instrument')
            target, _, _ = strategy_targets(eval_panel, score)
            account = account_targets(eval_panel, target, signal_start=window.score_start,
                                      signal_end=signal_end, net_only=True)['scenarios']['all_costs']
            if account['status'] != 'complete' or not account['diagnostics']['liquidation_reached']:
                raise ValueError('incomplete candidate account')
            if account['ledger'].index[-1] >= window.end_exclusive:
                raise AssertionError('account crosses selection boundary')
            metrics = summarize_returns(account['ledger']['return'], periods_per_year=365)
            ic = feature_ic(pd.Series(model.predict(X.loc[rows['score']]), index=rows['score']).to_frame('prediction'),
                            labels.loc[rows['score'], 'raw_return'], config.min_pairs)
            mean_ic = float(ic.prediction.mean())
            # An explicitly abstaining model is evaluated as zero forecast alpha.
            abstain = not features.factors
            if abstain:
                mean_ic = 0.
            record = {'candidate_id': identifier, 'window': number, 'model': name,
                'params_json': json.dumps(params, sort_keys=True), 'rounds': tuned.rounds,
                'features': len(features.factors), 'abstain': abstain, 'status': 'valid',
                'mean_rank_ic': mean_ic, 'net_sharpe': metrics['sharpe'] if not abstain else 0.,
                'net_return': metrics['total_return'], 'max_drawdown': metrics['max_drawdown'],
                'ic_dates': int(ic.prediction.notna().sum()), 'score_start': window.score_start,
                'score_end_exclusive': window.end_exclusive, 'validation_ledger_end': account['ledger'].index[-1],
                **diag, **diagnostics(model, X, labels, rows['score'], 'unseen_score' if multi else 'legacy_score')}
            if not np.isfinite([record['mean_rank_ic'], record['net_sharpe']]).all():
                raise ValueError('nonfinite candidate score')
            records.append(_json_safe(record))
            print(f' {arm}/{fold.quarter}/w{number}/{identifier}: k={len(features.factors)} '
                  f'rounds={tuned.rounds} fitIC={diag["fit_rank_ic"]} '
                  f'scoreIC={mean_ic:.3f} SR={record["net_sharpe"]:.2f} {time.monotonic()-started:.1f}s', flush=True)
    all_records = pd.DataFrame(records)
    mature = data.index[labels.target.notna().to_numpy() & (labels.exit_date < fold.retrain_at).to_numpy()]
    features, final_screen = screen_features(data.loc[mature], labels, config) if screen else (
        FeatureMap.fit(data.loc[mature], config.coverage), pd.DataFrame())
    if not final_screen.empty:
        screens.append(final_screen.assign(window=-1, phase='outer_refit'))
    refitX = transform(features, data.loc[mature])
    refitY = labels.loc[mature, 'target']
    stop = min(fold.prediction_end, pd.Timestamp(prediction_end)) if prediction_end is not None else fold.prediction_end
    prediction_X = transform(features, frame.loc[fold.retrain_at:stop])
    training_digest = digest_frame(pd.concat([refitX, refitY.rename('target')], axis=1))
    results = {}
    for selector in ('rankic', 'sharpe'):
        if multi:
            winner, table = stable_choose(records, bank, selector)
        else:
            winner, table = paired.choose(records, selector)
        identifier, name, params = next(entry for entry in bank if entry[0] == winner)
        selected_rows = all_records.loc[all_records.candidate_id.eq(winner)]
        selected_rounds = selected_rows['rounds'].dropna()
        rounds = max(1, int(np.rint(selected_rounds.median()))) if len(selected_rounds) else None
        model = fit_candidate(name, params, refitX, refitY, config, rounds=rounds)
        predictions = pd.Series(model.predict(prediction_X), index=prediction_X.index, name='factor').reset_index()
        identity = f'{fold.quarter}_{arm}_{selector}_{winner}_{training_digest[:12]}'
        predictions['model_id'], predictions['quarter'], predictions['trained_before'] = identity, fold.quarter, fold.retrain_at
        receipt = _json_safe({'quarter': fold.quarter, 'arm': arm, 'selector': selector, 'winner': winner,
            'model': name, 'params': params, 'rounds': rounds, 'model_id': identity,
            'effective_date': fold.retrain_at + pd.Timedelta(days=1), 'knowledge_end': known,
            'selected_factors': features.factors, 'feature_screen': features.diagnostics,
            'outer_rows': len(mature), 'max_label_exit': labels.loc[mature, 'exit_date'].max(),
            'training_data_sha256': training_digest, 'windows': window_receipts,
            'selection_stable': bool(table.selection_stable.iloc[0]) if multi else None,
            'validation_rank_ic': float(selected_rows.mean_rank_ic.mean()),
            'validation_net_sharpe': float(selected_rows.net_sharpe.mean()),
            'early_stop_score_separate': multi, 'final_training_config': config})
        if directory is not None:
            dest = Path(directory) / f'{arm}_{selector}' / fold.quarter
            coverage = predictions.groupby('date').size().rename('predicted').to_frame()
            coverage['eligible'] = coverage.predicted
            coverage['coverage'] = 1.
            save_quarter(dest, model, table, receipt, predictions, coverage.reset_index())
            all_records.to_csv(dest / 'window_candidates.csv', index=False)
            if screens:
                pd.concat(screens, ignore_index=True).to_csv(dest / 'feature_screen.csv', index=False)
            np.testing.assert_allclose(model.predict(prediction_X), load_model(dest).predict(prediction_X), atol=1e-12, rtol=0)
        results[selector] = {'receipt': receipt, 'candidates': table, 'window_records': all_records,
                             'screens': pd.concat(screens, ignore_index=True) if screens else pd.DataFrame(),
                             'predictions': predictions}
    return results


def load_inputs(parent, out):
    prior = json.loads((parent / 'experiment.json').read_text())
    if json.loads((parent / 'audit.json').read_text())['status'] != 'passed':
        raise ValueError('model parent audit did not pass')
    breadth = Path(prior['parent'])
    source = Path(prior['source_run'])
    original = json.loads((source / 'experiment.json').read_text())
    critical = {p: d for p, d in original['code_hashes'].items()
                if any(t in p for t in ['/factor_common/', '/portfolio/', '/daily_pipeline/config.py'])
                or p in prior['source_hashes'] and '/factor_analyse/' in p}
    critical[original['strategy_config']] = original['strategy_config_sha256']
    inputs = [out / 'PLAN.md', parent / 'experiment.json', parent / 'audit.json', parent / 'manifest.json',
              breadth / 'audit.json', breadth / 'inputs/features.parquet']
    inputs += list((source / 'inputs/panel').glob('*'))
    for mode in CONTROLS:
        inputs += list((parent / mode).rglob('*.parquet'))
        inputs += list((parent / mode).rglob('audit.json'))
    hashes = {str(p): file_hash(p) for p in inputs if p.is_file()}
    manifest = json.loads((parent / 'manifest.json').read_text())['artifact_hashes']
    for p in inputs:
        if p.is_relative_to(parent) and str(p.relative_to(parent)) in manifest:
            if file_hash(p) != manifest[str(p.relative_to(parent))]:
                raise ValueError(f'parent artifact changed: {p}')
        if str(p) in prior['input_hashes'] and file_hash(p) != prior['input_hashes'][str(p)]:
            raise ValueError(f'frozen input changed: {p}')
    for p, digest in critical.items():
        if file_hash(p) != digest:
            raise ValueError(f'critical source changed: {p}')
    code = {**critical, **{str(p): file_hash(p) for p in (ROOT / 'ML_factor_mining').glob('*.py')}}
    strategy = load_strategy_config(original['strategy_config'])
    return read_panel(strategy, source / 'inputs/panel'), pd.read_parquet(breadth / 'inputs/features.parquet'), original, hashes, code


def run(parent, out):
    parent, out = Path(parent).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'PLAN.md').is_file() or (out / 'state.json').exists():
        raise ValueError('fresh preregistered output directory required')
    panel, frame, original, inputs, code = load_inputs(parent, out)
    config = Config(end='2026-10-02', holding_days=1, ic_weight=1., sharpe_weight=0.)
    windows = quarterly_windows(SearchConfig(**original['search']), 'expanding')
    limitation = ('DEVELOPMENT_DIAGNOSTIC：2026已反复查看。主方案combined_sharpe事前固定；'
        '同币池、每日5组、总名义敞口50%、次日open、每边手续费5bp/滑点10bp、实际资金费。'
        '多窗口方案把早停与评分分开；单窗口复杂度对照保留旧早停/评分共用，以隔离改动。'
        '原始H5缺失，复用父实验审计后的67因子快照，未重新计算原始因子。'
        '2026-10-02开盘清仓，365日年化，未建模盘口冲击/强平，2026Q4不完整。')
    write_json(out / 'experiment.json', _json_safe({'classification': 'DEVELOPMENT_DIAGNOSTIC',
        'strict_strategy_oos': False, 'primary': 'combined_sharpe', 'parent': str(parent),
        'source_run': str(Path(json.loads((parent / 'experiment.json').read_text())['source_run'])),
        'config': config, 'banks': {a: bank_for(a) for a in ARMS}, 'plan_sha256': file_hash(out / 'PLAN.md'),
        'input_hashes': inputs, 'source_hashes': code, 'versions': _package_versions(), 'limitation': limitation}))
    scores = {f'{a}_{s}': pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
              for a in ARMS for s in ('rankic', 'sharpe')}
    fits, decisions, candidate_rows = {}, [], []
    for window in windows:
        fold = paired.execution_fold(window)
        write_json(out / 'state.json', {'status': 'training', 'quarter': fold.quarter})
        fits[fold.quarter] = {}
        for arm in ARMS:
            pair = fit_arm(panel, frame, fold, config, arm, out)
            fits[fold.quarter][arm] = pair
            candidate_rows += pair['rankic']['window_records'].assign(arm=arm, quarter=fold.quarter).to_dict('records')
            for selector, result in pair.items():
                mode = f'{arm}_{selector}'
                predictions = result['predictions'].pivot(index='date', columns='instrument', values='factor')
                scores[mode].loc[predictions.index, predictions.columns] = predictions
                receipt = result['receipt']
                decisions.append({'mode': mode, 'arm': arm, 'selector': selector,
                    'features': len(receipt['selected_factors']), 'model': receipt['model'],
                    **{k: receipt[k] for k in ['quarter', 'winner', 'rounds', 'effective_date', 'knowledge_end',
                                              'validation_rank_ic', 'validation_net_sharpe', 'selection_stable']}})
        pd.DataFrame(candidate_rows).to_csv(out / 'candidate_diagnostics.csv', index=False)
    accounts, targets = {}, {}
    test = panel.slice('2024-12-31', '2026-10-02')
    for mode, score in scores.items():
        target, _, _ = strategy_targets(test, score)
        targets[mode] = target
        accounts[mode] = account_targets(test, target, signal_start='2024-12-31', signal_end='2026-09-30')
    for mode in CONTROLS:
        scores[mode] = pd.read_parquet(parent / mode / 'scores.parquet')
        targets[mode] = pd.read_parquet(parent / mode / 'targets.parquet').reindex_like(test.opens)
        accounts[mode] = account_targets(test, targets[mode], signal_start='2024-12-31', signal_end='2026-09-30')
        pd.testing.assert_frame_equal(accounts[mode]['scenarios']['all_costs']['ledger'],
            pd.read_parquet(parent / mode / 'all_costs/ledger.parquet'), check_exact=True, check_freq=False)
    for mode, account in accounts.items():
        dest = out / mode
        dest.mkdir(exist_ok=True)
        scores[mode].to_parquet(dest / 'scores.parquet')
        targets[mode].to_parquet(dest / 'targets.parquet')
        for scenario, data in account['scenarios'].items():
            if data['status'] != 'complete':
                raise ValueError(f'incomplete final account {mode}/{scenario}')
            d = dest / scenario
            d.mkdir(exist_ok=True)
            for table in TABLES:
                data[table].to_parquet(d / f'{table}.parquet')
            write_json(d / 'diagnostics.json', _json_safe(data['diagnostics']))
    paired.LABELS.update(CONTROLS)
    paired.LABELS.update({f'{a}_{s}': f'{label} / {"RankIC" if s == "rankic" else "净夏普"}'
                          for a, label in ARMS.items() for s in ('rankic', 'sharpe')})
    paired.LIMITATION = limitation
    paired.summarize(accounts, scores, panel, out, decisions)
    write_json(out / 'state.json', {'status': 'auditing'})
    checks = []
    for quarter, cutoff in [('2025Q2', '2025-04-15'), ('2026Q3', '2026-07-15')]:
        cut = pd.Timestamp(cutoff)
        short = panel.slice('2024-01-01', cut)
        fold = paired.execution_fold(next(w for w in windows if w['effective_date'] == str(pd.Period(quarter).start_time.date())))
        for arm in ARMS:
            replay = fit_arm(short, frame.loc[:cut], fold, config, arm, prediction_end=cut)
            for selector, result in replay.items():
                full = fits[quarter][arm][selector]
                assert result['receipt'] == full['receipt']
                pd.testing.assert_frame_equal(result['candidates'], full['candidates'], check_exact=True)
                pd.testing.assert_frame_equal(result['window_records'], full['window_records'], check_exact=True)
                pd.testing.assert_frame_equal(result['screens'], full['screens'], check_exact=True)
                prefix = full['predictions'].loc[full['predictions'].date.le(cut)].reset_index(drop=True)
                pd.testing.assert_frame_equal(result['predictions'], prefix, rtol=0, atol=1e-12)
                pred = result['predictions'].pivot(index='date', columns='instrument', values='factor')
                target, _, _ = strategy_targets(short, pred)
                mode = f'{arm}_{selector}'
                check = compare_matrix(targets[mode].loc[fold.retrain_at:], target.loc[fold.retrain_at:], cut)
                checks.append({'quarter': quarter, 'cutoff': cutoff, 'mode': mode,
                               'prediction_max_abs_diff': 0., 'screens_and_choices_exact': True, 'targets': check})
    scan = static_scan(sorted((ROOT / 'ML_factor_mining').glob('*.py')))
    if scan['findings']:
        raise ValueError(f'static scan failed: {scan}')
    for p, digest in {**inputs, **code}.items():
        if file_hash(p) != digest:
            raise ValueError(f'input or code changed during run: {p}')
    write_json(out / 'audit.json', _json_safe({'status': 'passed', 'static': scan, 'cutoff_retrains': checks,
        'fresh_audit_candidate_evaluations': 68, 'fresh_audit_inner_refits': 60, 'fresh_audit_outer_refits': 12,
        'controls_exact_max_abs_diff': {m: 0. for m in CONTROLS}, 'native_model_roundtrip': True,
        'raw_factors_recomputed_this_run': False, 'raw_factor_audit_reused': str(Path(json.loads((parent / 'experiment.json').read_text())['parent']) / 'audit.json'),
        'source_and_input_hashes_unchanged': True}))
    write_json(out / 'state.json', {'status': 'complete', 'quarters': 8, 'candidate_evaluations': 272,
        'inner_refits': 240, 'outer_refits': 48, 'cost_accounts': 42, 'audit_status': 'passed'})
    print('COMPLETE', out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=PARENT)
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
