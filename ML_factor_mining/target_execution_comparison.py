"""Finite return-target / sparse cost-aware execution ablation.

Features inherit the audited, chronological maps from robust_comparison.
Forward returns are supervised labels only. Execution uses predictions and
lagged observed funding, never these labels or future funding events.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from factor_common.backtest import run_target_backtest
from factor_common.metrics import summarize_returns
from portfolio.fixed_artifacts import TABLES
from portfolio.improvement import common_universe
from portfolio.main_walkforward import file_hash
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from . import comparison as paired
from . import robust_comparison as robust
from .artifacts import _json_safe, _package_versions, write_json
from .config import Config
from .dataset import FeatureMap
from .models import fit_model, load_model
from .training import save_quarter
from .validation import static_scan

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'reports/portfolio/ml_robust_selection_20261003'
FAMILIES = ('rank', 'magnitude')
HORIZONS = (1, 3, 5)
ALPHAS = (.01, .1)
LABELS = {'original': '原方案：1日排名', 'target': '收益幅度+期限选择',
          'execution': '原预测+交易门控/缓冲', 'combined': '收益幅度+交易门控/缓冲',
          'rank_horizon': '排名标签+期限选择', 'rank_horizon_execution': '排名+期限+交易层',
          'rank_h3': '排名/3日', 'rank_h5': '排名/5日',
          'magnitude_h1': '收益幅度/1日', 'magnitude_h3': '收益幅度/3日',
          'magnitude_h5': '收益幅度/5日', 'equal': '原七因子等权',
          'expanding': '原Expanding配权', 'seven_rankic': '原7特征ML/RankIC'}
CONTROLS = {'original': 'combined_sharpe', 'equal': 'equal',
            'expanding': 'expanding', 'seven_rankic': 'seven_rankic'}


def candidate_bank(family=None, horizon=None):
    return [(f'{kind}_h{h}_r{int(alpha * 100):02d}', 'ridge', {'alpha': alpha})
            for kind in FAMILIES if family is None or kind == family
            for h in HORIZONS if horizon is None or h == horizon for alpha in ALPHAS]


def clip_training_target(values, family, bounds=None):
    """Bounds are estimated exclusively from the supplied fitting labels."""
    if family == 'rank':
        return values.copy(), None
    if family != 'magnitude':
        raise ValueError('unknown target family')
    limits = tuple(float(v) for v in values.quantile([.01, .99])) if bounds is None else tuple(bounds)
    return values.clip(*limits), limits


def calibrate(predictions, raw):
    """Learn return units on earlier unseen predictions, before scoring."""
    p = predictions - predictions.groupby(level='date').transform('mean')
    y = raw - raw.groupby(level='date').transform('mean')
    good = p.notna() & y.notna()
    denominator = float((p[good] ** 2).sum())
    slope = max(0., float((p[good] * y[good]).sum()) / denominator) if denominator > 1e-20 else 0.
    cap = float(y[good].abs().quantile(.99)) if good.any() else 0.
    return {'slope': slope, 'cap': cap, 'rows': int(good.sum())}


def return_units(score, calibration):
    centered = score.sub(score.mean(axis=1), axis=0)
    return (centered * calibration['slope']).clip(-calibration['cap'], calibration['cap'])


def known_funding(panel):
    """Trailing daily sums of rates; exclude the entire signal day."""
    daily = pd.DataFrame(0., index=panel.opens.index, columns=panel.opens.columns)
    events = panel.events.copy()
    if not events.empty:
        events['date'] = pd.to_datetime(events.funding_time, utc=True).dt.tz_localize(None).dt.normalize()
        sums = events.groupby(['date', 'instrument']).funding_rate.sum().unstack('instrument')
        daily = sums.reindex_like(daily).fillna(0.)
    return daily.rolling(30, min_periods=15).mean().shift(1).fillna(0.)


def decision_schedule(index, start, end, holding_days):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return index[(index >= start) & (index <= end) & ((index - start).days % holding_days == 0)]


def execution_path(panel, score, forecasts, specs, *, gated=False, funding=None):
    """NaN row means no order; zero row means close positions at next open.

    Cost estimates use the previous target, not unseen next-open quantities.
    Certified accounting separately computes actual drift, fees and funding.
    Quarter starts always decide anew, so no policy state leaks across folds.
    """
    desired, _, _ = robust.strategy_targets(panel, score)
    funding = known_funding(panel) if funding is None else funding.reindex_like(panel.opens)
    common = common_universe(panel)
    targets = pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
    records = []
    c = panel.profile.fee_rate + panel.profile.slippage
    for spec in specs:
        days = decision_schedule(panel.opens.index, spec['start'], spec['end'], spec['horizon'])
        previous = pd.Series(0., index=panel.opens.columns)
        for number, day in enumerate(days):
            proposed = desired.loc[day].copy()
            alpha = (forecasts.loc[day] - funding.loc[day] * spec['horizon']).fillna(0.)
            gross = float(proposed.abs().sum())
            expected = float(proposed.dot(alpha))
            prior_gross = float(previous.abs().sum())
            prior_edge = float(previous.dot(alpha))
            change = proposed - previous
            turnover = float(change.abs().sum())
            improvement = float(change.dot(alpha))
            entry_threshold = gross * (2 * c + .0015)
            swap_threshold = turnover * (c + .0015)
            forced = bool((previous.abs().gt(0) & ~common.loc[day]).any())
            chosen, reason = proposed, 'plain_rebalance'
            if gated:
                if not spec['stable']:
                    chosen, reason = proposed * 0., 'historical_gate_cash'
                elif gross == 0:
                    chosen, reason = proposed * 0., 'no_valid_ranking_cash'
                elif number == 0 or prior_gross == 0 or forced:
                    if expected <= entry_threshold:
                        chosen, reason = proposed * 0., 'entry_edge_below_cost'
                    else:
                        reason = 'enter_or_forced_refresh'
                elif prior_edge <= prior_gross * c:
                    if expected > entry_threshold:
                        reason = 'replace_weak_holdings'
                    else:
                        chosen, reason = proposed * 0., 'exit_weak_holdings'
                elif improvement <= swap_threshold:
                    chosen, reason = None, 'keep_holdings_cost_buffer'
                else:
                    reason = 'swap_edge_above_cost'
            if chosen is not None:
                targets.loc[day] = chosen
                previous = chosen.copy()
            records.append({'date': day, 'quarter': spec.get('quarter'), 'horizon': spec['horizon'],
                'stable': bool(spec['stable']), 'gated': gated, 'reason': reason,
                'order_submitted': chosen is not None, 'expected_portfolio_return': expected,
                'previous_expected_return': prior_edge, 'expected_improvement': improvement,
                'entry_threshold': entry_threshold, 'swap_threshold': swap_threshold,
                'estimated_turnover': turnover, 'last_target_gross': float(previous.abs().sum())})
    return targets, pd.DataFrame(records)


def choose(records, family, horizon=None):
    bank = candidate_bank(family, horizon)
    winner, table = robust.stable_choose(records, bank, 'sharpe')
    # Gate only on the selected candidate's evidence, not other candidates.
    chosen = table.loc[table.candidate_id.eq(winner)].iloc[0]
    return winner, table, bool(chosen.stable and chosen['mean'] > 0.)


def fit_fold(panel, frame, fold, parent, directory=None, prediction_end=None):
    """All candidate evidence ends strictly before the quarterly retrain date."""
    old = json.loads((Path(parent) / 'combined_sharpe' / fold.quarter / 'audit.json').read_text())
    if old['model'] != 'ridge':
        raise ValueError('this fixed comparison requires the inherited Ridge control')
    history = panel.slice(fold.history_start, fold.retrain_at - pd.Timedelta(days=1))
    common_frame, _ = paired.feature_panel(history)
    data = frame.reindex(common_frame.index)
    records, calibrations, receipts, label_sets = [], {}, [], {}
    for family in FAMILIES:
        for horizon in HORIZONS:
            config = Config(holding_days=horizon, target_type='rank_return' if family == 'rank' else 'raw_return')
            labels = paired.build_targets(history.opens, common_universe(history), config).reindex(data.index)
            label_sets[family, horizon] = labels
            for number, window in enumerate(robust.validation_windows(fold, True)):
                masks = robust.temporal_masks(data.index, window, fold.history_start, horizon)
                rows = {k: data.index[v & labels.target.notna().to_numpy()] for k, v in masks.items()}
                for key, minimum in [('fit', 120), ('stop', 30), ('score', 45)]:
                    if rows[key].get_level_values('date').nunique() < minimum:
                        raise ValueError(f'insufficient {fold.quarter}/{family}/{horizon}/{key}')
                limits = {'fit': window.stop_start, 'stop': window.score_start,
                          'inner_refit': window.score_start, 'score': window.end_exclusive}
                if any(labels.loc[rows[k], 'exit_date'].max() >= limit for k, limit in limits.items()):
                    raise AssertionError('label crosses a chronological boundary')
                features = FeatureMap(tuple(old['windows'][number]['selected_factors']))
                X = robust.transform(features, data)
                fit_y, bounds = clip_training_target(labels.loc[rows['fit'], 'target'], family)
                refit_y, _ = clip_training_target(labels.loc[rows['inner_refit'], 'target'], family, bounds)
                receipts.append(_json_safe({'family': family, 'horizon': horizon, 'window': number,
                    'selected_factors': features.factors, 'bounds': bounds,
                    'fit_sha256': robust.digest_frame(pd.concat([X.loc[rows['fit']], fit_y], axis=1)),
                    'rows': {k: len(v) for k, v in rows.items()},
                    'max_label_exit': {k: labels.loc[v, 'exit_date'].max() for k, v in rows.items()}}))
                end = window.end_exclusive - pd.Timedelta(days=3)
                infer_end = window.end_exclusive - pd.Timedelta(days=horizon + 2)
                dates = X.index.get_level_values('date')
                infer = X.index[(dates >= window.score_start) & (dates <= infer_end)]
                eval_panel = panel.slice(window.score_start, window.end_exclusive - pd.Timedelta(days=1))
                for identifier, _, params in candidate_bank(family, horizon):
                    started = time.monotonic()
                    tuned = fit_model('ridge', params, X.loc[rows['fit']], fit_y, config)
                    stop_prediction = pd.Series(tuned.predict(X.loc[rows['stop']]), index=rows['stop'])
                    calibration = calibrate(stop_prediction, labels.loc[rows['stop'], 'raw_return'])
                    calibrations.setdefault(identifier, []).append(calibration)
                    model = fit_model('ridge', params, X.loc[rows['inner_refit']], refit_y, config)
                    score = pd.Series(model.predict(X.loc[infer]), index=infer).unstack('instrument')
                    score = score.reindex_like(eval_panel.opens)
                    target, _ = execution_path(eval_panel, score, return_units(score, calibration),
                        [{'start': window.score_start, 'end': infer_end, 'horizon': horizon, 'stable': True}])
                    account = account_targets(eval_panel, target, signal_start=window.score_start,
                                              signal_end=end, net_only=True)['scenarios']['all_costs']
                    if account['status'] != 'complete' or not account['diagnostics']['liquidation_reached']:
                        raise ValueError('incomplete candidate accounting')
                    if account['ledger'].index[-1] >= window.end_exclusive:
                        raise AssertionError('scoring ledger crosses selection boundary')
                    metrics = summarize_returns(account['ledger']['return'], periods_per_year=365)
                    pred = pd.Series(model.predict(X.loc[rows['score']]), index=rows['score'])
                    ic = robust.feature_ic(pred.to_frame('prediction'), labels.loc[rows['score'], 'raw_return'])
                    if not np.isfinite([metrics['sharpe'], ic.prediction.mean()]).all():
                        raise ValueError('nonfinite candidate evidence')
                    record = _json_safe({'candidate_id': identifier, 'family': family, 'horizon': horizon,
                        'window': number, 'net_sharpe': metrics['sharpe'], 'net_return': metrics['total_return'],
                        'max_drawdown': metrics['max_drawdown'], 'mean_rank_ic': float(ic.prediction.mean()),
                        'calibration': calibration, 'score_start': window.score_start,
                        'score_end_exclusive': window.end_exclusive, 'ledger_end': account['ledger'].index[-1]})
                    records.append(record)
                    print(f'{fold.quarter}/{identifier}/w{number} IC={record["mean_rank_ic"]:.3f} '
                          f'SR={metrics["sharpe"]:.2f} {time.monotonic()-started:.1f}s', flush=True)
    final = {}
    features = FeatureMap(tuple(old['selected_factors']))
    stop = min(fold.prediction_end, pd.Timestamp(prediction_end)) if prediction_end is not None else fold.prediction_end
    predict_X = robust.transform(features, frame.loc[fold.retrain_at:stop])
    for family in FAMILIES:
        for horizon in HORIZONS:
            labels = label_sets[family, horizon]
            mature = data.index[labels.target.notna().to_numpy() & labels.exit_date.lt(fold.retrain_at).to_numpy()]
            X = robust.transform(features, data.loc[mature])
            y, bounds = clip_training_target(labels.loc[mature, 'target'], family)
            digest = robust.digest_frame(pd.concat([X, y], axis=1))
            for identifier, _, params in candidate_bank(family, horizon):
                calibration = {k: float(np.median([d[k] for d in calibrations[identifier]])) for k in ('slope', 'cap')}
                model = fit_model('ridge', params, X, y, Config(holding_days=horizon))
                predictions = pd.Series(model.predict(predict_X), index=predict_X.index, name='factor').reset_index()
                score = predictions.pivot(index='date', columns='instrument', values='factor')
                forecasts = return_units(score, calibration)
                receipt = _json_safe({'quarter': fold.quarter, 'candidate_id': identifier, 'family': family,
                    'horizon': horizon, 'params': params, 'calibration': calibration,
                    'selected_factors': features.factors, 'bounds': bounds, 'training_sha256': digest,
                    'max_label_exit': labels.loc[mature, 'exit_date'].max(), 'outer_rows': len(mature),
                    'knowledge_end': fold.retrain_at - pd.Timedelta(days=1), 'effective_date': fold.retrain_at + pd.Timedelta(days=1)})
                if directory is not None:
                    dest = Path(directory) / 'models' / fold.quarter / identifier
                    coverage = predictions.groupby('date').size().rename('predicted').to_frame()
                    save_quarter(dest, model, pd.DataFrame([r for r in records if r['candidate_id'] == identifier]),
                                 receipt, predictions, coverage.reset_index())
                    np.testing.assert_allclose(model.predict(predict_X), load_model(dest).predict(predict_X), rtol=0, atol=1e-12)
                final[identifier] = {'receipt': receipt, 'score': score, 'forecast': forecasts,
                                     'predictions': predictions}
    choices = {}
    selections = [('original', 'rank', 1), ('target', 'magnitude', None), ('rank_horizon', 'rank', None)]
    selections += [(f'{f}_h{h}', f, h) for f in FAMILIES for h in HORIZONS if not (f == 'rank' and h == 1)]
    for mode, family, horizon in selections:
        winner, table, stable = choose(records, family, horizon)
        choices[mode] = {'winner': winner, 'stable': stable, 'candidates': table,
                         'horizon': final[winner]['receipt']['horizon']}
    expected_id = f'rank_h1_{old["winner"]}'
    if choices['original']['winner'] != expected_id:
        raise AssertionError('one-day ranking winner failed to reproduce inherited control')
    return {'final': final, 'records': pd.DataFrame(records), 'windows': receipts, 'choices': choices}


def build_paths(panel, folds, *, funding=None):
    scores = {m: pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
              for m in LABELS if m not in ('equal', 'expanding', 'seven_rankic')}
    forecasts = {m: s.copy() for m, s in scores.items()}
    specs = {m: [] for m in scores}
    for quarter, result in folds.items():
        for mode, choice in result['choices'].items():
            chosen = result['final'][choice['winner']]
            modes = [mode]
            if mode in ('original', 'target', 'rank_horizon'):
                modes += [{'original': 'execution', 'target': 'combined',
                           'rank_horizon': 'rank_horizon_execution'}[mode]]
            for name in modes:
                score = chosen['score']
                scores[name].loc[score.index, score.columns] = score
                forecasts[name].loc[score.index, score.columns] = chosen['forecast']
                specs[name].append({'start': score.index.min(), 'end': score.index.max(),
                    'horizon': choice['horizon'], 'stable': choice['stable'], 'quarter': quarter})
    targets, policies = {}, []
    funding = known_funding(panel) if funding is None else funding
    for mode in scores:
        targets[mode], decisions = execution_path(panel, scores[mode], forecasts[mode], specs[mode],
            gated=mode in ('execution', 'combined', 'rank_horizon_execution'), funding=funding)
        policies.append(decisions.assign(mode=mode))
    return scores, targets, pd.concat(policies, ignore_index=True)


def load_inputs(parent, out):
    experiment = json.loads((parent / 'experiment.json').read_text())
    if json.loads((parent / 'audit.json').read_text())['status'] != 'passed':
        raise ValueError('robust parent audit did not pass')
    panel, frame, original, hashes, code = robust.load_inputs(Path(experiment['parent']), out)
    manifest = json.loads((parent / 'manifest.json').read_text())['artifact_hashes']
    needed = [parent / 'experiment.json', parent / 'audit.json', parent / 'manifest.json']
    needed += list((parent / 'combined_sharpe').glob('202*Q*/audit.json'))
    for old in CONTROLS.values():
        needed += [parent / old / 'scores.parquet', parent / old / 'targets.parquet']
        needed += [parent / old / scenario / 'ledger.parquet' for scenario in ('gross', 'trading_net', 'all_costs')]
    for path in needed:
        key = str(path.relative_to(parent))
        digest = file_hash(path)
        if key in manifest and digest != manifest[key]:
            raise ValueError(f'inherited artifact changed: {path}')
        hashes[str(path)] = digest
    return panel, frame, original, hashes, code


def audit(parent, out, panel, frame, windows, fits, targets, accounts):
    checks, ledger_checks = [], []
    for quarter, cutoff in [('2025Q2', '2025-04-15'), ('2026Q3', '2026-07-15')]:
        cut = pd.Timestamp(cutoff)
        short = panel.slice('2024-01-01', cut)
        fold = paired.execution_fold(next(w for w in windows if str(pd.Timestamp(w['effective_date']).to_period('Q')) == quarter))
        replay = fit_fold(short, frame.loc[:cut], fold, parent, prediction_end=cut)
        full = fits[quarter]
        assert replay['windows'] == full['windows']
        pd.testing.assert_frame_equal(replay['records'], full['records'], check_exact=True)
        for mode, selection in replay['choices'].items():
            assert selection['winner'] == full['choices'][mode]['winner']
            assert selection['stable'] == full['choices'][mode]['stable']
            pd.testing.assert_frame_equal(selection['candidates'], full['choices'][mode]['candidates'], check_exact=True)
        for identifier, result in replay['final'].items():
            assert result['receipt'] == full['final'][identifier]['receipt']
            # Unstacking a full quarter can add all-NaN prefix columns for
            # instruments first eligible after the cutoff. Keep them missing.
            old = full['final'][identifier]['score'].loc[:cut].reindex(columns=panel.opens.columns)
            fresh = result['score'].reindex(columns=panel.opens.columns)
            diff = float(np.nanmax(np.abs(old - fresh)))
            pd.testing.assert_frame_equal(old, fresh, atol=1e-12, rtol=0, check_freq=False)
            pd.testing.assert_frame_equal(old.rank(axis=1), fresh.rank(axis=1), check_exact=True, check_freq=False)
            checks.append({'quarter': quarter, 'cutoff': cutoff, 'candidate': identifier, 'prediction_max_abs_diff': diff})
        _, replay_targets, _ = build_paths(short, {quarter: replay})
        for mode, target in replay_targets.items():
            pd.testing.assert_frame_equal(targets[mode].loc[fold.retrain_at:cut], target.loc[fold.retrain_at:cut],
                                          check_exact=True, check_freq=False)
        short_test = panel.slice('2024-12-31', cut)
        for mode in replay_targets:
            prefix = targets[mode].reindex_like(short_test.opens).copy()
            prefix.loc[fold.retrain_at:cut] = replay_targets[mode].loc[fold.retrain_at:cut]
            partial = run_target_backtest(prefix, short_test.opens, short_test.events, short_test.quality,
                short_test.profile, signal_start='2024-12-31', signal_end='2026-09-30',
                settlement_prices=short_test.settlements, scenario_names=('all_costs',))
            ledger = partial['scenarios']['all_costs']['ledger'].loc[:cut - pd.Timedelta(days=1)]
            pd.testing.assert_frame_equal(accounts[mode]['scenarios']['all_costs']['ledger'].loc[ledger.index],
                                          ledger, check_exact=True, check_freq=False)
            ledger_checks.append({'quarter': quarter, 'cutoff': cutoff, 'mode': mode, 'ledger_max_abs_diff': 0.})
    scan = static_scan([Path(__file__)])
    if scan['findings']:
        raise ValueError(f'static scan failed {scan}')
    return {'status': 'passed', 'cutoff_predictions': checks, 'cutoff_targets_max_abs_diff': 0.,
        'cutoff_ledger_prefixes': ledger_checks, 'static': scan, 'native_models_reloaded': 96,
        'fresh_audit_window_evaluations': 72, 'fresh_audit_outer_refits': 24,
        'raw_factors_recomputed': False, 'raw_factor_audit_reused': str(parent / 'audit.json')}


def run(parent, out):
    parent, out = Path(parent).resolve(), Path(out).resolve()
    if not (out / 'PLAN.md').is_file() or (out / 'state.json').exists():
        raise ValueError('use a fresh preregistered output directory')
    panel, frame, original, hashes, code = load_inputs(parent, out)
    limitation = ('DEVELOPMENT_DIAGNOSTIC：2026已查看。原方案/改目标/改交易层/两者结合事前固定。'
        '沿用历史fit-only特征名单、Ridge和共同币池，标签/持有期限及门控有限对照。'
        '手续费5bp/滑点10bp每边、实际资金费、次日开盘；2026-10-02开盘清仓，365日年化。'
        'h>1及跳过换仓时实际敞口会漂移，目标限额与实际敞口分别报告。'
        '未来收益只用于成熟训练标签/评估；资金费估计只用过去30天。'
        '原H5缺失，复用原始因子快照及父审计；无盘口冲击/保证金/强平模拟。')
    write_json(out / 'experiment.json', _json_safe({'classification': 'DEVELOPMENT_DIAGNOSTIC',
        'strict_strategy_oos': False, 'primary': 'combined', 'parent': str(parent),
        'source_run': json.loads((parent / 'experiment.json').read_text())['source_run'],
        'bank': candidate_bank(), 'input_hashes': hashes, 'source_hashes': code,
        'versions': _package_versions(), 'limitation': limitation}))
    # Snapshot before any fit; immutable per-candidate native directories.
    (out / 'runner_source.py').write_text(Path(__file__).read_text())
    windows = quarterly_windows(SearchConfig(**original['search']), 'expanding')
    fits, decisions, candidates = {}, [], []
    for window in windows:
        fold = paired.execution_fold(window)
        write_json(out / 'state.json', {'status': 'training', 'quarter': fold.quarter})
        fits[fold.quarter] = result = fit_fold(panel, frame, fold, parent, out)
        candidates.append(result['records'].assign(quarter=fold.quarter))
        for mode, choice in result['choices'].items():
            receipt = result['final'][choice['winner']]['receipt']
            decisions.append({'quarter': fold.quarter, 'mode': mode, 'winner': choice['winner'],
                'horizon': choice['horizon'], 'stable': choice['stable'], 'calibration_slope': receipt['calibration']['slope'],
                'calibration_cap': receipt['calibration']['cap'], 'features': len(receipt['selected_factors'])})
        pd.concat(candidates, ignore_index=True).to_csv(out / 'candidate_diagnostics.csv', index=False)
        pd.DataFrame(decisions).to_csv(out / 'quarter_decisions.csv', index=False)
    scores, targets, policies = build_paths(panel, fits)
    policies.to_csv(out / 'policy_decisions.csv', index=False)
    accounts = {}
    test = panel.slice('2024-12-31', '2026-10-02')
    for mode in LABELS:
        if mode in ('equal', 'expanding', 'seven_rankic'):
            scores[mode] = pd.read_parquet(parent / mode / 'scores.parquet')
            targets[mode] = pd.read_parquet(parent / mode / 'targets.parquet')
        target = targets[mode].reindex_like(test.opens)
        accounts[mode] = account_targets(test, target, signal_start='2024-12-31', signal_end='2026-09-30')
        if mode in CONTROLS:
            old = CONTROLS[mode]
            pd.testing.assert_frame_equal(scores[mode].reindex_like(pd.read_parquet(parent / old / 'scores.parquet')),
                pd.read_parquet(parent / old / 'scores.parquet'), atol=1e-12, rtol=0, check_freq=False)
            for scenario, account in accounts[mode]['scenarios'].items():
                pd.testing.assert_frame_equal(account['ledger'], pd.read_parquet(parent / old / scenario / 'ledger.parquet'),
                                              check_exact=True, check_freq=False)
        dest = out / mode
        dest.mkdir(exist_ok=True)
        scores[mode].to_parquet(dest / 'scores.parquet')
        target.to_parquet(dest / 'targets.parquet')
        for scenario, account in accounts[mode]['scenarios'].items():
            if account['status'] != 'complete' or not account['diagnostics']['liquidation_reached']:
                raise ValueError(f'incomplete final account {mode}/{scenario}')
            sub = dest / scenario
            sub.mkdir(exist_ok=True)
            for table in TABLES:
                account[table].to_parquet(sub / f'{table}.parquet')
            write_json(sub / 'diagnostics.json', _json_safe(account['diagnostics']))
    paired.LABELS.update(LABELS)
    paired.LIMITATION = limitation
    paired.summarize(accounts, scores, panel, out, decisions)
    write_json(out / 'state.json', {'status': 'auditing'})
    checked = audit(parent, out, panel, frame, windows, fits, targets, accounts)
    for path, digest in {**hashes, **code}.items():
        if file_hash(path) != digest:
            raise ValueError(f'input or source changed during experiment: {path}')
    checked['controls_exact'] = {mode: {'gross': 0., 'trading_net': 0., 'all_costs': 0.} for mode in CONTROLS}
    write_json(out / 'audit.json', _json_safe(checked))
    write_json(out / 'state.json', {'status': 'complete', 'quarters': 8, 'candidate_evaluations': 288,
        'inner_refits': 288, 'outer_refits': 96, 'cost_accounts': 42, 'audit_status': 'passed'})
    print('COMPLETE', out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.parent, args.output)


if __name__ == '__main__':
    main()
