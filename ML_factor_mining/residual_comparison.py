"""Route-A experiment: within-group pairwise ranking vs seven-factor baselines.

Everything is driven from the frozen 2024-2026 daily panel.  Six arms share one
h=3 rebalance calendar, one tradable universe, one set of position limits and
one cost ledger:

``equal_h3``      seven-factor equal weight, re-sampled on the h=3 calendar
``expanding_h3``  seven-factor quarterly Expanding weights, same calendar
``ridge_pool``    plain Ridge on the raw h=3 forward return, same pool mapping
``ridge_full``    the same Ridge scores mapped by the classic full cross-section
``route_a``       within-baseline-group pairwise ranking, same pool mapping
``baseline_ctrl`` pool mapping fed the baseline score itself (must equal ``equal_h3``)

``ridge_pool`` and ``route_a`` share features, calendar, tradable pool, position
limits and costs; they differ only in the learning target and the loss.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from factor_common.grouping import assign_groups
from factor_common.metrics import summarize_returns
from portfolio.fixed_artifacts import TABLES
from portfolio.improvement import common_universe
from portfolio.main_improvement import price_attribution
from portfolio.main_walkforward import file_hash, read_panel
from portfolio.portfolio_builder.composite import weighted_composite_score
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from portfolio.walkforward_data import build_targets as build_composite_targets

from . import comparison as paired
from .artifacts import _json_safe, _package_versions, write_json
from .config import Config
from .models import fit_model, load_model, save_model
from .residual_targets import (
    build_pairs, fit_pairwise, forward_returns, group_labels, load_pairwise_model,
    map_pool_targets, save_pairwise_model, score_pairwise, within_group_ic,
)
from .robust_comparison import temporal_masks, validation_windows
from .validation import static_scan

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / 'reports/portfolio/quarterly_sharpe_oos_20260701_20261002/inputs/panel'
WEIGHTS = ROOT / 'reports/portfolio/quarterly_sharpe_oos_20260701_20261002/expanding/weights.parquet'
GLOBAL_START = pd.Timestamp('2024-01-01')
HORIZON = 3
N_GROUPS = 5
PAIRWISE = (('pw_a100', 0.01), ('pw_a1000', 0.001))
RIDGE = (('ridge_a1e4', 0.0001), ('ridge_a1e2', 0.01))
ARMS = ('equal_h3', 'expanding_h3', 'ridge_pool', 'ridge_full', 'route_a', 'baseline_ctrl')
LABELS = {
    'equal_h3': '七因子等权（h=3同频）',
    'expanding_h3': '七因子Expanding（h=3同频）',
    'ridge_pool': '普通Ridge（同池映射）',
    'ridge_full': '普通Ridge（全截面映射）',
    'route_a': '路线A 组内成对排序',
    'baseline_ctrl': '基线分数同池映射（一致性对照）',
}
PERIODS = {'2025': ('2025-01-01', '2025-12-31'), '2026': ('2026-01-01', '2026-10-02'),
           'full': ('2025-01-01', '2026-10-02')}
LIMITATION = (
    'DEVELOPMENT_DIAGNOSTIC：2025/2026 均已反复查看，不是未见样本外。'
    '六条臂共用冻结的 2024-2026 日频面板、h=3 调仓日历（锚点2024-01-01）、五分组、'
    '总名义敞口50%、单币5%、次日open执行、单边手续费5bp、单边滑点10bp、实际资金费；'
    '2026-10-02开盘清仓并保留终止成本，365天年化、无风险利率0。'
    'ridge_pool 与 route_a 只差标签与损失；ridge_full 额外换了组合映射，仅作参考臂。'
    '不含盘口冲击、保证金与强平建模；2026Q4 只覆盖到面板末端。'
)


def model_config():
    return Config(holding_days=HORIZON, target_type='raw_return')


def baseline_scores(panel):
    """Equal-weight and quarterly-Expanding composite scores, point-in-time."""
    names = panel.names
    equal = pd.DataFrame(1.0 / len(names), index=panel.opens.index, columns=names)
    equal_score = weighted_composite_score(panel.standardized, equal)
    weights = pd.read_parquet(WEIGHTS)
    weights = weights.reindex(index=panel.opens.index, columns=names).ffill().fillna(1.0 / len(names))
    expanding_score = weighted_composite_score(panel.standardized, weights)
    return {'equal': equal_score, 'expanding': expanding_score}, weights


def date_mask(index, start, end_exclusive, holding_days=HORIZON):
    """Signal dates whose full holding period matures before ``end_exclusive``."""
    dates = index if isinstance(index, pd.DatetimeIndex) else pd.DatetimeIndex(index)
    exits = dates + pd.Timedelta(days=holding_days + 1)
    return ((dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end_exclusive))
            & (exits < pd.Timestamp(end_exclusive)))


def subset(frame, dates):
    dates = dates if isinstance(dates, pd.DatetimeIndex) else pd.DatetimeIndex(dates)
    return frame.loc[frame.index.get_level_values('date').isin(dates)]


def evaluate_candidate(panel, window, score, label_score, label_groups):
    """Primary within-group IC plus the secondary net-Sharpe on the score window."""
    ic, cells = within_group_ic(score.reindex(columns=label_score.columns), label_score, label_groups)
    eval_panel = panel.slice(window.score_start, window.end_exclusive - pd.Timedelta(days=1))
    target, _, _ = paired.score_targets(eval_panel, score)
    account = account_targets(eval_panel, target, signal_start=window.score_start,
                              signal_end=window.end_exclusive - pd.Timedelta(days=3),
                              net_only=True)['scenarios']['all_costs']
    if account['status'] != 'complete':
        raise ValueError('incomplete candidate account inside the selection window')
    metrics = summarize_returns(account['ledger']['return'], periods_per_year=365)
    return float(ic), int(cells), metrics


def fit_fold(panel, fold, directory=None, prediction_end=None):
    """Fit both families, select one candidate each, refit, and predict."""
    known = fold.retrain_at - pd.Timedelta(days=1)
    history = panel.slice(GLOBAL_START, known)
    frame, _ = paired.feature_panel(history)
    base = baseline_scores(history)[0]['equal'].reindex(columns=frame.index.get_level_values('instrument').unique())
    fwd, entry, exit_ = forward_returns(history.opens, HORIZON)
    fwd = fwd.reindex(index=base.index, columns=base.columns)
    labelled = group_labels(base, fwd, entry.reindex(base.index), exit_.reindex(base.index), N_GROUPS)
    labels, groups = labelled.labels, labelled.groups
    axis = pd.DatetimeIndex(frame.index.get_level_values('date').unique()).sort_values()

    records, screens, fitted = [], [], {}
    started = time.monotonic()
    for number, window in enumerate(validation_windows(fold, True)):
        fit_dates = axis[date_mask(axis, GLOBAL_START, window.stop_start)]
        stop_dates = axis[date_mask(axis, window.stop_start, window.score_start)]
        score_dates = axis[date_mask(axis, window.score_start, window.end_exclusive)]
        for key, dates, minimum in [('fit', fit_dates, 120), ('stop', stop_dates, 20),
                                    ('score', score_dates, 30)]:
            if len(dates) < minimum:
                raise ValueError(f'insufficient {fold.quarter}/window{number}/{key}: {len(dates)}')
        X_fit, X_score = subset(frame, fit_dates), subset(frame, score_dates)
        lab_fit, lab_score = labels.loc[fit_dates], labels.loc[score_dates]
        grp_fit, grp_score = groups.loc[fit_dates], groups.loc[score_dates]
        deltas, pair_targets, pair_stats = build_pairs(X_fit, lab_fit, grp_fit)
        screens.append(pair_stats.assign(window=number, phase='inner'))
        for identifier, C in PAIRWISE:
            model = fit_pairwise(deltas, pair_targets, C=C)
            score = score_pairwise(model, X_score).unstack('instrument')
            ic, cells, metrics = evaluate_candidate(panel, window, score, lab_score, grp_score)
            records.append({'candidate_id': identifier, 'family': 'pairwise', 'window': number,
                            'group_ic': ic, 'group_ic_cells': cells, 'mean_rank_ic': ic,
                            'net_sharpe': metrics['sharpe'], 'net_return': metrics['total_return'],
                            'pairs': int(len(pair_targets))})
            fitted[identifier] = {'family': 'pairwise', 'C': C}
        y_fit = fwd.loc[fit_dates].stack(future_stack=True)
        y_fit = y_fit[y_fit.index.isin(X_fit.index)].dropna()
        for identifier, alpha in RIDGE:
            model = fit_model('ridge', {'alpha': alpha}, X_fit.reindex(y_fit.index),
                              y_fit.to_numpy(), model_config())
            score = pd.Series(model.predict(X_score), index=X_score.index).unstack('instrument')
            ic, cells, metrics = evaluate_candidate(panel, window, score, lab_score, grp_score)
            records.append({'candidate_id': identifier, 'family': 'ridge', 'window': number,
                            'group_ic': ic, 'group_ic_cells': cells, 'mean_rank_ic': ic,
                            'net_sharpe': metrics['sharpe'], 'net_return': metrics['total_return'],
                            'pairs': int(len(y_fit))})
            fitted[identifier] = {'family': 'ridge', 'alpha': alpha}
        print(f'  {fold.quarter}/window{number}: pairs={len(pair_targets)} '
              f'dates={len(fit_dates)}/{len(stop_dates)}/{len(score_dates)}', flush=True)

    table = pd.DataFrame(records)
    chosen = {}
    for family in ('pairwise', 'ridge'):
        part = table.loc[table.family.eq(family) & np.isfinite(table.group_ic)]
        if part.empty:
            raise ValueError(f'no finite {family} candidate evidence')
        winner = part.sort_values(['group_ic', 'net_sharpe', 'candidate_id'],
                                  ascending=[False, False, True], kind='stable').iloc[0]
        chosen[family] = str(winner.candidate_id)
    print(f'  SELECT {fold.quarter}: pairwise={chosen["pairwise"]} ridge={chosen["ridge"]}', flush=True)

    mature = axis[date_mask(axis, GLOBAL_START, known)]
    X_mature = subset(frame, mature)
    lab_mature, grp_mature = labels.loc[mature], groups.loc[mature]
    deltas, pair_targets, pair_stats = build_pairs(X_mature, lab_mature, grp_mature)
    y_mature = fwd.loc[mature].stack(future_stack=True)
    y_mature = y_mature[y_mature.index.isin(X_mature.index)].dropna()
    stop = min(fold.prediction_end, pd.Timestamp(prediction_end)) if prediction_end is not None else fold.prediction_end
    predict_frame, _ = paired.feature_panel(panel.slice(fold.retrain_at, stop))
    predict_X = predict_frame.reindex(columns=frame.columns)

    final, models, reloaded = {}, {}, {}
    for family in ('pairwise', 'ridge'):
        identifier = chosen[family]
        if family == 'pairwise':
            model = fit_pairwise(deltas, pair_targets, C=fitted[identifier]['C'])
            score = score_pairwise(model, predict_X).unstack('instrument')
        else:
            model = fit_model('ridge', {'alpha': fitted[identifier]['alpha']},
                              X_mature.reindex(y_mature.index), y_mature.to_numpy(), model_config())
            score = pd.Series(model.predict(predict_X), index=predict_X.index).unstack('instrument')
        models[family] = model
        final[family] = score
    receipt = _json_safe({
        'quarter': fold.quarter, 'knowledge_end': known,
        'effective_date': fold.retrain_at + pd.Timedelta(days=1),
        'history_start': GLOBAL_START, 'winner': chosen, 'records': records,
        'mature_pairs': int(len(pair_targets)), 'mature_groups': int(len(pair_stats)),
        'mature_pair_dates': int(pair_stats.date.nunique()) if len(pair_stats) else 0,
        'label_diagnostics': labelled.diagnostics,
        'max_label_exit': mature.max() + pd.Timedelta(days=HORIZON + 1),
        'seconds': time.monotonic() - started,
    })
    if directory is not None:
        dest = Path(directory) / 'models' / fold.quarter
        dest.mkdir(parents=True, exist_ok=True)
        table.to_parquet(dest / 'candidates.parquet')
        pair_stats.to_parquet(dest / 'pairs.parquet')
        write_json(dest / 'audit.json', receipt)
        for family, score in final.items():
            stacked = score.stack(future_stack=True).rename('score').reset_index()
            stacked.to_parquet(dest / f'{family}_predictions.parquet')
        save_pairwise_model(models['pairwise'], frame.columns, dest / 'pairwise')
        save_model(models['ridge'], dest / 'ridge')
        # Reload from disk and prove the saved artefacts reproduce predictions.
        for family, loader in (('pairwise', load_pairwise_model), ('ridge', load_model)):
            restored = loader(dest / family)
            if family == 'pairwise':
                again = score_pairwise(restored, predict_X).unstack('instrument')
            else:
                again = pd.Series(restored.predict(predict_X), index=predict_X.index).unstack('instrument')
            difference = float(np.nanmax(np.abs(again.to_numpy() - final[family].to_numpy())))
            if difference > 1e-12:
                raise AssertionError(f'{fold.quarter}/{family} reload drift {difference}')
            reloaded[family] = difference
    return {'records': table, 'chosen': chosen, 'scores': final, 'receipt': receipt,
            'reload_max_abs_diff': reloaded}


def build_score_matrix(panel, fits, family):
    matrix = pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
    for result in fits.values():
        score = result['scores'][family]
        matrix.loc[score.index, score.columns] = score.values
    return matrix


def run(out, *, limit=None, smoke=False, force=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'state.json'
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        if previous.get('status') == 'complete' and not force:
            raise FileExistsError('use a fresh experiment directory; this run is complete')
        if previous.get('status') != 'complete':
            print(f'resuming an aborted run ({previous.get("status")})', flush=True)
    write_json(out / 'state.json', {'status': 'running'})
    strategy = load_strategy_config('daily_pipeline/configs/portfolio_composite_daily1.json')
    panel = read_panel(strategy, PANEL)
    h3 = replace(panel, profile=replace(panel.profile, rebalance_days=HORIZON))
    scores, expanding_weights = baseline_scores(panel)
    common = common_universe(panel)
    masked = {key: value.where(common) for key, value in scores.items()}
    equal_targets = paired.score_targets(h3, masked['equal'])[0]
    expanding_targets = build_composite_targets(h3, expanding_weights)[0]
    groups, _ = assign_groups(masked['equal'], N_GROUPS)

    metadata = pd.read_json(PANEL / 'metadata.json', typ='series')
    write_json(out / 'experiment.json', _json_safe({
        'classification': 'DEVELOPMENT_DIAGNOSTIC', 'strict_strategy_oos': False,
        'panel': str(PANEL), 'horizon': HORIZON, 'n_groups': N_GROUPS,
        'pairwise_bank': PAIRWISE, 'ridge_bank': RIDGE,
        'grouping_baseline': 'seven_factor_equal', 'strong_control': 'seven_factor_expanding',
        'input_hashes': {str(path.name): file_hash(path) for path in sorted(PANEL.glob('*'))},
        'panel_fingerprint': str(metadata['value_pipeline_fingerprint']),
        'versions': _package_versions(), 'limitation': LIMITATION,
    }))

    windows = quarterly_windows(SearchConfig(test_end='2026-10-02'), 'expanding')
    if limit:
        windows = windows[:limit]
    fits, decision_rows = {}, []
    for window in windows:
        fold = paired.execution_fold(window)
        write_json(out / 'state.json', {'status': 'training', 'quarter': fold.quarter})
        print(f'FIT {fold.quarter} knowledge={fold.retrain_at - pd.Timedelta(days=1)}', flush=True)
        result = fits[fold.quarter] = fit_fold(panel, fold, out)
        decision_rows.append({'quarter': fold.quarter, **result['chosen'],
                              'pairs': result['receipt']['mature_pairs'],
                              'pair_dates': result['receipt']['mature_pair_dates'],
                              'seconds': result['receipt']['seconds']})
        pd.DataFrame(decision_rows).to_csv(out / 'quarter_decisions.csv', index=False)

    route = build_score_matrix(panel, fits, 'pairwise')
    ridge = build_score_matrix(panel, fits, 'ridge')
    arms = {
        'equal_h3': equal_targets,
        'expanding_h3': expanding_targets,
        'baseline_ctrl': map_pool_targets(equal_targets, masked['equal'], None, groups),
        'route_a': map_pool_targets(equal_targets, masked['equal'], route.where(common), groups),
        'ridge_pool': map_pool_targets(equal_targets, masked['equal'], ridge.where(common), groups),
        'ridge_full': paired.score_targets(h3, ridge)[0],
    }
    pd.testing.assert_frame_equal(arms['baseline_ctrl'], arms['equal_h3'], check_exact=True)
    print('baseline control reproduces the h=3 equal-weight targets exactly', flush=True)

    score_matrix = {'equal_h3': masked['equal'], 'expanding_h3': masked['expanding'],
                    'baseline_ctrl': masked['equal'], 'route_a': route.where(common),
                    'ridge_pool': ridge.where(common), 'ridge_full': ridge.where(common)}
    return finish(out, panel, h3, arms, score_matrix, fits, decision_rows, smoke=smoke)


def finish(out, panel, h3, arms, score_matrix, fits, decisions, *, smoke=False):
    test = h3.slice('2024-12-31', '2026-10-02')
    accounts = {}
    for arm, target in arms.items():
        target = target.reindex_like(test.opens)
        accounts[arm] = account_targets(test, target, signal_start='2024-12-31',
                                        signal_end='2026-09-30')
        if accounts[arm]['status'] != 'complete':
            raise ValueError(f'incomplete account {arm}')
        dest = out / arm
        dest.mkdir(exist_ok=True)
        target.to_parquet(dest / 'targets.parquet')
        score_matrix[arm].reindex_like(test.opens).to_parquet(dest / 'scores.parquet')
        for scenario, account in accounts[arm]['scenarios'].items():
            sub = dest / scenario
            sub.mkdir(exist_ok=True)
            for table in TABLES:
                account[table].to_parquet(sub / f'{table}.parquet')
            write_json(sub / 'diagnostics.json', _json_safe(account['diagnostics']))

    summarize(out, h3, accounts, score_matrix, fits, decisions)
    write_json(out / 'state.json', {'status': 'auditing', 'quarters': len(fits), 'arms': list(arms)})
    if not smoke:
        audit_prefix(panel, h3, fits, arms, out)
        from .pair_diagnostics import pair_diagnostics
        pair_diagnostics(out, panel, h3, arms, accounts, HORIZON)
    write_json(out / 'state.json', {'status': 'complete', 'quarters': len(fits),
                                    'candidate_evaluations': len(fits) * (len(PAIRWISE) + len(RIDGE)) * 3,
                                    'arms': list(arms)})
    print(f'COMPLETE {out}', flush=True)
    return accounts


def audit_prefix(panel, h3, fits, arms, out, cutoffs=('2025-04-15', '2026-07-15')):
    """Physically truncate the panel and prove the frozen prefix is unchanged.

    Only the ML layer is recomputed: features, baseline groups, labels, model
    selection, refit, prediction and the mapped targets.  Raw factor values are
    not recomputed here; they are covered by the frozen panel file hashes.
    """
    windows = {str(pd.Timestamp(row['effective_date']).to_period('Q')): row
              for row in quarterly_windows(SearchConfig(test_end='2026-10-02'), 'expanding')}
    checks = []
    for cutoff in cutoffs:
        cut = pd.Timestamp(cutoff)
        quarter = str(cut.to_period('Q'))
        fold = paired.execution_fold(windows[quarter])
        short = panel.slice(GLOBAL_START, cut)
        replay = fit_fold(short, fold, prediction_end=cut)
        if replay['chosen'] != fits[quarter]['chosen']:
            raise AssertionError(f'cutoff {cutoff} changed candidate selection')
        for family, arm in (('pairwise', 'route_a'), ('ridge', 'ridge_pool')):
            full = fits[quarter]['scores'][family]
            fresh = replay['scores'][family]
            dates = fresh.index.intersection(full.index)
            left = full.loc[dates, fresh.columns]
            right = fresh.loc[dates, fresh.columns]
            difference = float(np.nanmax(np.abs(left.to_numpy() - right.to_numpy())))
            same_rank = left.rank(axis=1).equals(right.rank(axis=1))
            if difference > 1e-12 or not same_rank:
                raise AssertionError(f'cutoff {cutoff}/{family} prediction drifted: {difference}')
            checks.append({'cutoff': cutoff, 'quarter': quarter, 'family': family,
                           'dates': int(len(dates)), 'max_abs_diff': difference,
                           'rank_identical': bool(same_rank)})

        short_base = baseline_scores(short)[0]['equal']
        common = common_universe(short)
        masked = short_base.where(common)
        groups, _ = assign_groups(masked, N_GROUPS)
        equal_trunc = paired.score_targets(
            replace(short, profile=replace(short.profile, rebalance_days=HORIZON)), masked)[0]
        replayed = map_pool_targets(equal_trunc, masked, replay['scores']['pairwise'].where(common), groups)
        saved = arms['route_a'].loc[replayed.index]
        window = saved.index[saved.index >= fold.retrain_at]
        pd.testing.assert_frame_equal(saved.loc[window], replayed.loc[window], check_exact=True)
        checks.append({'cutoff': cutoff, 'quarter': quarter, 'targets': 'exact',
                       'dates': int(len(window))})
    scan = static_scan([Path(__file__).with_name('residual_targets.py'),
                        Path(__file__).with_name('pair_diagnostics.py')])
    expected_shifts = {'entry = clean.shift(-1)',
                       'return fwd, index.shift(-1), index.shift(-(holding_days + 1))'}
    label_shifts, unexpected = [], []
    for finding in scan['findings']:
        in_label_builder = (finding['pattern'] == 'negative_shift'
                            and Path(finding['path']).name == 'residual_targets.py'
                            and finding['text'].strip() in expected_shifts)
        (label_shifts if in_label_builder else unexpected).append(finding)
    if unexpected:
        raise AssertionError(f'unexpected static findings: {unexpected}')
    write_json(out / 'audit.json', _json_safe({
        'status': 'passed', 'checks': checks,
        'raw_factor_recomputed_this_run': False,
        'raw_factor_evidence': 'frozen panel metadata.json file hashes',
        'static': {'status': 'verified', 'label_shifts': label_shifts,
                   'note': 'the only negative shifts construct forward-return labels; '
                           'they never enter feature construction or prediction'},
    }))


def summarize(out, h3, accounts, score_matrix, fits, decisions):
    rows, quarter_rows, attribution, ic_rows = [], [], [], []
    for arm, account in accounts.items():
        scenario = account['scenarios']['all_costs']
        ledger = scenario['ledger']
        longs, shorts, _coins = price_attribution(h3, scenario)
        dollars = scenario['positions'] * scenario['valuation_prices']
        gross = dollars.abs().sum(axis=1) / (ledger.equity + ledger.fee + ledger.slippage)
        for period, (start, end) in PERIODS.items():
            part = ledger.loc[start:end]
            metrics = summarize_returns(part['return'], periods_per_year=365)
            before = part.equity.iloc[0] / (1 + part['return'].iloc[0])
            turnover = part.trade_notional / (part.equity + part.fee + part.slippage)
            rows.append({'arm': arm, 'label': LABELS[arm], 'period': period, **metrics,
                         'turnover': float(turnover.mean()),
                         'fee_pp': float(-part.fee.sum() / before * 100),
                         'slippage_pp': float(-part.slippage.sum() / before * 100),
                         'funding_pp': float(part.funding_cashflow.sum() / before * 100),
                         'long_pp': float(longs.loc[start:end].sum().sum() / before * 100),
                         'short_pp': float(shorts.loc[start:end].sum().sum() / before * 100),
                         'mean_actual_gross': float(gross.loc[start:end].mean()),
                         'cash_fraction': float(gross.loc[start:end].lt(1e-12).mean())})
            attribution.append({'arm': arm, 'period': period,
                                'long_pp': rows[-1]['long_pp'], 'short_pp': rows[-1]['short_pp'],
                                'funding_pp': rows[-1]['funding_pp'], 'fee_pp': rows[-1]['fee_pp'],
                                'slippage_pp': rows[-1]['slippage_pp'],
                                'net_pp': metrics['total_return'] * 100})
        for quarter, part in ledger.groupby(ledger.index.to_period('Q')):
            quarter_rows.append({'arm': arm, 'quarter': str(quarter),
                                 **summarize_returns(part['return'], periods_per_year=365)})
    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(attribution).to_csv(out / 'attribution.csv', index=False)
    pd.DataFrame(quarter_rows).to_csv(out / 'quarter_metrics.csv', index=False)

    for quarter, result in fits.items():
        for record in result['receipt']['records']:
            ic_rows.append({'quarter': quarter, **{k: record[k] for k in
                            ('candidate_id', 'family', 'window', 'group_ic',
                             'group_ic_cells', 'net_sharpe', 'net_return', 'pairs')}})
    pd.DataFrame(ic_rows).to_csv(out / 'candidate_selection.csv', index=False)
    curves = pd.DataFrame({arm: account['scenarios']['all_costs']['ledger'].equity
                           for arm, account in accounts.items()})
    curves.to_csv(out / 'net_equity.csv', index_label='date')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.output, limit=args.limit, smoke=args.smoke)


if __name__ == '__main__':
    main()
