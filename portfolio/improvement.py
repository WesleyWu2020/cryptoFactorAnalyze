"""Finite offline controls for incremental selection and short-side risk.

See the frozen experiment PLAN.md. All target features use <= signal day;
all selection uses completed training ledgers. No production configuration.
"""
from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import math
import time

import numpy as np
import pandas as pd

from factor_common.metrics import summarize_returns
from portfolio.risk.squeeze_stop import compute_squeeze_flags
from portfolio.walkforward import account_targets, candidate_weights
from portfolio.walkforward_data import build_targets


def short_features(klines, common):
    """Compute backward-looking features with the full pre-training warmup."""
    bars = klines.copy()
    bars['date'] = pd.to_datetime(bars.date).dt.normalize()
    bars['instrument'] = bars.symbol
    valid = (bars.open > 0) & (bars.close > 0) & (bars.volume > 0) & (bars.quote_volume > 0)
    bars['close'] = bars.close.where(valid)
    bars['volume'] = bars.volume.where(valid)
    close = bars.pivot(index='date', columns='instrument', values='close').sort_index()
    daily = close.pct_change(fill_method=None)
    sigma = daily.rolling(20, min_periods=20).std(ddof=1)
    momentum = close.pct_change(5, fill_method=None)
    flags = compute_squeeze_flags(bars[['date', 'instrument', 'close', 'volume']])
    flag = flags.pivot(index='date', columns='instrument', values='squeeze_flag').sort_index()
    recent = flag.astype(float).rolling(3, min_periods=1).max().eq(1)
    sigma = sigma.reindex(index=common.index, columns=common.columns)
    median = sigma.where(common & sigma.gt(0)).median(axis=1)
    scale = sigma.rdiv(median, axis=0).clip(upper=1).where(sigma.gt(0), 0).fillna(0)
    momentum = momentum.reindex_like(common)
    recent = recent.reindex_like(common).fillna(False)
    blocked = momentum.gt(sigma * (2 * np.sqrt(5))) | recent | sigma.isna() | sigma.le(0)
    return {'scale': scale, 'blocked': blocked, 'sigma': sigma, 'momentum': momentum}


def common_universe(panel):
    common = pd.DataFrame(True, index=panel.opens.index, columns=panel.opens.columns)
    for frame in panel.standardized.values():
        common &= frame.notna()
    return common


def short_risk_targets(targets, features, cap=.03):
    """Reduce shorts, then reduce longs to the same remaining dollar budget."""
    short = -targets.clip(upper=0)
    scale = features['scale'].reindex_like(targets).fillna(0)
    blocked = features['blocked'].reindex_like(targets).fillna(True)
    short = (short * scale).where(~blocked, 0).clip(upper=cap)
    long = targets.clip(lower=0).clip(upper=cap)
    budget = pd.concat([short.sum(axis=1), long.sum(axis=1)], axis=1).min(axis=1)
    short = short.mul(budget.div(short.sum(axis=1).replace(0, np.nan)).fillna(0), axis=0)
    long = long.mul(budget.div(long.sum(axis=1).replace(0, np.nan)).fillna(0), axis=0)
    return (long - short).fillna(0)


def matched_gross_targets(base, risk):
    ratio = risk.abs().sum(axis=1).div(base.abs().sum(axis=1).replace(0, np.nan)).fillna(0)
    if (ratio > 1 + 1e-12).any():
        raise ValueError('risk target may only reduce base gross')
    return base.mul(ratio, axis=0)


def strategy_targets(panel, weights, groups, features=None):
    local = replace(panel, profile=replace(panel.profile, n_groups=groups))
    targets, diagnostics, risk = build_targets(local, weights)
    if features is not None:
        targets = short_risk_targets(targets, features)
    return targets, diagnostics, risk


def quarterly_metrics(ledger):
    rows = []
    for quarter, part in ledger.groupby(ledger.index.to_period('Q')):
        if len(part) >= 60:
            rows.append({'quarter': str(quarter), **summarize_returns(part['return'], periods_per_year=365)})
    return rows


def robust_objective(quarters):
    sharpes = np.array([r['sharpe'] for r in quarters if r['sharpe'] is not None], dtype=float)
    if len(sharpes) < 2 or not np.isfinite(sharpes).all():
        return None
    return float(np.median(sharpes) - .5 * sharpes.std(ddof=0))


def choose_increment(rows, names):
    """At most one removal; complete all-cost training and quarter stability."""
    baseline = rows[0]
    baseline_quarters = {r['quarter']: r for r in baseline['quarters']}
    eligible = []
    for row in rows[1:]:
        reasons = []
        quarters = {r['quarter']: r for r in row['quarters']}
        common = sorted(set(quarters) & set(baseline_quarters))
        improvements = sum(quarters[q]['total_return'] > baseline_quarters[q]['total_return'] for q in common)
        if row['status'] != 'complete' or row['metrics']['n_periods'] < 180:
            reasons.append('incomplete_or_short')
        sr, base_sr = row['metrics']['sharpe'], baseline['metrics']['sharpe']
        if sr is None or base_sr is None or sr < base_sr + .10:
            reasons.append('sharpe_increment_below_0.10')
        if row['metrics']['total_return'] < baseline['metrics']['total_return']:
            reasons.append('total_net_return_worse')
        if len(common) < 2 or improvements < math.ceil(2 * len(common) / 3):
            reasons.append('quarter_stability_failed')
        row['selection_eligible'] = not reasons
        row['selection_reasons'] = reasons
        row['positive_increment_quarters'] = improvements
        row['evaluated_quarters'] = len(common)
        if not reasons:
            eligible.append(row)
    selected = max(eligible, key=lambda r: (r['metrics']['sharpe'], -r['candidate'])) if eligible else baseline
    return {'removed': selected.get('removed'), 'weights': dict(zip(names, selected['weights'])),
            'selected_candidate': selected['candidate'], 'training_sharpe': selected['metrics']['sharpe'],
            'fallback_all_factors': not bool(eligible), 'candidates': rows}


_TRAINING = None


def _init_training(panel, features, window):
    global _TRAINING
    _TRAINING = (panel, features, window)


def _evaluate_training(job):
    started = time.monotonic()
    panel, features, window = _TRAINING
    vector = np.asarray(job['weights'], dtype=float)
    weights = pd.DataFrame(np.tile(vector, (len(panel.opens), 1)), index=panel.opens.index, columns=panel.names)
    target, diagnostics, _ = strategy_targets(panel, weights, job['groups'], features if job['risk'] else None)
    account = account_targets(panel, target, signal_start=window['train_start'],
                              signal_end=window['train_signal_end'], net_only=True)['scenarios']['all_costs']
    ledger = account['ledger']
    quarters = quarterly_metrics(ledger)
    return {**job, 'status': account['status'], 'metrics': summarize_returns(ledger['return'], periods_per_year=365),
            'quarters': quarters, 'robust_objective': robust_objective(quarters),
            'valid_signal_days': int(diagnostics.valid_signal.sum()),
            'halt_reason': account['diagnostics']['halt_reason'], 'seconds': time.monotonic() - started}


def evaluate_training(panel, features, window, jobs, workers):
    training = panel.slice(window['train_start'], window['train_ledger_end'])
    if training.opens.index[-1] != pd.Timestamp(window['train_ledger_end']):
        raise ValueError('missing completed training cutoff')
    bounded = {k: v.loc[window['train_start']:window['train_ledger_end']] for k, v in features.items()}
    if workers == 1:
        _init_training(training, bounded, window)
        results = map(_evaluate_training, jobs)
        rows = []
        for row in results:
            rows.append(row)
            print(f"  {row['kind']} {row['candidate']}: {row['status']}, SR={row['metrics']['sharpe']}, {row['seconds']:.1f}s", flush=True)
        return rows
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_init_training, initargs=(training, bounded, window)) as pool:
        rows = []
        for row in pool.map(_evaluate_training, jobs):
            rows.append(row)
            print(f"  {row['kind']} {row['candidate']}: {row['status']}, SR={row['metrics']['sharpe']}, {row['seconds']:.1f}s", flush=True)
        return rows


def selection_jobs(names):
    jobs = [{'candidate': 0, 'kind': 'selection', 'removed': None, 'weights': [1/len(names)]*len(names), 'groups': 5, 'risk': False}]
    for i, name in enumerate(names):
        vector = np.full(len(names), 1/(len(names)-1))
        vector[i] = 0
        jobs.append({'candidate': i+1, 'kind': 'selection', 'removed': name, 'weights': vector.tolist(), 'groups': 5, 'risk': False})
    return jobs


def allocation_jobs(names, selected, window, config):
    active = [i for i, name in enumerate(names) if selected['weights'][name] > 0]
    seed = config.seed + int(pd.Timestamp(window['effective_date']).strftime('%Y%m%d'))
    raw = candidate_weights(len(active), config, seed=seed)
    shrunk = .5 * raw + .5 / len(active)
    jobs, references = [], {'maxsharpe': [], 'robust': []}
    for kind, vectors in [('maxsharpe', raw), ('robust', shrunk)]:
        for vector in vectors:
            full = np.zeros(len(names))
            full[active] = vector
            match = next((r['candidate'] for r in jobs if np.allclose(full, r['weights'], rtol=0, atol=1e-12)), None)
            if match is None:
                match = len(jobs)
                jobs.append({'candidate': match, 'kind': 'allocation', 'weights': full.tolist(), 'groups': 5, 'risk': True})
            references[kind].append(match)
    return jobs, references


def choose_allocation(rows, references, kind, names):
    lookup = {row['candidate']: row for row in rows}
    key = 'robust_objective' if kind == 'robust' else 'sharpe'
    candidates = [lookup[i] for i in references[kind]]
    def score(row):
        return row[key] if kind == 'robust' else row['metrics'][key]
    eligible = [r for r in candidates if r['status'] == 'complete' and r['metrics']['n_periods'] >= 180
                and score(r) is not None and np.isfinite(score(r))]
    best = max(eligible, key=lambda r: (score(r), -r['candidate'])) if eligible else candidates[0]
    return {'weights': dict(zip(names, best['weights'])), 'selected_candidate': best['candidate'],
            'objective': score(best), 'training_sharpe': best['metrics']['sharpe'], 'fallback_equal': not bool(eligible)}
