"""E4 entry/exit pair diagnostics for the Route-A experiment.

Answers the only question that separates "the ranking looks better" from
"the account actually swapped into coins that did better": on every rebalance
date, compare the h-day return of the names an arm bought against the names it
sold, and charge the extra turnover to the result.

Returns are measured from the execution open ``t+1`` to ``t+1+h``, i.e. exactly
the holding period the label was built on.  No compounding, no exposure
adjustment: this is a diagnostic on selection, not a second backtest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .residual_targets import forward_returns

COST_RATE = 0.0005 + 0.001  # fee + slippage per side


def rebalance_signals(h3, signal_start, signal_end):
    """Signal dates whose next open is a scheduled h=3 execution day."""
    anchor = pd.Timestamp(h3.profile.anchor_date)
    dates = pd.DatetimeIndex(h3.opens.index)
    signals = []
    for day in dates:
        if day < pd.Timestamp(signal_start) or day > pd.Timestamp(signal_end):
            continue
        execution = day + pd.Timedelta(days=1)
        if execution not in dates:
            continue
        if (execution - anchor).days % int(h3.profile.rebalance_days) != 0:
            continue
        signals.append(day)
    return signals


def leg_names(targets, signal, side):
    row = targets.loc[signal]
    if side > 0:
        return {name: float(value) for name, value in row.items() if np.isfinite(value) and value > 0}
    return {name: float(value) for name, value in row.items() if np.isfinite(value) and value < 0}


def compare_legs(arm_targets, base_targets, signals, fwd, side):
    added_returns, removed_returns, weights, rows = [], [], [], []
    for signal in signals:
        new = leg_names(arm_targets, signal, side)
        old = leg_names(base_targets, signal, side)
        added = set(new) - set(old)
        removed = set(old) - set(new)
        forward = fwd.loc[signal]
        added_values = [forward[name] for name in sorted(added) if np.isfinite(forward.get(name, np.nan))]
        removed_values = [forward[name] for name in sorted(removed) if np.isfinite(forward.get(name, np.nan))]
        if not added and not removed:
            rows.append({'signal': signal, 'changed': False})
            continue
        rows.append({'signal': signal, 'changed': True, 'added': len(added), 'removed': len(removed),
                     'added_return': float(np.mean(added_values)) if added_values else np.nan,
                     'removed_return': float(np.mean(removed_values)) if removed_values else np.nan,
                     'marginal': (float(np.mean(added_values)) - float(np.mean(removed_values)))
                     if added_values and removed_values else np.nan,
                     'changed_weight': float(sum(abs(new[n]) for n in added) + sum(abs(old[n]) for n in removed))})
        added_returns.append(np.mean(added_values) if added_values else np.nan)
        removed_returns.append(np.mean(removed_values) if removed_values else np.nan)
        weights.append(sum(abs(new[n]) for n in added) + sum(abs(old[n]) for n in removed))
    frame = pd.DataFrame(rows)
    changed = frame.loc[frame.changed] if len(frame) else frame
    marginals = changed.marginal.dropna() if len(changed) else pd.Series(dtype=float)
    return {
        'dates': len(signals),
        'changed_dates': int(len(changed)),
        'unchanged_dates': int(len(frame) - len(changed)),
        'added_names_per_date': float(changed.added.mean()) if len(changed) else 0.0,
        'removed_names_per_date': float(changed.removed.mean()) if len(changed) else 0.0,
        'added_return': float(np.nanmean(added_returns)) if added_returns else np.nan,
        'removed_return': float(np.nanmean(removed_returns)) if removed_returns else np.nan,
        'marginal': float(marginals.mean()) if len(marginals) else np.nan,
        'win_rate': float((marginals > 0).mean()) if len(marginals) else np.nan,
        'marginal_dates': int(len(marginals)),
        'incremental_cost': float(np.mean(weights) * 2 * COST_RATE) if weights else 0.0,
    }


def long_vs_pool(arm_targets, base_targets, signals, fwd, calendar_columns):
    """Long-leg h-day return, tradable-pool return, and the difference."""
    excess = []
    for signal in signals:
        forward = fwd.loc[signal]
        pool = forward.dropna()
        if pool.empty:
            continue
        long_returns = [forward[name] for name in leg_names(arm_targets, signal, +1)
                        if np.isfinite(forward.get(name, np.nan))]
        if not long_returns:
            continue
        excess.append({'signal': signal, 'long_return': float(np.mean(long_returns)),
                       'pool_return': float(pool.mean()),
                       'excess': float(np.mean(long_returns) - pool.mean())})
    frame = pd.DataFrame(excess)
    if frame.empty:
        return {'long_return': np.nan, 'pool_return': np.nan, 'excess': np.nan,
                'excess_days': 0, 'excess_positive': np.nan}
    return {'long_return': float(frame.long_return.mean()), 'pool_return': float(frame.pool_return.mean()),
            'excess': float(frame.excess.mean()), 'excess_days': int(len(frame)),
            'excess_positive': float((frame.excess > 0).mean())}


def pair_diagnostics(out, panel, h3, arms, accounts, horizon):
    fwd, _, _ = forward_returns(panel.opens, horizon)
    signals = rebalance_signals(h3, '2024-12-31', '2026-09-30')
    periods = {'2025': ('2025-01-01', '2025-12-31'), '2026': ('2026-01-01', '2026-10-02'),
               'full': ('2025-01-01', '2026-10-02')}
    rows = []
    for arm in arms:
        if arm == 'baseline_ctrl':
            continue
        for label, (start, end) in periods.items():
            part = [signal for signal in signals
                    if pd.Timestamp(start) <= signal <= pd.Timestamp(end)]
            long_side = compare_legs(arms[arm], arms['equal_h3'], part, fwd, +1)
            short_side = compare_legs(arms[arm], arms['equal_h3'], part, fwd, -1)
            pool = long_vs_pool(arms[arm], arms['equal_h3'], part, fwd, panel.opens.columns)
            ledger = accounts[arm]['scenarios']['all_costs']['ledger'].loc[start:end]
            base_ledger = accounts['equal_h3']['scenarios']['all_costs']['ledger'].loc[start:end]
            rows.append({
                'arm': arm, 'period': label, 'rebalance_dates': long_side['dates'],
                'long_changed_dates': long_side['changed_dates'],
                'long_unchanged_dates': long_side['unchanged_dates'],
                'long_added_per_date': long_side['added_names_per_date'],
                'long_removed_per_date': long_side['removed_names_per_date'],
                'long_added_return': long_side['added_return'],
                'long_removed_return': long_side['removed_return'],
                'long_marginal': long_side['marginal'],
                'long_win_rate': long_side['win_rate'],
                'long_marginal_dates': long_side['marginal_dates'],
                'long_incremental_cost': long_side['incremental_cost'],
                'long_marginal_net': long_side['marginal'] - long_side['incremental_cost']
                if np.isfinite(long_side['marginal']) else np.nan,
                'short_changed_dates': short_side['changed_dates'],
                'short_added_per_date': short_side['added_names_per_date'],
                'short_added_return': short_side['added_return'],
                'short_removed_return': short_side['removed_return'],
                'short_marginal': short_side['marginal'],
                'short_win_rate': short_side['win_rate'],
                'long_leg_h_return': pool['long_return'], 'pool_h_return': pool['pool_return'],
                'long_excess_vs_pool': pool['excess'], 'long_excess_days': pool['excess_days'],
                'long_excess_positive': pool['excess_positive'],
                'ledger_cost_pp': float((ledger.fee.sum() + ledger.slippage.sum()
                                         - base_ledger.fee.sum() - base_ledger.slippage.sum())),
                'ledger_funding_pp': float(ledger.funding_cashflow.sum() - base_ledger.funding_cashflow.sum()),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'pair_diagnostics.csv', index=False)
    return frame
