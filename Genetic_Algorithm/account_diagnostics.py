"""Bounded JSON observations of existing raw accounts; never an admission gate."""
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps

import numpy as np
import pandas as pd

from factor_common.metrics import _ledger_summary, summarize_returns


_CURRENT = ContextVar('candidate_account_observations', default=None)
_LAST = ContextVar('last_window_account_observation', default=None)
MAX_ACCOUNT_SUMMARIES = 16


def summarize_account(raw, profile, end):
    """Fail closed for observations, without changing the caller's net gates."""
    output = {'schema_version': 1, 'status': 'UNAVAILABLE', 'scenarios': {},
              'scope': 'same continuous raw account; observation only'}
    try:
        if raw.get('status') != 'complete' or set(raw.get('scenarios', {})) != {'gross', 'trading_net', 'all_costs'}:
            raise ValueError('incomplete raw scenario set')
        axes = []
        for name in ('gross', 'trading_net', 'all_costs'):
            account = raw['scenarios'][name]
            ledger, diag, positions = account['ledger'], account['diagnostics'], account['positions']
            if (account['status'] != 'complete' or ledger.empty or not diag.get('liquidation_reached') or
                    diag.get('final_quantities') or pd.Timestamp(diag['liquidation_date']) > end or
                    (not positions.empty and (positions.iloc[-1] != 0).any())):
                raise ValueError(name + ': incomplete or unliquidated')
            if (not isinstance(ledger.index, pd.DatetimeIndex) or ledger.index.has_duplicates or
                    not ledger.index.is_monotonic_increasing or ledger.index[-1] > end or
                    not ledger.index.equals(pd.date_range(ledger.index[0], ledger.index[-1], freq='D'))):
                raise ValueError(name + ': discontinuous account dates')
            fields = ['price_pnl', 'fee', 'slippage', 'funding_cashflow', 'trade_notional']
            if not np.isfinite(ledger[['equity', 'return', *fields]].to_numpy()).all():
                raise ValueError(name + ': nonfinite cash flows or returns')
            previous = ledger.equity.shift(1, fill_value=profile.initial_equity)
            expected = ledger.price_pnl + ledger.funding_cashflow - ledger.fee - ledger.slippage
            residual = float((ledger.equity - previous - expected).abs().max())
            if residual > max(1e-8, profile.initial_equity * 1e-10):
                raise ValueError(name + ': cash flows do not reconcile')
            if not np.allclose(ledger['return'], ledger.equity / previous - 1, rtol=1e-10, atol=1e-12):
                raise ValueError(name + ': returns do not reconcile')
            metrics = _ledger_summary(ledger, periods_per_year=365)
            quarters = {str(q): summarize_returns(group['return'], periods_per_year=365)
                        for q, group in ledger.groupby(ledger.index.to_period('Q'))}
            output['scenarios'][name] = {'status': 'AVAILABLE', 'metrics': metrics, 'quarters': quarters,
                'dates': {'start': str(ledger.index[0].date()), 'end': str(ledger.index[-1].date()), 'days': len(ledger)},
                'cashflows': {'unit': 'account quote currency', 'initial_equity': profile.initial_equity,
                              'final_equity': float(ledger.equity.iloc[-1]),
                              **{k: float(ledger[k].sum()) for k in fields}, 'max_residual': residual},
                'complete': True, 'liquidated': True}
            axes.append(ledger.index)
        if not all(axes[0].equals(axis) for axis in axes[1:]):
            raise ValueError('scenario dates differ')
        output['status'] = 'AVAILABLE'
    except Exception as exc:
        # Even valid net projections must not make a corrupt gross account look
        # observed. Do not turn an observation error into a new fitness rule.
        output.update(status='UNAVAILABLE', scenarios={}, error_type=type(exc).__name__, reason=str(exc))
    return output


def clear_last():
    _LAST.set(None)


def last_observation():
    return _LAST.get()


def record_observation(observation, *, source=None, physical_calls=None):
    if observation is None:
        observation = {'status': 'UNAVAILABLE', 'reason': 'legacy preparation cache lacks observation',
                       'identity': None, 'scenarios': {}}
    row = {**observation}
    if source is not None:
        row['source'] = source
    if physical_calls is not None:
        row['physical_call_delta'] = physical_calls
    _LAST.set(row)
    collector = _CURRENT.get()
    if collector is not None:
        collector['requests'] += 1
        collector['physical_call_delta'] += row.get('physical_call_delta', 0)
        key = row.get('identity')
        for entry in collector['accounts']:
            if key is not None and entry.get('identity') == key:
                entry['requests'] += 1
                entry['physical_call_delta'] += row.get('physical_call_delta', 0)
                entry['sources'][row.get('source', 'unknown')] = entry['sources'].get(row.get('source', 'unknown'), 0) + 1
                return
        if len(collector['accounts']) < MAX_ACCOUNT_SUMMARIES:
            collector['accounts'].append({**deepcopy(row), 'requests': 1,
                                          'sources': {row.get('source', 'unknown'): 1}})
        else:
            collector['omitted_requests'] += 1


def observe_candidate_accounts(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        collector = {'schema_version': 1, 'requests': 0, 'physical_call_delta': 0, 'accounts': [],
                     'max_unique_summaries': MAX_ACCOUNT_SUMMARIES, 'omitted_requests': 0,
                     'affects_fitness': False, 'full_ledgers_persisted': False}
        token = _CURRENT.set(collector)
        try:
            result = function(*args, **kwargs)
            collector['status'] = ('UNAVAILABLE' if not collector['accounts'] or
                any(a['status'] != 'AVAILABLE' for a in collector['accounts']) else
                'PARTIAL' if collector['omitted_requests'] else 'AVAILABLE')
            result[4]['account_observability'] = collector
            return result
        finally:
            _CURRENT.reset(token)
            clear_last()
    return wrapped
