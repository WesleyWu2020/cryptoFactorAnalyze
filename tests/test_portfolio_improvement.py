from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from portfolio.improvement import (
    allocation_jobs, choose_allocation, choose_increment, common_universe,
    evaluate_training, matched_gross_targets, selection_jobs, short_features,
    short_risk_targets,
    strategy_targets,
)
from portfolio.walkforward import SearchConfig, quarterly_windows
from test_portfolio_walkforward import panel_fixture


def bars_fixture(panel):
    bars = panel.opens.stack().rename('close').reset_index()
    bars.columns = ['date', 'symbol', 'close']
    bars['open'] = bars.close
    bars['volume'] = 100.
    bars['quote_volume'] = bars.close * 100
    return bars


def test_risk_features_cutoff_invariant_and_squeeze_historical():
    panel = panel_fixture('2024-03-10')
    common = common_universe(panel)
    bars = bars_fixture(panel)
    day = pd.Timestamp('2024-02-21')
    mask = bars.symbol.eq('C00') & bars.date.ge(day)
    bars.loc[mask, 'close'] *= 1.3
    bars.loc[bars.symbol.eq('C00') & bars.date.eq(day), 'volume'] = 1000
    full = short_features(bars, common)
    cutoff = pd.Timestamp('2024-02-23')
    cut = short_features(bars.loc[bars.date.le(cutoff)], common.loc[:cutoff])
    for key in full:
        pd.testing.assert_frame_equal(full[key].loc[:cutoff], cut[key])
    assert full['blocked'].loc[day, 'C00']
    assert full['blocked'].loc[day+pd.Timedelta(days=2), 'C00']


def test_risk_only_reduces_positions_balances_and_respects_cap():
    idx = pd.date_range('2025-01-01', periods=2)
    targets = pd.DataFrame([[.125, .125, -.125, -.125]]*2, index=idx, columns=list('abcd'))
    features = {'scale': targets*0+1, 'blocked': targets.astype(bool)*False}
    features['scale'].loc[idx[0], 'd'] = .5
    features['blocked'].loc[idx[1], ['c', 'd']] = True
    risk = short_risk_targets(targets, features)
    assert risk.abs().max().max() <= .03
    np.testing.assert_allclose(risk.sum(axis=1), 0, atol=1e-12)
    assert (risk.abs() <= targets.abs()).all().all()
    assert (risk.iloc[1] == 0).all()
    control = matched_gross_targets(targets, risk)
    np.testing.assert_allclose(control.abs().sum(axis=1), risk.abs().sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(control.sum(axis=1), 0, atol=1e-12)


def row(candidate, weights, sharpe, total, quarters, removed=None):
    return {'candidate': candidate, 'weights': weights, 'removed': removed, 'status': 'complete',
            'metrics': {'sharpe': sharpe, 'total_return': total, 'n_periods': 365},
            'quarters': [{'quarter': str(i), 'total_return': r, 'sharpe': r*10} for i,r in enumerate(quarters)]}


def test_increment_requires_both_net_gain_and_quarter_stability():
    base = row(0, [1/3]*3, 1., .2, [.03]*4)
    unstable = row(1, [0,.5,.5], 2., .4, [.01,.01,.01,.4], 'a')
    stable = row(2, [.5,0,.5], 1.2, .21, [.04,.04,.04,.02], 'b')
    chosen = choose_increment([base, unstable, stable], list('abc'))
    assert chosen['removed'] == 'b'
    assert 'quarter_stability_failed' in unstable['selection_reasons']
    weak = row(1, [0,.5,.5], 1.09, .3, [.04]*4, 'a')
    assert choose_increment([base, weak], list('abc'))['fallback_all_factors']


def test_allocation_excludes_removed_factor_and_shrinks_exactly():
    cfg = SearchConfig(candidates=4, max_weight=.6)
    selected = {'weights': dict(zip(list('abc'), [0,.5,.5]))}
    window = quarterly_windows(cfg, 'expanding')[0]
    jobs, refs = allocation_jobs(list('abc'), selected, window, cfg)
    lookup = {r['candidate']: r for r in jobs}
    for a, b in zip(refs['maxsharpe'], refs['robust']):
        raw = np.array(lookup[a]['weights'])
        shrunk = np.array(lookup[b]['weights'])
        np.testing.assert_allclose(shrunk, .5*raw+.5*np.array([0,.5,.5]))
        assert shrunk[0] == 0
    a = row(0, [0,.5,.5], 1., .1, [.01]*4)
    b = row(1, [0,.6,.4], 2., .2, [.02]*4)
    a['robust_objective'], b['robust_objective'] = 1., .5
    refs = {'maxsharpe':[0,1], 'robust':[0,1]}
    assert choose_allocation([a,b], refs, 'maxsharpe', list('abc'))['selected_candidate'] == 1
    assert choose_allocation([a,b], refs, 'robust', list('abc'))['selected_candidate'] == 0


def test_training_cannot_read_future_prices_or_risk_features():
    panel = panel_fixture('2025-01-10')
    features = short_features(bars_fixture(panel), common_universe(panel))
    cfg = SearchConfig(candidates=2, workers=1)
    window = quarterly_windows(cfg, 'expanding')[0]
    jobs = [dict(selection_jobs(panel.names)[0], risk=True)]
    original = evaluate_training(panel, features, window, jobs, 1)
    future = panel.opens.index > pd.Timestamp(window['train_ledger_end'])
    panel.opens.loc[future] *= 100
    for frame in panel.standardized.values():
        frame.loc[future] *= -100
    for key in ('scale','sigma','momentum'):
        features[key].loc[future] = 999
    features['blocked'].loc[future] = True
    changed = evaluate_training(panel, features, window, jobs, 1)
    for key in ('metrics','quarters','robust_objective','weights','status'):
        assert original[0][key] == changed[0][key]


def test_5_and_10_groups_keep_gross_but_double_single_coin_weight():
    panel = panel_fixture('2024-01-12')
    columns = [f'C{i:02}' for i in range(50)]
    ranks = pd.DataFrame(np.tile(np.arange(50), (len(panel.opens),1)), index=panel.opens.index, columns=columns, dtype=float)
    panel.opens = ranks*0+100
    panel.values = {name:ranks.copy() for name in panel.names}
    panel.standardized = {name:ranks.copy() for name in panel.names}
    panel.config.single_limit = .05
    weights = pd.DataFrame(1/3,index=panel.opens.index,columns=panel.names)
    five,_,_ = strategy_targets(panel,weights,5)
    ten,_,_ = strategy_targets(panel,weights,10)
    np.testing.assert_allclose(five.abs().sum(axis=1),.5)
    np.testing.assert_allclose(ten.abs().sum(axis=1),.5)
    assert five.gt(0).sum(axis=1).eq(10).all()
    assert ten.gt(0).sum(axis=1).eq(5).all()
    assert five.abs().max().max() == pytest.approx(.025)
    assert ten.abs().max().max() == pytest.approx(.05)
    # Excluding a factor must not expand the original common universe.
    panel.standardized['f3'].loc[panel.opens.index[0],'C49'] = np.nan
    weights['f3'] = 0
    weights[['f1','f2']] = .5
    selected,_,_ = strategy_targets(panel,weights,5)
    assert selected.loc[panel.opens.index[0],'C49'] == 0
