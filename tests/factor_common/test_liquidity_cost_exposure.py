"""Independent, no-label oracles for the own-cost / market-return channel."""
import importlib

import numpy as np
import pandas as pd
import pytest


MODULE = 'factor_analyse.factor_mining.liquidity_cost_exposure_factor'


def context(days=85, assets=24):
    rng = np.random.default_rng(1022)
    dates = pd.date_range('2024-01-01', periods=days)
    columns = [f'C{k}USDT' for k in range(assets)]
    market = rng.normal(.0003, .017, (days, 1))
    returns = pd.DataFrame(market + rng.normal(0, .005, (days, assets)), index=dates, columns=columns)
    returns.iloc[0] = 0.
    close = 100 * (1 + returns).cumprod()
    # Explicit LOO mean, no implementation helper involved.
    other = (returns.sum(axis=1).to_numpy()[:, None] - returns) / (assets - 1)
    beta = np.linspace(-2., 2., assets)
    cost = -12 + np.arange(assets) / 15 - other * beta
    quote = returns.abs() / np.exp(cost)
    quote.iloc[0] = 1.
    return {'close': close, 'quote_volume': quote,
            '__eligible__': pd.DataFrame(True, index=dates, columns=columns)}, beta


def test_centered_ols_matches_known_beta_and_native_state():
    module = importlib.import_module(MODULE)
    ctx, expected = context()
    result = module.measurement_components(ctx)
    np.testing.assert_allclose(result['candidate'].iloc[-1], expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result['state'].iloc[-1], np.maximum(expected, 0), atol=1e-10)
    returns = ctx['close'].pct_change(fill_method=None)
    cost = np.log(returns.abs()/ctx['quote_volume'])
    np.testing.assert_allclose(result['control'].iloc[-1], cost.iloc[-60:].mean(), atol=1e-10)


def test_full_window_independent_lstsq_with_missing_observations():
    module = importlib.import_module(MODULE)
    ctx, _ = context()
    ctx['quote_volume'].iloc[40:45, 0] = np.nan
    got = module.calc_factor(ctx).iloc[-1, 0]
    r = ctx['close'].pct_change(fill_method=None)
    x = r.iloc[-60:, 1:].mean(axis=1)
    y = np.log(r.iloc[-60:, 0].abs()/ctx['quote_volume'].iloc[-60:, 0])
    pair = pd.concat([x.rename('x'), y.rename('y')], axis=1).dropna()
    expected = -np.linalg.lstsq(np.column_stack([np.ones(len(pair)), pair.x]), pair.y, rcond=None)[0][1]
    assert got == pytest.approx(expected, abs=1e-10)


def test_market_benchmark_excludes_own_return():
    module = importlib.import_module(MODULE)
    ctx, _ = context()
    before = module.measurement_components(ctx)['market'].iloc[-1, 0]
    ctx['close'].iloc[-1, 0] *= 1.5
    after = module.measurement_components(ctx)['market'].iloc[-1, 0]
    assert before == pytest.approx(after, abs=1e-15)


def test_too_few_other_members_and_zero_volume_remain_missing():
    module = importlib.import_module(MODULE)
    ctx, _ = context(assets=20)
    assert module.calc_factor(ctx).isna().all().all()
    ctx, _ = context()
    ctx['quote_volume'].iloc[-60:, 0] = 0.
    assert np.isnan(module.calc_factor(ctx).iloc[-1, 0])


def test_pit_nonmembers_never_enter_the_market_benchmark():
    module = importlib.import_module(MODULE)
    ctx, _ = context(assets=25)
    ctx['__eligible__'].iloc[:, -1] = False
    before = module.measurement_components(ctx)['market'].iloc[-1, 0]
    ctx['close'].iloc[-1, -1] *= 100.
    after = module.measurement_components(ctx)['market'].iloc[-1, 0]
    assert before == pytest.approx(after, abs=1e-15)
    assert module.calc_factor(ctx).iloc[:, -1].isna().all()


def test_future_perturbation_and_truncation_preserve_past_values():
    module = importlib.import_module(MODULE)
    ctx, _ = context(days=100)
    full = module.calc_factor(ctx)
    cutoff = ctx['close'].index[75]
    prefix = {k: v.loc[:cutoff].copy() for k, v in ctx.items()}
    pd.testing.assert_frame_equal(full.loc[:cutoff], module.calc_factor(prefix))
    for key in ('close', 'quote_volume'):
        ctx[key].loc[ctx[key].index > cutoff] *= 5.
    pd.testing.assert_frame_equal(full.loc[:cutoff], module.calc_factor(ctx).loc[:cutoff])


def test_state_contract_preserves_zero_and_positive_meaning():
    state = importlib.import_module('factor_analyse.factor_mining.liquidity_cost_exposure_state')
    assert state.SETTING['preprocessing'] == 'none'
