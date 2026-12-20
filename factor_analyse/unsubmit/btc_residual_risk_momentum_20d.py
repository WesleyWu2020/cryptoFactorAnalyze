"""BTC-beta residual 20-day log momentum per unit of residual volatility."""
from __future__ import annotations
import numpy as np
import pandas as pd

SEMANTIC_PLAN = {
    'event': {'id': 'large_move', 'statement': '20-day asset return net of fitted BTC exposure'},
    'context': None,
    'qualities': [{'id': 'path_cleanliness', 'statement': 'standardize by residual daily volatility'}],
    'direction': {'id': 'continuation', 'statement': 'asset-specific normalized performance continues'},
    'output': {'id': 'residualized', 'statement': 'BTC-beta adjusted daily score'},
    'mechanism': 'Asset-specific news may be incorporated slowly after common market exposure is removed.',
    'fields': ['close'], 'expected_horizon': '1d', 'search_mode': 'explore',
    'semantic_key': 'large_move|-|path_cleanliness|continuation|residualized',
    'invalidation': 'Fixed proxy fails IS signal, trading or redundancy gates; mechanism remains unproven.',
}
MECHANISM_CARD = {
    'mechanism_id': 'risk_adjusted_price_momentum',
    'proxy_id': 'btc_beta_residual_log_momentum_20_over_residual_vol_20',
    'actors_and_constraint': 'Delayed information assimilation by traders is conjectured; identities, positions and information are unavailable.',
    'payoff_channel': 'Slow incorporation of asset-specific information could allow continuation after costs.',
    'state_and_timing': 'At UTC daily close t use trailing 20 daily returns, execute at t+1 open.',
    'observable_mapping': 'Close prices directly measure returns; BTC beta and residual volatility are imperfect market and idiosyncratic risk proxies.',
    'competing_explanation': 'Residual winners may represent temporary idiosyncratic overreaction, predicting reversal; beta estimation is noisy.',
    'novel_prediction': 'Removing asset-specific BTC sensitivity alters ranking relative to total-risk momentum, and residual winners continue.',
    'minimal_test': 'Batch btc_residual_momentum_20261102: one candidate, direction +1, 20-day lookback, daily rebalance, 5 groups, 2024-2025 IS. Require 20 paired daily returns; >=20 assets per date for correlation. One formal IS and one label look; compare previous risk momentum and current-snapshot existing factors; OOS only on all IS gates passing.',
    'source_and_transfer': 'Prior conjecture, not direct evidence; earlier PPO BTC residual momentum used a different EMA and was reported rejected for direction mismatch.',
}
ITER_NOTE = {
    'op_type': 'add_factor', 'factor_family': 'momentum',
    'hypothesis': 'Removing heterogeneous BTC exposure may reveal persistent asset-specific information obscured by common shocks.',
    'change': 'Use 20d log-return sum minus rolling beta times BTC return sum, divided by within-window residual standard deviation.',
    'expected': 'Positive next-open rank IC with a meaningfully distinct rank from unadjusted and total-volatility-scaled momentum; BTC residual and zero-volatility observations are missing.',
    'reasoning': '2024-2025 total-risk momentum had negative rank IC, net Sharpe 0.50, and 0.984 daily rank correlation with existing directional momentum; market exposure is a distinct untested adjustment.',
}
TYPE='regular'
META={'factor_name':'btc_residual_risk_momentum_20d','author':'local','level':'daily','category':'momentum','description':'20-day BTC-beta residual log return normalized by residual volatility'}
SETTING={'data_needed':['close'],'universe':'historical_top50','warmup_bars':21,'preprocessing':'mad_rank','params':{'window':20},'factor_direction':1}

def calc_factor(data_ctx: dict[str,pd.DataFrame]) -> pd.DataFrame:
    close=data_ctx['close'].astype('float64')
    if 'BTCUSDT' not in close.columns:
        return pd.DataFrame(np.nan,index=close.index,columns=close.columns)
    log_close=np.log(close.where(close>0))
    returns=log_close.diff()
    market=returns['BTCUSDT']
    window=SETTING['params']['window']
    paired=returns.where(market.notna(),axis=0)
    # Pairwise market variance is required if an asset has missing observations.
    market_grid=paired.notna().astype(float).mul(market,axis=0).where(paired.notna())
    cov=paired.rolling(window,min_periods=window).cov(market)
    var_market=market_grid.rolling(window,min_periods=window).var()
    var_asset=paired.rolling(window,min_periods=window).var()
    beta=cov.div(var_market.where(var_market>0))
    residual_variance=(var_asset-beta*cov).clip(lower=0)
    volatility=np.sqrt(residual_variance.where(residual_variance>1e-20))
    momentum=paired.rolling(window,min_periods=window).sum()-beta*market_grid.rolling(window,min_periods=window).sum()
    result=momentum.div(volatility)
    result.loc[:, "BTCUSDT"] = np.nan
    return result
