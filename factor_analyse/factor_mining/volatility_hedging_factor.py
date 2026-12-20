"""Return sensitivity to LOO broad realized-variance surprises, conditional on market.

Average individual variance is NOT portfolio variance or implied volatility.
The surprise is a lagged-mean deviation, not an identified expectation error.
"""
import numpy as np
import pandas as pd

TYPE = 'regular'
META = {'factor_name': 'volatility_hedging_factor', 'author': 'local', 'level': 'daily',
        'category': 'risk', 'description': '120d partial return beta to broad realized variance shocks; negative risk price'}
SETTING = {'data_needed': ['close', 'realized_vol_5m_daily'],
           'data_frequency': 'daily', 'context_eligible': True,
           'universe': 'historical_top50', 'warmup_bars': 141,
           'preprocessing': 'mad_rank', 'group_tie_policy': 'symmetric_fractional',
           'params': {'window': 120, 'min_observations': 80, 'shock_window': 20,
                      'shock_min': 15, 'min_other_members': 20}, 'factor_direction': -1}
ITER_NOTE = {'op_type': 'add_factor', 'factor_family': 'volatility_hedging',
    'hypothesis': 'Assets paying off when broad variance rises may be valuable hedges and have lower subsequent expected returns',
    'change': '120d/80 paired centered partial beta of own close return on LOO broad log realized variance surprise, controlling contemporaneous LOO market return; fixed20d/15 lagged-mean surprise',
    'expected': 'Negative beta-return relation after next open; within native positive broad shock, market-shock beta rank-return slope is lower than same-support own-variance feedback beta slope',
    'evidence_plan_ref': 'outputs/factor_mine_volatility_hedging_20261024/plan_rb1.json#evidence'}
MECHANISM_CARD = {'mechanism_id': 'aggregate_volatility_hedging_demand',
    'proxy_id': 'partial_return_beta120_min80_loo_mean_rv2_logshock20_min15',
    'actors_and_constraint': 'Risk-averse investors may pay for protection against broad volatility shocks. Actual hedging demand, accounts, preferences and option prices are unobserved',
    'payoff_channel': 'Demand for positive volatility payoffs can raise prices and lower required returns. Whether this translates to daily perpetual net returns is unproven',
    'state_and_timing': 'D close completes daily return and288bar RV. Estimate structural120day exposure, execute D+1 open. Native positive broad variance surprise at D is the diagnostic state only',
    'observable_mapping': 'PIT valid close returns and positive closed_utc_288_v2 RV; LOO>=20others mean RV squared. Log index minus prior20day mean is a proxy, not impliedvol/portfolio variance/identified expectations. Membership and idiosyncratic variance contamination remain',
    'competing_explanation': 'Own return-volatility feedback, ordinary market exposure, lottery demand or noisy loadings explain the relation; own-variance partial beta is necessary same-support control, not an exhaustive identification strategy',
    'novel_prediction': 'Own RETURN loading on broad VOLATILITY shock, conditional on market return. Distinct from old vol-vol beta and own return-own vol feedback, and from contemporaneous squared market return coskewness',
    'minimal_test': ITER_NOTE['evidence_plan_ref'],
    'source_and_transfer': 'Ang etal2006 JF doi10.1111/j.1540-6261.2006.00836.x (equity systematic volatility hedging); Han2026 RIBAF doi10.1016/j.ribaf.2026.103374 (crypto implied-volatility beta, nonlinear intermediate-beta outperformance). These do not establish local realized-variance monotone alpha; 2026paper is external published evidence, not local2026 labels'}
SEMANTIC_PLAN = {'event': {'id': 'volatility_hedge_loading', 'statement': 'Return loading on broad volatility surprise conditional on market return'},
    'context': None, 'qualities': [{'id': 'persistence', 'statement': 'Fixed120calendar day exposure estimate'}],
    'direction': {'id': 'premium', 'statement': 'Negative price of broad volatility hedging exposure'},
    'output': {'id': 'rank', 'statement': 'Daily cross-sectional ranking of raw partial beta'},
    'fields': SETTING['data_needed'], 'expected_horizon': '1d', 'search_mode': 'explore',
    'semantic_key': 'volatility_hedge_loading|-|persistence|premium|rank',
    'MECHANISM_CARD': MECHANISM_CARD,
    'invalidation': 'Fixed implementation fails unchanged investment gates; relative conditional prediction does not prove hedging demand or causal pricing'}
DATA_PLAN = {'input_mode': 'daily_from_5m_features', 'source_bar_frequency': '5m', 'output_frequency': 'daily',
    'source_snapshot_ref': 'outputs/factor_mine_volatility_hedging_20261024/source_availability.json',
    'aggregation_version': 'closed_utc_288_v2', 'bar_scope_utc': 'D[00:00,24:00), exactly288closed5m bars',
    'signal_available_at': 'After D23:59:59.999UTC and all historical dependencies',
    'execution': 'D+1open, ten symmetric fractional groups, frozen costs',
    'window_units': {'formation': '120calendar days/80paired', 'surprise': 'prior20calendar days/15observed'},
    'quality_policy': 'Provider strict full288OHLC/activity/VWAPquality and exclusions; rv>0. Historical PIT at return endpoints. No filling, no support relaxation',
    'limits': 'RV firstreturn begins currentdayopen; absent between-day gap. No additional independent daily samples from5m input'}


def partial_beta(y, market, shock, paired, window, min_observations):
    """Centered two-regressor OLS; reject tiny variance and near-collinearity."""
    total = lambda x: x.rolling(window, min_periods=1).sum()
    n = total(paired.astype(float))
    denominator = n.where(n > 0)
    y, m, u = (v.where(paired, 0.) for v in (y, market, shock))
    sy, sm, su = (total(v) for v in (y, m, u))
    mm = total(m*m)-sm*sm/denominator
    uu = total(u*u)-su*su/denominator
    mu = total(m*u)-sm*su/denominator
    my = total(m*y)-sm*sy/denominator
    uy = total(u*y)-su*sy/denominator
    determinant = mm*uu-mu*mu
    good = ((n >= min_observations) & (mm > 1e-12) & (uu > 1e-12)
            & (determinant > 1e-6*mm*uu))
    return ((mm*uy-mu*my)/determinant.where(good)).where(good)


def measurement_components(data_ctx):
    p = SETTING['params']; original = data_ctx['close'].astype(float)
    names = ('candidate', 'control', 'state', 'market_shock', 'market_return', 'own_variance')
    if original.empty: return {k: original.copy() for k in names}
    if not original.index.is_unique or not original.index.is_monotonic_increasing:
        raise ValueError('daily index must be unique and increasing')
    calendar = pd.date_range(original.index.min(), original.index.max(), freq='D', name=original.index.name)
    close = original.reindex(calendar)
    rv = data_ctx['realized_vol_5m_daily'].reindex_like(close).astype(float)
    eligible = data_ctx['__eligible__'].reindex_like(close).eq(True)
    prior = close.shift(1)
    good = (eligible & eligible.shift(1, fill_value=False) & np.isfinite(close)
            & np.isfinite(prior) & (close > 0) & (prior > 0) & np.isfinite(rv) & (rv > 0))
    returns = (close/prior-1).where(good)
    variance = (rv*rv).where(good)
    # Excluding self in both indices prevents mechanical own-variable covariance.
    count = good.sum(axis=1).to_numpy()[:, None]-good.astype(int)
    count = count.where(count >= p['min_other_members'])
    def others_mean(value):
        return (value.sum(axis=1, min_count=1).to_numpy()[:, None]-value.fillna(0))/count
    market = others_mean(returns)
    broad_log = np.log(others_mean(variance).where(lambda x: x > 0))
    own_log = np.log(variance)
    def surprise(value):
        return value-value.shift(1).rolling(p['shock_window'], min_periods=p['shock_min']).mean()
    broad_shock, own_shock = surprise(broad_log), surprise(own_log)
    paired = np.isfinite(returns) & np.isfinite(market) & np.isfinite(broad_shock) & np.isfinite(own_shock)
    main = partial_beta(returns, market, broad_shock, paired, p['window'], p['min_observations'])
    control = partial_beta(returns, market, own_shock, paired, p['window'], p['min_observations'])
    supported = main.notna() & control.notna() & good
    main, control = main.where(supported), control.where(supported)
    state = broad_shock.clip(lower=0).where(supported)
    result = {'candidate': main, 'control': control, 'state': state,
              'market_shock': broad_shock.where(good), 'market_return': market.where(good),
              'own_variance': variance}
    return {k:v.reindex(original.index) for k,v in result.items()}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
