"""Funding-rate / relative-price disagreement, daily close -> next-open signal.

Funding is a daily mean rate proxy, not actual paid carry or observed inventory.
Opposite signs are mapped in the direction of price, with zero for non-events.
"""
import numpy as np
import pandas as pd

TYPE = 'regular'
META = {'factor_name':'funding_price_conflict_factor','author':'local','level':'daily',
        'category':'funding_sentiment','description':'Funding-price conflict continuation beyond relative momentum'}
SETTING = {'data_needed':['close','funding'],'universe':'historical_top50',
           'context_eligible':True,'warmup_bars':62,'preprocessing':'mad_rank',
           'params':{'event_days':5,'funding_base_days':60,'vol_days':20,
                     'min_other_members':20},'factor_direction':1}
ITER_NOTE = {
    'op_type':'add_factor',
    'hypothesis':'Funding-price opposition may signal pressure on the side paying funding: negative funding with positive relative price predicts further gains; positive funding with negative relative price predicts further losses',
    'change':'5d mean funding normalized by60d mean absolute funding, interacted with5d LOO PIT relative log return normalized by20d relative volatility; only opposed signs, retain price direction',
    'expected':'Positive next-open ranking; within opposition state, rank-return slope improves over matched relative momentum. Position crowding and liquidation remain unobserved',
    'factor_family':'funding',
    'evidence_plan_ref':'outputs/factor_mine_funding_price_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD = {
    'mechanism_id':'funding_price_conflict_continuation',
    'proxy_id':'funding5_absbase60_x_opposed_relative_momentum5_vol20',
    'actors_and_constraint':'Funding-paying speculative side may face financing drag while price moves against it; account positions, leverage and liquidation are not observed',
    'payoff_channel':'Closing the losing paying side could reinforce the already observed price direction; arbitrage constraints motivate but do not establish this prediction',
    'state_and_timing':'5day accumulated disagreement with a60day funding scale, known at D close; multi-day persistence motivates testing D+1 entry, not proven by smoothing',
    'observable_mapping':'Daily mean funding and relative returns are proxies. Funding sign is not net positions, and normalized daily mean rate is not cumulative payments; no mark/index basis is available',
    'competing_explanation':'Ordinary relative momentum explains ordering; compare the exact same momentum component under the same availability mask. Funding-only effects and nonlinear momentum remain possible',
    'novel_prediction':'Opposed funding/relative-price signs with signed price continuation, rather than prior funding level/deviation, generic crowding penalty or fixed settlement-window sell absorption',
    'minimal_test':ITER_NOTE['evidence_plan_ref'],
    'source_and_transfer':'BIS Crypto carry(2023) motivates constrained arbitrage; He/Wang/Zhang SSRN6185958(2026) abstract motivates capital-dependent funding feedback. Neither proves this top50 daily return interaction; this formula is a preregistered research conjecture'}
SEMANTIC_PLAN = {
    'event':{'id':'funding_extreme','statement':'Recent signed funding pressure relative to own rate scale'},
    'context':None,'qualities':[{'id':'persistence','statement':'Five-day funding-price disagreement'}],
    'direction':{'id':'continuation','statement':'Continue relative price direction when funding has opposed sign'},
    'output':{'id':'rank','statement':'One daily cross-sectional score'},
    'fields':['close','funding'],'expected_horizon':'1d','search_mode':'explore',
    'semantic_key':'funding_extreme|-|persistence|continuation|rank',
    'MECHANISM_CARD':MECHANISM_CARD,
    'invalidation':'Fixed candidate rejected if investment gates fail; conditional contrast only tests relative slope against momentum, not a causal squeeze'}


def conflict_score(funding_pressure, momentum):
    valid = np.isfinite(funding_pressure) & np.isfinite(momentum)
    score = (funding_pressure.clip(upper=0).abs()*momentum.clip(lower=0)
             - funding_pressure.clip(lower=0)*momentum.clip(upper=0).abs())
    state = (-funding_pressure*momentum).clip(lower=0)
    return score.where(valid), state.where(valid)


def measurement_components(data_ctx):
    p = SETTING['params']
    close = data_ctx['close'].astype(float)
    funding = data_ctx['funding'].reindex_like(close).astype(float)
    eligible = data_ctx['__eligible__'].reindex_like(close).fillna(False).astype(bool)
    prior = close.shift(1)
    good = (eligible & eligible.shift(1,fill_value=False)
            & np.isfinite(close) & np.isfinite(prior) & (close>0) & (prior>0))
    # Re-entry needs20 valid returns after entering PIT again; no pre-entry
    # return enters this benchmark or its20day relative-volatility window.
    returns = (np.log(close.where(close>0))-np.log(prior.where(prior>0))).where(good)
    count = returns.notna().sum(axis=1).to_numpy()[:,None]-returns.notna().astype(int)
    total = returns.sum(axis=1,min_count=1).to_numpy()[:,None]
    market = (total-returns.fillna(0))/count.where(count>=p['min_other_members'])
    relative = returns-market
    vol = relative.rolling(p['vol_days'],min_periods=p['vol_days']).std(ddof=1)
    momentum = (relative.rolling(p['event_days'],min_periods=p['event_days']).sum()
                / (vol.where(vol>0)*np.sqrt(p['event_days'])))
    funding = funding.where(np.isfinite(funding))
    level = funding.rolling(p['event_days'],min_periods=p['event_days']).mean()
    scale = funding.abs().rolling(p['funding_base_days'],min_periods=p['funding_base_days']).mean()
    pressure = level/scale.where(scale>0)
    # A fully observed all-zero history means no funding pressure, not missing data.
    pressure = pressure.mask(scale.eq(0)&level.eq(0),0.)
    supported = eligible & np.isfinite(pressure) & np.isfinite(momentum)
    pressure,momentum = pressure.where(supported),momentum.where(supported)
    score,state = conflict_score(pressure,momentum)
    return {'candidate':score,'control':momentum,'state':state,
            'funding_pressure':pressure,'market':market.where(eligible)}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
