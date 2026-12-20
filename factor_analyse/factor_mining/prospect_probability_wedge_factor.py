"""Cumulative probability-weighting wedge of historical own returns.

This measures a model-implied valuation component, not observed investor beliefs.
Reference return is zero, not purchase price. No future return enters the signal.
"""
import numpy as np
import pandas as pd

TYPE='regular'
META={'factor_name':'prospect_probability_wedge_factor','author':'local','level':'daily',
      'category':'behavior','description':'60d CPT probability-weighted minus equal-probability value; direction-1'}
SETTING={'data_needed':['close'],'data_frequency':'daily','context_eligible':True,
         'universe':'historical_top50','warmup_bars':61,'preprocessing':'mad_rank',
         'group_tie_policy':'symmetric_fractional','factor_direction':-1,
         'params':{'window':60,'min_observations':40,'alpha':.88,'loss_aversion':2.25,
                   'gain_gamma':.61,'loss_gamma':.69}}
ITER_NOTE={'op_type':'add_factor','factor_family':'behavior',
 'hypothesis':'Investors may overweight small cumulative outcome probabilities; a more attractive probability-weighting wedge can attract demand and predict lower subsequent returns',
 'change':'60calendar/min40 PIT own simple returns, fixed CPT parameters, cumulative gain/loss decision weights. Subtract equal-probability SAME utility. No normalization across decision weights. Reference0',
 'expected':'Negative next-open relation; within native positive historical skew, negative candidate-minus-matchedMAX rank-return slope difference is positive',
 'evidence_plan_ref':'outputs/factor_mine_prospect_wedge_20261024/plan_rb1.json#evidence'}
MECHANISM_CARD={'mechanism_id':'cumulative_probability_weighting_demand',
 'proxy_id':'cpt_minus_equalutility60_min40_a088_l225_g061_d069_ref0',
 'actors_and_constraint':'Investors may frame an individual coin using its historical distribution and overweight rare outcomes. Preferences, beliefs, reference wealth and actual investor demand are unobserved; shorting/frictions may impede correction',
 'payoff_channel':'A more appealing probability-distorted payoff may be bid up and subsequently underperform. Price correction surviving D+1open is a prediction, not observed mechanism',
 'state_and_timing':'60calendar historical daily returns, at least40; known at Dclose. Native positive population-moment skew state only for diagnostic; main alpha uses whole eligible sample',
 'observable_mapping':'Historical empirical probability ranks map through fixed lab-standard cumulative weights, not actual beliefs. Wedge removes equal-probability utility value exactly but does not statistically orthogonalize momentum/variance/skewness. Zero reference is not account cost basis',
 'competing_explanation':'Matched MAX lottery payoff suffices; broader distribution weighting adds noise. Ordinary volatility, skewness, momentum and loss utility remain possible confounders',
 'novel_prediction':'Own-return cumulative gain/loss probability weighting differs from 7day market-relative salience ranks, one largest gain and CGO purchase-price overhang. Fixed isolated probability component, not renamed full CPT replication',
 'minimal_test':ITER_NOTE['evidence_plan_ref'],
 'source_and_transfer':'Tversky/Kahneman1992 DOI10.1007/BF00122574 and Barberis/Mukherjee/Wang2016 author manuscript standard cumulative formulas/parameters; Chen etal2022 DOI10.1016/j.intfin.2022.101599 crypto PT value predicts lower weekly returns2014-2020; Thoma2020/2021 SSRN3753530 probability-weighting motivation. Lab/stock/spot findings do not establish our daily60day isolated wedge, PITperpetual costs or causal beliefs'}
SEMANTIC_PLAN={'event':{'id':'cumulative_probability_wedge','statement':'CPT value minus same-utility equal-probability value of historical own returns'},
 'context':None,'qualities':[], 'direction':{'id':'reversal','statement':'More attractive subjective probability wedge predicts correction'},
 'output':{'id':'rank','statement':'Daily cross-sectional raw wedge rank'},'fields':['close'],
 'expected_horizon':'1d','search_mode':'explore','semantic_key':'cumulative_probability_wedge|-|-|reversal|rank',
 'MECHANISM_CARD':MECHANISM_CARD,'invalidation':'Reject fixed proxy at original investment gates; relative MAX contrast is not causal valuation or proof of absolute alpha'}


def _probability_weight(p,gamma):
    p=np.clip(p,0.,1.)
    return p**gamma/(p**gamma+(1-p)**gamma)**(1/gamma)


def _sample_statistics(samples,alpha=.88,loss_aversion=2.25,gain_gamma=.61,loss_gamma=.69):
    """Vectorized last-axis empirical lotteries, missing observations omitted."""
    ordered=np.sort(samples,axis=-1)
    finite=np.isfinite(ordered);n=finite.sum(axis=-1);den=np.maximum(n,1)
    clean=np.where(finite,ordered,0.)
    index=np.arange(ordered.shape[-1],dtype=float)
    lower=(index+1)/den[...,None];previous=index/den[...,None]
    upper=(n[...,None]-index)/den[...,None];following=(n[...,None]-index-1)/den[...,None]
    loss_weights=_probability_weight(lower,loss_gamma)-_probability_weight(previous,loss_gamma)
    gain_weights=_probability_weight(upper,gain_gamma)-_probability_weight(following,gain_gamma)
    weights=np.where(clean<0,loss_weights,gain_weights)
    utility=np.where(clean<0,-loss_aversion*np.abs(clean)**alpha,np.abs(clean)**alpha)
    cpt=(np.where(finite,weights,0.)*utility).sum(axis=-1)
    equal=utility.sum(axis=-1)/den
    # Center relative to an observed anchor. Directly averaging a flat nonzero
    # sample can round away from that constant and manufacture skewness +/-1.
    offset=np.where(finite,clean-clean[...,:1],0.)
    centered=np.where(finite,offset-(offset.sum(axis=-1)/den)[...,None],0.)
    variance=(centered**2).sum(axis=-1)/den
    third=(centered**3).sum(axis=-1)/den
    skew=np.divide(third,variance**1.5,out=np.zeros_like(third),where=variance>0)
    maximum=np.take_along_axis(clean,np.maximum(n-1,0)[...,None],axis=-1)[...,0]
    result={'candidate':cpt-equal,'control':maximum,'state':np.maximum(skew,0),
            'cpt_value':cpt,'equal_value':equal}
    return {k:np.where(n>0,v,np.nan) for k,v in result.items()},n


def prospect_statistics(returns,alpha=.88,loss_aversion=2.25,gain_gamma=.61,loss_gamma=.69):
    r=np.asarray(returns,dtype=float)
    names=('candidate','control','state','cpt_value','equal_value')
    if r.ndim!=1 or not len(r) or not np.isfinite(r).all():
        return {k:np.nan for k in names}
    values,_=_sample_statistics(r,alpha,loss_aversion,gain_gamma,loss_gamma)
    return {k:float(v) for k,v in values.items()}


def measurement_components(data_ctx):
    p=SETTING['params'];original=data_ctx['close'].astype(float)
    names=('candidate','control','state','cpt_value','equal_value')
    if original.empty:return {k:original.copy() for k in names}
    if not original.index.is_unique or not original.index.is_monotonic_increasing:
        raise ValueError('daily index must be unique and increasing')
    days=pd.date_range(original.index.min(),original.index.max(),freq='D',name=original.index.name)
    close=original.reindex(days);eligible=data_ctx['__eligible__'].reindex_like(close).eq(True)
    prior=close.shift(1)
    good=(eligible&eligible.shift(1,fill_value=False)&np.isfinite(close)&np.isfinite(prior)&(close>0)&(prior>0))
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        returns=(close/prior-1).where(good)
    returns=returns.where(np.isfinite(returns))
    result={k:pd.DataFrame(np.nan,index=days,columns=close.columns) for k in names}
    window=p['window']
    for j in range(close.shape[1]):
        # Left padding makes every sliding window end exactly on its own row D.
        history=np.pad(returns.iloc[:,j].to_numpy(),(window-1,0),constant_values=np.nan)
        windows=np.lib.stride_tricks.sliding_window_view(history,window)
        values,count=_sample_statistics(windows,p['alpha'],p['loss_aversion'],p['gain_gamma'],p['loss_gamma'])
        supported=(count>=p['min_observations'])&good.iloc[:,j].to_numpy()
        for k in names:result[k].iloc[:,j]=np.where(supported,values[k],np.nan)
    return {k:v.reindex(original.index) for k,v in result.items()}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
