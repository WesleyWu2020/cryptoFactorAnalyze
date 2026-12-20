"""Literature-motivated seven-day salience distortion, observed at UTC close.

Returns/probabilities are measurement inputs, never forward-return labels.
Market-relative surprise is a proxy for investor salience, not observed beliefs.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

TYPE='regular'
META={'factor_name':'salience_distortion_factor','author':'local','level':'daily',
      'category':'behavior','description':'Seven-day salience-weighted minus ordinary mean return'}
SETTING={'data_needed':['close'],'universe':'historical_top50','context_eligible':True,
         'warmup_bars':9,'preprocessing':'mad_rank','factor_direction':-1,
         'params':{'window':7,'theta':.1,'delta':.7,'min_other_members':20}}
ITER_NOTE={
    'op_type':'add_factor','factor_family':'behavior',
    'hypothesis':'Investors overweight market-relative salient payoffs; upside distortion predicts lower next-open returns than downside distortion',
    'change':'Seven-day salience-ranked subjective probability weights(.7), theta.1, using leave-own-out PIT market; weighted own return minus ordinary mean',
    'expected':'Negative rank prediction; negative candidate rank-return slope exceeds matched MAX7 in magnitude on nonzero distortion. Relative contrast is not causal identification',
    'evidence_plan_ref':'outputs/factor_mine_salience_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD={
    'mechanism_id':'salient_payoff_overweighting',
    'proxy_id':'st7_loo_pit_theta01_delta07_full7_average_ties',
    'actors_and_constraint':'Investors may overvalue memorable upside and underweight unattractive downside; beliefs and investor identity are unobserved',
    'payoff_channel':'Distorted expected payoffs may generate overpricing of upside-salient assets and subsequent correction; no arbitrage constraint measured directly',
    'state_and_timing':'Seven fully observed historical daily payoffs, score afterDclose; nextDopen execution. Survival after entry is a hypothesis, not guaranteed',
    'observable_mapping':'Market-relative absolute surprise ranks determine subjective weights; simple returns and PIT equal-weight LOO market are observable, investor attention only a proxy',
    'competing_explanation':'Ordinary MAX lottery, reversal, skewness or volatility can explain ordering. Matched MAX7 is the smallest necessary control; others remain unresolved',
    'novel_prediction':'Symmetric upside/downside salience-weighted expectation distortion differs from single largest return or jump size; compare same-mask MAX7 slopes',
    'minimal_test':ITER_NOTE['evidence_plan_ref'],
    'source_and_transfer':'Cai/Zhao2024 JBF doi10.1016/j.jbankfin.2023.107052, indexed primary methodology theta.1/delta.7/weekly formation. CMC spot2014-2021 differs from perpetual top50 and daily execution; not a direct replication'}
SEMANTIC_PLAN={
    'event':{'id':'salient_payoff','statement':'Salience-weighted minus ordinary payoff expectation'},
    'context':None,'qualities':[],
    'direction':{'id':'reversal','statement':'Upside-salient overpricing corrects downward, downside distortion upward'},
    'output':{'id':'rank','statement':'Cross-sectional daily distortion rank'},
    'fields':['close'],'expected_horizon':'1d','search_mode':'explore',
    'semantic_key':'salient_payoff|-|-|reversal|rank','MECHANISM_CARD':MECHANISM_CARD,
    'invalidation':'Failed investment gates reject this fixed proxy; MAX contrast only measures relative rank slopes, not all behavioral hypotheses'}


def salience_distortion(returns, salience, delta):
    """Exact full-window payoff distortion with exchangeable average-rank ties."""
    r,s=np.asarray(returns,dtype=float),np.asarray(salience,dtype=float)
    if r.shape!=s.shape or not len(r) or not np.isfinite(r).all() or not np.isfinite(s).all():
        return np.nan
    if delta==1. or np.all(s==s[0]):
        return 0.
    k=rankdata(-s,method='average')
    w=delta**(k-1.)
    return float(np.dot(w,r)/w.sum()-r.mean())


def measurement_components(data_ctx):
    p=SETTING['params'];original_index=data_ctx['close'].index
    close=data_ctx['close'].astype(float)
    # Missing calendar days are missing observations, never multi-day daily returns.
    if len(close):
        close=close.reindex(pd.date_range(close.index.min(),close.index.max(),freq='D',name=close.index.name))
    eligible=data_ctx['__eligible__'].reindex_like(close).fillna(False).astype(bool)
    prior=close.shift(1)
    good=(eligible & eligible.shift(1,fill_value=False) & np.isfinite(close)
          & np.isfinite(prior) & close.gt(0) & prior.gt(0))
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        returns=(close/prior-1).where(good)
    returns=returns.where(np.isfinite(returns))
    count=returns.notna().sum(axis=1).to_numpy()[:,None]-returns.notna().astype(int)
    total=returns.sum(axis=1,min_count=1).to_numpy()[:,None]
    market=(total-returns.fillna(0))/count.where(count>=p['min_other_members'])
    salience=(returns-market).abs()/(returns.abs()+market.abs()+p['theta'])
    salience=salience.where(np.isfinite(salience))
    scores=pd.DataFrame(np.nan,index=close.index,columns=close.columns)
    raw=returns.to_numpy();surprise=salience.to_numpy();n=p['window']
    for j in range(close.shape[1]):
        for t in range(n-1,len(close)):
            scores.iat[t,j]=salience_distortion(raw[t-n+1:t+1,j],surprise[t-n+1:t+1,j],p['delta'])
    scores=scores.where(eligible)
    control=returns.rolling(n,min_periods=n).max().where(scores.notna())
    return {k:v.reindex(original_index) for k,v in
            {'candidate':scores,'control':control,'state':scores.abs(),
             'market':market.where(eligible)}.items()}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
