"""BTC residual shock followed by an observed three-day response path."""
from __future__ import annotations
import numpy as np
import pandas as pd

SEMANTIC_PLAN={
 'event':{'id':'large_move','statement':'BTC-beta adjusted daily return three days before signal'},
 'context':None,'qualities':[{'id':'persistence','statement':'signed three-day residual response after shock'}],
 'direction':{'id':'continuation','statement':'persistent positive/negative shocks continue in same direction'},
 'output':{'id':'rank','statement':'daily cross-sectional response-weighted signed shock'},
 'mechanism':'Residual price shocks followed by same-direction response may reflect gradual incorporation; observed price path is only a proxy.',
 'fields':['close'],'expected_horizon':'1d','search_mode':'explore',
 'semantic_key':'large_move|-|persistence|continuation|rank',
 'invalidation':'Fixed signal fails IS performance or redundancy gates; conditional contrast alone is not admission.'}
MECHANISM_CARD={
 'mechanism_id':'idiosyncratic_shock_response','proxy_id':'lagged_btc_beta_shock_tminus3_signed_post3',
 'actors_and_constraint':'Slow incorporation and temporary overreaction are competing hypotheses; trader identities and information are unavailable.',
 'payoff_channel':'A slow-moving response may persist until next open; arbitrage and rapidly absorbed shocks may erase it.',
 'state_and_timing':'20-day beta is estimated using data strictly before each return. Shock at t-3; response covers t-2 through t; signal after t close and execution t+1 open.',
 'observable_mapping':'Log close returns and BTC returns are directly observed; residual return and risk are noisy proxies, not proof of idiosyncratic news.',
 'competing_explanation':'If the shock overreacts, continuing path is more exhausted and predicts weaker signed subsequent return; confirmation implies stronger signed return.',
 'novel_prediction':'Among residual shocks of comparable magnitude, positive signed post-shock response is followed by stronger shock-signed returns than negative response.',
 'minimal_test':{'batch_id':'residual_shock_path_20261102','candidate':'signed bounded shock multiplied by 1+0.75*tanh(signed post3 response / 2)',
  'control':'bounded signed shock alone on identical dates/assets', 'direction':1,'rebalance_days':1,'n_groups':5,
  'is':'2024-01-01..2025-12-31','event_support':'abs(shock)>=1 historical residual sigma; per date >=5 positive-state and >=5 negative-state events; >=60 dates for interpretability',
  'mechanism_contrast':'daily difference in mean shock-signed next-open return between positive and negative response states; 95% circular 14-day block bootstrap, 999 draws, seed 1049',
  'budget':'one candidate formal IS plus one matched control diagnostic and one state contrast; two diagnostic label looks in addition to formal candidate, no post-hoc changes',
  'decision':'signal always evaluated on all valid eligible assets; OOS only after all IS acceptance gates; contrast is conditional evidence only'},
 'source_and_transfer':'Theory hypothesis, not verified causal inference. Existing 5m post_shock_recovery tests flow-confirmed recovery, not this daily residual path.'}
ITER_NOTE={
 'op_type':'add_factor','factor_family':'momentum',
 'hypothesis':'After a BTC-residual shock, subsequent same-direction residual moves indicate persistent adjustment and predict stronger shock-signed next-open returns than a reversal path.',
 'change':'Use t-3 residual shock relative to pre-event risk, modulated by signed residual path over t-2..t; compare event-only control.',
 'expected':'Positive factor direction and positive signed-return contrast in persistence versus reversal state; noisy beta or temporary overreaction can invalidate it.',
 'reasoning':'Prior BTC residual risk momentum had IS rank IC -0.0128 and 0.926 correlation with directional momentum; it did not isolate post-shock path.'}
TYPE='regular'
META={'factor_name':'residual_shock_path_factor','author':'local','level':'daily','category':'momentum','description':'BTC residual shock weighted by post-shock signed persistence'}
SETTING={'data_needed':['close'],'universe':'historical_top50','warmup_bars':55,'preprocessing':'mad_rank','params':{'beta_window':20,'risk_window':20,'response_days':3},'factor_direction':1}

def components(close: pd.DataFrame):
    close=close.astype('float64')
    if 'BTCUSDT' not in close:
        empty=close * np.nan
        return empty,empty.copy(),empty.copy()
    r=np.log(close.where(close>0)).diff()
    m=r['BTCUSDT']
    p=SETTING['params']; w=p['beta_window']; d=p['response_days']; v=p['risk_window']
    valid=r.where(m.notna(),axis=0)
    m_grid=valid.notna().astype(float).mul(m,axis=0).where(valid.notna())
    cov=valid.rolling(w,min_periods=w).cov(m)
    var=m_grid.rolling(w,min_periods=w).var()
    beta=cov.div(var.where(var>0)).shift(1)
    residual=valid-beta.mul(m,axis=0)
    residual.loc[:,'BTCUSDT']=np.nan
    risk=residual.shift(d+1).rolling(v,min_periods=v).std().where(lambda x:x>1e-10)
    shock=residual.shift(d).div(risk)
    response=residual.rolling(d,min_periods=d).sum().div(risk)
    control=np.tanh(shock/2)
    state=np.sign(shock)*response
    return control,state,shock

def calc_factor(data_ctx: dict[str,pd.DataFrame]) -> pd.DataFrame:
    control,state,_=components(data_ctx['close'])
    return control*(1+.75*np.tanh(state/2))
