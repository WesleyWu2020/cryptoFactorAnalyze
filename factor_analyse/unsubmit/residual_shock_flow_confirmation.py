"""BTC-residual shock with post-event quote-weighted taker pressure."""
from __future__ import annotations
import numpy as np
import pandas as pd
from factor_analyse.unsubmit.residual_shock_path_factor import components as price_components

SEMANTIC_PLAN={
 'event':{'id':'large_move','statement':'BTC-residual daily price shock at t-3, scaled by pre-event residual volatility'},
 'context':None,'qualities':[{'id':'taker_confirm','statement':'post-event three-day shock-aligned taker pressure'}],
 'direction':{'id':'continuation','statement':'shock with same-direction active pressure predicts continuation'},
 'output':{'id':'rank','statement':'daily cross-sectional bounded shock weighted by aligned pressure'},
 'fields':['close','quote_volume','taker_buy_quote_volume'],'expected_horizon':'1d','search_mode':'explore',
 'semantic_key':'large_move|-|taker_confirm|continuation|rank',
 'mechanism':'Persistent active trading after idiosyncratic shocks may delay incorporation; order aggressor direction is only a proxy.',
 'invalidation':'Fixed proxy fails IS gates; conditional evidence is not causal identification.'}
MECHANISM_CARD={
 'mechanism_id':'idiosyncratic_shock_flow_response','proxy_id':'btc_residual_shock_tminus3_weighted_post3_taker_pressure',
 'actors_and_constraint':'Persistent trading from slow adjustment is a hypothesis. Taker status reveals aggressor direction, not identity, information or positions.',
 'payoff_channel':'Incomplete price response to continuing pressure could persist until after next open; competition and liquidity can instead absorb it.',
 'state_and_timing':'Shock at t-3 uses prior 20-day beta and pre-event residual risk. Flow uses completed days t-2 through t; signal after t close; next-open entry.',
 'observable_mapping':'BTC-residual log return is a proxy for asset-specific shock; (2*taker_buy_quote_volume/quote_volume-1) proxies aggressor balance, not net capital inflow.',
 'competing_explanation':'Post-shock taker flow may signal exhausted demand, temporary pressure, or contemporaneous price response rather than later continuation.',
 'novel_prediction':'Among shocks with similar magnitude, pressure aligned with shock direction predicts higher subsequent shock-signed open-to-open returns than opposing pressure.',
 'minimal_test':{'batch_id':'residual_shock_flow_20261102','candidate':'tanh(shock/2)*(1+0.75*sign(shock)*three-day quote-weighted taker imbalance)',
  'controls':['bounded signed shock','three-day taker imbalance'],'direction':1,'rebalance_days':1,'groups':5,'is':'2024-01-01..2025-12-31',
  'event_support':'abs(shock)>=1 historical residual sigma; >=5 aligned and >=5 opposed observations per date; at least 60 dates for interpretable contrast',
  'mechanism_contrast':'mean shock-signed next-open return in aligned minus opposed state; 95% circular 14-calendar-day block bootstrap, 999 resamples, seed 1049',
  'comparison':'matched-support candidate and each control daily Spearman IC; state contrast is diagnostic, not admission',
  'budget':'one formal rb1 candidate; two matched control comparisons and one state contrast; if cost-wear trigger, same candidate rb3 and rb5, max 3 distinct formal IS candidates/horizons, no sign search',
  'decision':'whole eligible universe, not event-only mask; OOS only after all IS gates; no post-result change'},
 'source_and_transfer':'Previous 5m residual upside-jump exhaustion concerns positive-only jump variance and fading late flow, not this two-sided daily shock and post3 aggressor direction; causal transfer unverified.'}
ITER_NOTE={
 'op_type':'add_factor','factor_family':'momentum',
 'hypothesis':'Shock-aligned active trade persistence marks continuing pressure and predicts stronger shock-signed next-open returns than opposing post-event flow.',
 'change':'Use previous residual shock control and weight by three-day quote-volume-weighted taker imbalance aligned with shock.',
 'expected':'Positive cross-sectional direction and positive aligned-minus-opposed state contrast; cost, fast incorporation or exhausted demand may defeat the prediction.',
 'reasoning':'Prior price-only post-shock path had RankIC -0.01477 and no supported positive path contrast; flow measures a separate observable response.'}
TYPE='regular'
META={'factor_name':'residual_shock_flow_confirmation','author':'local','level':'daily','category':'momentum','description':'BTC-residual shock with post-shock active-flow confirmation'}
SETTING={'data_needed':['close','quote_volume','taker_buy_quote_volume'],'universe':'historical_top50','warmup_bars':55,'preprocessing':'mad_rank','params':{'response_days':3},'factor_direction':1}

def components(data_ctx: dict[str,pd.DataFrame]):
    shock,_,_=price_components(data_ctx['close'])
    q=data_ctx['quote_volume'].astype('float64')
    buy=data_ctx['taker_buy_quote_volume'].astype('float64')
    good=(q>0)&(buy>=0)&(buy<=q)&np.isfinite(q)&np.isfinite(buy)
    w=SETTING['params']['response_days']
    weighted=(2*buy.where(good)-q.where(good)).rolling(w,min_periods=w).sum()
    total=q.where(good).rolling(w,min_periods=w).sum()
    flow=weighted.div(total.where(total>0))
    state=np.sign(shock)*flow
    return shock,flow,state

def calc_factor(data_ctx: dict[str,pd.DataFrame]) -> pd.DataFrame:
    shock,_,state=components(data_ctx)
    return shock*(1+.75*state)
