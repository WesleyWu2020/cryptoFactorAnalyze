"""Directional aggressive flow times realized BUY/SELL VWAP separation.

The two average prices occur at different transactions/times. Their difference
is not a quoted/effective spread, causal price impact, or observed trader skill.
"""
import numpy as np
import pandas as pd

TYPE='regular'
META={'factor_name':'aggressor_price_pressure_factor','author':'local','level':'daily',
      'category':'order_flow','description':'Mean20 signed base flow times log buy/sell VWAP separation'}
SETTING={'data_needed':['volume','quote_volume','taker_buy_base_volume','taker_buy_quote_volume','high','low'],
         'universe':'historical_top50','context_eligible':True,'warmup_bars':21,
         'preprocessing':'mad_rank','factor_direction':-1,
         'params':{'window':20,'price_relative_tolerance':1e-8}}
ITER_NOTE={
 'op_type':'add_factor','factor_family':'order_flow',
 'hypothesis':'Relatively high execution prices on the volume-dominant side may proxy transient price allocation/overpricing and predict lower next-open returns; not unconditional signed-demand reversal',
 'change':'Mean20 of (2buybase/totalbase-1)*log(buyVWAP/sellVWAP); negative separations retained. Compare same-mask signed flow times daily log range',
 'expected':'Negative next-open rank prediction; within positive mean separation, candidate has stronger negative rank-return slope than range-weighted flow. Side relabeling invariance prevents interpreting this as a general signed-demand measure',
 'evidence_plan_ref':'outputs/factor_mine_aggressor_pressure_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD={
 'mechanism_id':'taker_flow_pressure_response','proxy_id':'signed_base_flow_x_two_side_realized_vwap_loggap_mean20',
 'actors_and_constraint':'Aggressive traders may chase rising prices or sell into low prices; temporary preference/liquidity shocks can move price. Investor identity, inventory and beliefs unobserved',
 'payoff_channel':'Reversal after transient directional demand may reward opposing pressure; negative separation may indicate contrarian execution. Persistence through next-open remains unproven',
 'state_and_timing':'Twenty fully observed PITeligible calendar days, computed after UTCdayclose; enterD+1open. Native positive mean separation defines diagnostic state',
 'observable_mapping':'Base/quote totals recover actual sideVWAPs; side-price separation and signed volume observed. Cross-time VWAPgap is only a pressure proxy, not a synchronous spread or markout',
 'competing_explanation':'Ordinary amplitude-weighted flow or volume-price allocation explains score; f*g is invariant to side relabeling and equals abs(f)*log(dominant-side VWAP/other-side VWAP). Positive g opposes flow, negative g follows it; mean g positive does not constrain every daily g. No uniquely identified signed shock, reversal or trader skill',
 'novel_prediction':'Two-sided realized transaction-price allocation may improve negative prediction beyond range-weighted signed flow; different from old5dflow*Amihud and asymmetric OLS impact slopes',
 'minimal_test':ITER_NOTE['evidence_plan_ref'],
 'source_and_transfer':'Binance official kline schema supplies both taker base/quote volumes. Order flow and cryptocurrency returns2026 doi10.1016/j.finmar.2026.101047 discusses transitory pressure vs information. Proposed daily interaction is inference, not published local validation'}
SEMANTIC_PLAN={
 'event':{'id':'taker_imbalance+aggressor_vwap_separation','statement':'Signed net aggression interacted with side transaction-price allocation'},
 'context':None,'qualities':[{'id':'persistence','statement':'Full20day mean'}],
 'direction':{'id':'regime_split','statement':'With direction-1, positive daily g opposes flow and negative g follows flow; only relative price-allocation prediction is tested'},
 'output':{'id':'rank','statement':'Cross-sectional daily pressure score'},
 'fields':SETTING['data_needed'],'expected_horizon':'1d','search_mode':'explore',
 'semantic_key':'taker_imbalance+aggressor_vwap_separation|-|persistence|regime_split|rank',
 'MECHANISM_CARD':MECHANISM_CARD,
 'invalidation':'Failed gates reject fixed proxy; relative range-flow contrast does not refute or identify all pressure-response mechanisms'}


def measurement_components(data_ctx):
    original=data_ctx['volume'].index
    calendar=pd.date_range(original.min(),original.max(),freq='D',name=original.name) if len(original) else original
    frames={k:data_ctx[k].reindex(index=calendar,columns=data_ctx['volume'].columns).astype(float)
            for k in SETTING['data_needed']}
    v,q,b,bq,h,l=[frames[k] for k in SETTING['data_needed']]
    eligible=data_ctx['__eligible__'].reindex_like(v).fillna(False).astype(bool)
    good=eligible.copy()
    for frame in frames.values():good &= np.isfinite(frame)
    good &= (v>0)&(q>0)&(b>0)&(b<v)&(bq>0)&(bq<q)&(h>=l)&(l>0)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        pb=bq/b.where(good);ps=(q-bq)/(v-b).where(good)
        flow=2*b/v.where(good)-1
    tolerance=SETTING['params']['price_relative_tolerance']
    good &= (np.isfinite(pb)&np.isfinite(ps)&(pb>0)&(ps>0)
             &(pb>=l*(1-tolerance))&(pb<=h*(1+tolerance))
             &(ps>=l*(1-tolerance))&(ps<=h*(1+tolerance)))
    gap=(np.log(pb.where(good))-np.log(ps.where(good))).where(good)
    amplitude=(np.log(h.where(good))-np.log(l.where(good))).where(good)
    flow=flow.where(good)
    n=SETTING['params']['window']
    candidate=(flow*gap).rolling(n,min_periods=n).mean()
    control=(flow*amplitude).rolling(n,min_periods=n).mean().where(candidate.notna())
    state=gap.rolling(n,min_periods=n).mean().clip(lower=0).where(candidate.notna())
    return {k:x.reindex(original) for k,x in {'candidate':candidate,'control':control,'state':state,
            'daily_gap':gap,'daily_flow':flow}.items()}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
