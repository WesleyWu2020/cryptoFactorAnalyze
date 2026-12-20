"""Calendar-matched historical relative returns, known at D close.

Recurring demand is a proxy hypothesis. Historical open-to-open returns end
no later than D; the target calendar weekday belongs to entry D+1, not exit D+2.
"""
import numpy as np
import pandas as pd

TYPE='regular'
META={'factor_name':'calendar_recurrence_factor','author':'local','level':'daily',
      'category':'momentum','description':'Shrunk entry-weekday relative return recurrence versus other weekdays'}
SETTING={'data_needed':['open'],'universe':'historical_top50','context_eligible':True,
         'warmup_bars':183,'preprocessing':'mad_rank','group_tie_policy':'symmetric_fractional',
         'params':{'window_days':182,'min_matched':13,'min_other':78,'prior_count':13,'min_other_members':20},
         'factor_direction':1}
ITER_NOTE={'op_type':'add_factor','factor_family':'calendar',
 'hypothesis':'Coin-specific recurring calendar demand may persist into the next entry weekday; stronger historical matched-day relative returns predict continuation',
 'change':'Trailing182 calendar days of completed open-to-open LOO residual returns, match starting weekday to D+1; shrunk matched-minus-other mean with13/78 support. No selected weekday or sign reversal',
 'expected':'Positive candidate prediction; within positive native calendar premium, candidate rank slope exceeds ordinary same-window residual momentum',
 'evidence_plan_ref':'outputs/factor_mine_calendar_recurrence_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD={'mechanism_id':'calendar_demand_recurrence',
 'proxy_id':'entry_weekday_loo_open_return182_match13_other78_shrink13',
 'actors_and_constraint':'Participants may have recurring weekly allocation or attention schedules. Account identities and actual scheduling are unavailable',
 'payoff_channel':'Repeated relative buying/selling pressure may recur by calendar day; persistence through an entire next-open day is the prediction, not an observed fact',
 'state_and_timing':'At D close only returns ending by open D enter formation. Historical starting weekdays match deterministic entry D+1. Positive native matched premium defines one state',
 'observable_mapping':'Direct calendar and prices; proxy for recurring demand. LOO PIT residual removes equal-weight common movement but not beta, sector, volatility or endogenous membership effects',
 'competing_explanation':'Ordinary residual momentum suffices and calendar conditioning is estimation noise; compare same-support unconditional residual mean',
 'novel_prediction':'Rankings depend on next entry weekday, unlike constant120day weekend-minus-weekday exposure. Distinct from US/Asia contemporaneous flow-price correlation; no winning weekday selected',
 'minimal_test':ITER_NOTE['evidence_plan_ref'],
 'source_and_transfer':'Long et al FRL2020 doi10.1016/j.frl.2020.101566, primary indexed abstract,151cryptos2016-2019 supports past same-weekday cross-sectional continuation; distinct historical sample/spot/universe/costs. FRL2024 doi10.1016/j.frl.2024.105429 reports fragile return seasonality and robust activity seasonality; NAJEF2025 doi10.1016/j.najef.2025.102441 reports heterogeneous calendar effects in eight cryptos. Publisher indexed abstracts/excerpts only; no full-paper replication or established PIT next-open cross-sectional alpha'}
SEMANTIC_PLAN={'event':{'id':'calendar_return_recurrence','statement':'Historical relative returns matched to next entry weekday'},
 'context':None,'qualities':[{'id':'persistence','statement':'Fixed26week history and13observation shrinkage prior'}],
 'direction':{'id':'continuation','statement':'Matched-day historical relative demand continues'},
 'output':{'id':'rank','statement':'Daily cross-sectional ranking'},'fields':['open'],'expected_horizon':'1d',
 'semantic_key':'calendar_return_recurrence|-|persistence|continuation|rank','search_mode':'explore',
 'MECHANISM_CARD':MECHANISM_CARD,'invalidation':'Reject this fixed measurement at original investment gates; relative contrast does not prove absolute alpha or recurring account demand'}


def measurement_components(data_ctx):
    p=SETTING['params'];original=data_ctx['open'].astype(float)
    if original.empty:
        return {k:original.copy() for k in ('candidate','control','state')}
    # A missing date must not turn a return into a multi-day calendar observation.
    calendar=pd.date_range(original.index.min(),original.index.max(),freq='D',name=original.index.name)
    op=original.reindex(calendar)
    eligible=data_ctx['__eligible__'].reindex_like(op).fillna(False).astype(bool)
    previous=op.shift(1)
    good=(eligible&eligible.shift(1,fill_value=False)&np.isfinite(op)&np.isfinite(previous)&(op>0)&(previous>0))
    r=(np.log(op.where(op>0))-np.log(previous.where(previous>0))).where(good)
    x=r.to_numpy();finite=np.isfinite(x);zero=np.where(finite,x,0.)
    n=finite.sum(axis=1)[:,None]-finite
    total=zero.sum(axis=1)[:,None]-zero
    market=np.divide(total,n,out=np.full_like(x,np.nan),where=n>=p['min_other_members'])
    residual=pd.DataFrame(x-market,index=calendar,columns=op.columns)
    window=p['window_days'];count=residual.rolling(window,min_periods=1).count()
    summation=residual.rolling(window,min_periods=1).sum()
    candidate=pd.DataFrame(np.nan,index=calendar,columns=op.columns)
    # An observation at row s starts at s-1. This label is historical metadata,
    # whereas the target weekday is the deterministic calendar day D+1.
    start_weekday=(calendar-pd.Timedelta(days=1)).weekday
    entry_weekday=(calendar+pd.Timedelta(days=1)).weekday
    for weekday in range(7):
        matched=residual.where(pd.Series(start_weekday==weekday,index=calendar),axis=0)
        nm=matched.rolling(window,min_periods=1).count()
        sm=matched.rolling(window,min_periods=1).sum()
        no=count-nm
        supported=(nm>=p['min_matched'])&(no>=p['min_other'])&eligible
        score=(nm/(nm+p['prior_count']))*(sm/nm.replace(0,np.nan)-(summation-sm)/no.replace(0,np.nan))
        rows=entry_weekday==weekday
        candidate.loc[rows]=score.where(supported).loc[rows]
    control=(summation/count.replace(0,np.nan)).where(candidate.notna())
    state=candidate.clip(lower=0)
    return {k:v.reindex(original.index) for k,v in {'candidate':candidate,'control':control,'state':state}.items()}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
