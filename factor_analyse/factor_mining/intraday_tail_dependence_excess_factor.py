"""Daily intrabar downside diversification-loss proxy, averaged over20days.

Uses complete closed UTC5m days, not daily-return crash coefficients. The
fractional empirical convention has finite-sample bias; no calibrated crash
probability, causal risk price or account identity is claimed.
"""
from copy import deepcopy
import numpy as np
import pandas as pd
from factor_analyse.factor_mining.tail_dependence_excess_factor import pair_statistics,MECHANISM_CARD as DAILY_CARD
TYPE='regular'
META={'factor_name':'intraday_tail_dependence_excess_factor','author':'local','level':'daily',
      'category':'risk','description':'20day mean intrabar finite lower-tail dependence excess over Gaussian rank reference'}
SETTING={'data_needed':['open','high','low','close','quote_volume','trade_count'],
         'data_frequency':'5m','intraday_window_minutes':1440,'context_eligible':True,
         'universe':'historical_top50','warmup_bars':20,'preprocessing':'mad_rank',
         'group_tie_policy':'symmetric_fractional','factor_direction':1,
         'params':{'bars_per_day':288,'min_other_members':20,'tail_probability':.10,'smoothing_days':20}}
ITER_NOTE={'op_type':'add_factor','factor_family':'systematic_tail_risk',
 'hypothesis':'Persistent intraday loss of diversification beyond Gaussian rank association may require compensation after next open; crowding, model error and already-priced risk can instead dominate',
 'change':'Daily full288 valid5m withinbar logreturn own/LOOmarket tail10pct excess; mean20calendar days. Raw-tail matched control and native positive excess state. Daily252/min200 proxy retained as coverageblocked, not relaxed',
 'expected':'Positive next-open prediction and candidate-minus-raw-tail slope within native positive excess; finite relative observational evidence only, no causal riskprice',
 'evidence_plan_ref':'outputs/factor_mine_intraday_tail_dependence_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD=deepcopy(DAILY_CARD)
MECHANISM_CARD.update({'proxy_id':'intrabar_ltd10_excess_gaussian_rank288_mean20_loo20',
 'payoff_channel':'20day persistence of intrabar joint-loss structure could proxy persistent diversification risk requiring compensation. No premise that intrabar return continuation survives nextopen; riskpricing translation is unproven',
 'state_and_timing':'Complete288 closedUTC5m bars/day, own/currentday PITquality and >=20others eachbar. Mean20fullcalendar days. Known afterDclose, enterD+1open',
 'observable_mapping':'Within5m log(close/open), own/LOOequalweight market finite10pct fractional ranktail mass, minus Gaussian normal-score reference. No betweenbar gap returns. Intraday relative extremes are not daily market crashes or asymptotic taildependence',
 'finite_sample_limit':'Everyvalidday has n288 paired bars: fractionalempirical convention creates finite interpolation bias (identicalmargins L<1 even whenG1); rankties/model error remain. Bars are dependent, not extra independent dailyreturn samples',
 'competing_explanation':'Raw intrabar tailassociation alone explains prediction; Gaussian adjustment isnoise. RawL matchedcontrol necessary; beta/volatility/crowding/confounds not allremoved',
 'novel_prediction':'Nonlinear intrabar co-loss structure, unlike signedflow arrangement, daily conditionalbeta, ownjump lottery or 252day copula measurement blocked by historical PIT support',
 'minimal_test':ITER_NOTE['evidence_plan_ref']})
SEMANTIC_PLAN={'event':{'id':'lower_tail_dependence','statement':'Intrabar finite lower-tail co-occurrence beyond Gaussian rank reference'},
 'context':None,'qualities':[{'id':'persistence','statement':'20fullcalendar days of intraday dependence'}],
 'direction':{'id':'premium','statement':'Compensation for persistent intrabar diversification loss'},
 'output':{'id':'rank','statement':'Daily cross-sectional excess score'},'fields':SETTING['data_needed'],
 'expected_horizon':'1d','search_mode':'explore','semantic_key':'lower_tail_dependence|-|persistence|premium|rank',
 'MECHANISM_CARD':MECHANISM_CARD,'invalidation':'Fixedproxy failure does not reject all nonlinear downside relationships. Inherit downside_state_risk_compensation history and sharedtest exposure'}
DATA_PLAN={'input_mode':'raw_5m_to_daily','source':'provider rawclosed5m matrices',
 'source_snapshot_ref':'outputs/factor_mine_intraday_tail_dependence_20261022/source_availability.json',
 'source_bar_frequency':'5m','output_frequency':'daily','bar_scope_utc':'D[00:00,24:00), exactly288closedbars',
 'signal_available_at':'after allD barsclose and20calendar dependenciesavailable','execution':'D+1open, frozen dailyaccountcosts',
 'window_units':{'tail':'10pct of288withinbarreturns eachUTCday','smoothing':'20calendar days'},
 'quality_policy':'All6inputs finite; positiveOHLC/quote/trades; coherent high/low; all288 ownPITeligible and >=20validothers eachbar; providerexclusions preserved. Missing invalidatesday and affected20calendar windows; nofill',
 'aggregation_version':'intrabar_tail_excess_v1','limits':'Withinbarclose/open excludesbetweenbar gaps; finitefractional estimator, no asymptotic dailycrashprobability or identity; bars not independentaccount observations'}


def measurement_components(data_ctx):
    first=data_ctx['close'];idx,cols=first.index,first.columns
    if not idx.is_unique or not idx.is_monotonic_increasing:raise ValueError('5m index must be unique and increasing')
    days=pd.date_range(idx.min().normalize(),idx.max().normalize(),freq='D',name='date') if len(idx) else pd.DatetimeIndex([],name='date')
    daily={k:pd.DataFrame(np.nan,index=days,columns=cols) for k in ('candidate','control')}
    if not len(idx):return {**daily,'state':daily['candidate'].copy()}
    arrays={k:(data_ctx[k] if data_ctx[k].index.equals(idx) and data_ctx[k].columns.equals(cols) else data_ctx[k].reindex_like(first)).to_numpy(dtype=float,copy=False) for k in SETTING['data_needed']}
    eligible=data_ctx['__eligible__'].reindex_like(first).eq(True).to_numpy()
    codes,_=pd.factorize(idx.normalize(),sort=False);starts=np.r_[0,np.flatnonzero(np.diff(codes))+1];stops=np.r_[starts[1:],len(idx)]
    p=SETTING['params']
    for start,stop in zip(starts,stops):
        day=idx[start].normalize();grid=pd.date_range(day,periods=p['bars_per_day'],freq='5min')
        if stop-start!=p['bars_per_day'] or not idx[start:stop].equals(grid):continue
        op,hi,lo,cl,q,tr=[arrays[k][start:stop] for k in SETTING['data_needed']]
        good=eligible[start:stop].copy()
        for v in (op,hi,lo,cl,q,tr):good &= np.isfinite(v)&(v>0)
        good &= (hi>=np.maximum(op,cl))&(lo<=np.minimum(op,cl))&(hi>=lo)
        r=np.full(op.shape,np.nan)
        with np.errstate(divide='ignore',invalid='ignore'):
            r[good]=np.log(cl[good])-np.log(op[good])
        valid=np.isfinite(r);counts=valid.sum(axis=1);totals=np.nansum(r,axis=1)
        row=daily['candidate'].index.get_loc(day)
        for j in np.flatnonzero(valid.all(axis=0)):
            others=counts-1
            if np.any(others<p['min_other_members']):continue
            market=(totals-r[:,j])/others
            s=pair_statistics(r[:,j],market,p['tail_probability'])
            daily['candidate'].iat[row,j]=s['excess'];daily['control'].iat[row,j]=s['tail']
    n=p['smoothing_days'];result={k:v.rolling(n,min_periods=n).mean() for k,v in daily.items()}
    result['state']=result['candidate'].clip(lower=0.)
    return result


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
