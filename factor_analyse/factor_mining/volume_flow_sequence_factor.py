"""Daily signed-flow sequence in exact quote-mass time; no investor identities.

The comparator holds the final three bucket values fixed and averages only
the ordering of earlier values. It is descriptive, not a randomized market.
"""
import numpy as np
import pandas as pd
from factor_analyse.factor_mining._intraday_sequence import volume_segments

TYPE='regular'
META={'factor_name':'volume_flow_sequence_factor','author':'local','level':'daily',
      'category':'order_flow','description':'Five-day mean signed tail flow times volume-bucket adjacent product'}
SETTING={'data_needed':['quote_volume','taker_buy_quote_volume','trade_count'],
         'data_frequency':'5m','intraday_window_minutes':1440,'context_eligible':True,
         'universe':'historical_top50','warmup_bars':5,'preprocessing':'mad_rank','factor_direction':1,
         'params':{'buckets':12,'tail_buckets':3,'smoothing_days':5,'bars_per_day':288,
                   'roundoff_tolerance':64*np.finfo(float).eps}}
ITER_NOTE={'op_type':'add_factor','factor_family':'order_flow',
 'hypothesis':'Serially persistent signed execution aligned with recent pressure may continue beyond next open; alternating flow may instead reverse it. Predictable flow need not imply predictable returns',
 'change':'Twelve equal quote-mass buckets with fractional5m boundaries; mean5(tail3 flow*adjacent product), versus exact prefix9-permutation expectation holding tail3 fixed',
 'expected':'Positive next-open candidate rank prediction and candidate-minus-permutation-control slope in native positive serial-excess state; no causal/order-splitting identification',
 'evidence_plan_ref':'outputs/factor_mine_volume_sequence_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD={'mechanism_id':'persistent_order_flow_information',
 'proxy_id':'quoteclock12_tail3_adjacentproduct_vs_prefix9perm_mean5',
 'actors_and_constraint':'Traders may execute directional demand gradually; accounts/metaorders and herding unobserved. Serial flow only a proxy, not proof of informed splitting',
 'payoff_channel':'Incomplete demand execution could leave return continuation afterD+1open; liquidity adaptation or already-completed impact can remove it',
 'state_and_timing':'FullUTCday closed288bars, then trailing5calendar mean. Native serial excess positive; executeD+1open. Equalmass clock requires full day and is not an online minute signal',
 'observable_mapping':'Observed taker buy/sell quote imbalance in equal quote-mass buckets. Signed mass inside a5m boundarybar assumed uniform; sequence of individual trades unavailable',
 'competing_explanation':'Bucket imbalance distribution/level and final pressure explain signal; exact prefix-permutation comparator preserves those while removing prefix order. Diurnal structure, price timing, all volatility confounds and causal effects remain unknown',
 'novel_prediction':'Temporal arrangement of signedflow may improve prediction beyond the same prefix values and identical final3pressure; unlike unsigned VWAP allocation or squared-return clustering',
 'minimal_test':ITER_NOTE['evidence_plan_ref'],
 'source_and_transfer':'Toth/Palit/Lillo/Farmer2015 doi10.1016/j.jedc.2014.10.007 member-level equity persistence; Lillo/Mike/Farmer2005 long-memory theory. No memberIDs here; no established crypto daily-return transfer'}
SEMANTIC_PLAN={'event':{'id':'volume_clock_structure+taker_imbalance','statement':'Signed flow temporal arrangement in equal quote-mass time'},
 'context':None,'qualities':[{'id':'persistence','statement':'Adjacent bucket dependence and5calendar smoothing'}],
 'direction':{'id':'continuation','statement':'Follow signed tail pressure when adjacent products positive; alternating products can reverse it'},
 'output':{'id':'rank','statement':'One daily cross-sectional signed score'},'fields':SETTING['data_needed'],
 'expected_horizon':'1d','search_mode':'explore',
 'semantic_key':'volume_clock_structure+taker_imbalance|-|persistence|continuation|rank',
 'MECHANISM_CARD':MECHANISM_CARD,'invalidation':'Investment failures reject fixed proxy; relative sequence contrast does not prove informed trading or all order-flow mechanisms'}
DATA_PLAN={'input_mode':'raw_5m_to_daily','source':'provider supplied raw5m matrices',
 'source_snapshot_ref':'outputs/factor_mine_volume_sequence_20261022/source_availability.json',
 'source_bar_frequency':'5m','output_frequency':'daily','bar_scope_utc':'D[00:00,24:00), exactly288closedbars',
 'signal_available_at':'after D23:59:59.999UTC, all trailing dependency available',
 'execution':'D+1open, rb1primary; registeredcostbranch only',
 'window_units':{'bucket':'1/12 of D totalquote','tail':'last3buckets','smoothing':'5calendar days'},
 'quality_policy':'All3requiredfields finite,quote/tradespositive,buy in[0,q],all288PITeligible; providerexclusions preserved. No missing fill. Flow-only does not independently certify unrequested OHLC; H5 execution unchanged',
 'aggregation_version':'signed_quote_sequence_v1_fractional_boundary',
 'boundary_approximation':'Within5m signedquote proportional to boundary fraction; no reconstructed individual trades or online quota known'}


def bucket_imbalances(quote,buy,buckets):
    q,b=np.asarray(quote,float),np.asarray(buy,float)
    invalid=np.full(buckets,np.nan)
    if (q.ndim!=1 or q.shape!=b.shape or not len(q) or not np.isfinite(q).all()
        or not np.isfinite(b).all() or np.any(q<=0) or np.any(b<0) or np.any(b>q)):
        return invalid
    scaled=q/q.max()
    if np.any(scaled<=0):return invalid
    # Reuse linear quote-overlap allocation with signed quote mass as payload.
    mass=volume_segments(scaled,scaled*(2*(b/q)-1),buckets)
    with np.errstate(divide='ignore',invalid='ignore'):
        z=mass['returns']/mass['quote']
    if not np.isfinite(z).all() or np.any(np.abs(z)>1+SETTING['params']['roundoff_tolerance']):return invalid
    return np.clip(z,-1.,1.)


def sequence_statistics(z,tail_buckets):
    z=np.asarray(z,float);m=len(z)-tail_buckets
    if m<2 or tail_buckets<1 or not np.isfinite(z).all():return (np.nan,)*4
    a=float(np.mean(z[:-1]*z[1:]));prefix=z[:m];tail=z[m:]
    pair=(prefix.sum()**2-np.dot(prefix,prefix))/(m*(m-1))
    expected=float(((m-1)*pair+prefix.mean()*tail[0]+np.dot(tail[:-1],tail[1:]))/(len(z)-1))
    excess=a-expected
    if abs(excess)<=SETTING['params']['roundoff_tolerance']:
        expected=a;excess=0.
    return a,expected,float(tail.mean()),float(excess)


def measurement_components(data_ctx):
    q=data_ctx['quote_volume'];idx=q.index;cols=q.columns
    if not idx.is_unique or not idx.is_monotonic_increasing:raise ValueError('5m index must be unique and increasing')
    days=pd.date_range(idx.min().normalize(),idx.max().normalize(),freq='D',name='date') if len(idx) else pd.DatetimeIndex([],name='date')
    daily={k:pd.DataFrame(np.nan,index=days,columns=cols) for k in ('candidate','control','state')}
    if not len(idx):return daily
    arrays={k:(data_ctx[k] if data_ctx[k].index.equals(idx) and data_ctx[k].columns.equals(cols)
               else data_ctx[k].reindex_like(q)).to_numpy(dtype=float,copy=False) for k in SETTING['data_needed']}
    eligible=data_ctx['__eligible__'].reindex_like(q).eq(True).to_numpy()
    codes,_=pd.factorize(idx.normalize(),sort=False)
    starts=np.r_[0,np.flatnonzero(np.diff(codes))+1];stops=np.r_[starts[1:],len(idx)]
    p=SETTING['params']
    for start,stop in zip(starts,stops):
        day=idx[start].normalize();expected=pd.date_range(day,periods=p['bars_per_day'],freq='5min')
        if stop-start!=p['bars_per_day'] or not idx[start:stop].equals(expected):continue
        x,b,t=[arrays[k][start:stop] for k in SETTING['data_needed']]
        good=(np.isfinite(x)&np.isfinite(b)&np.isfinite(t)&(x>0)&(t>0)&(b>=0)&(b<=x)&eligible[start:stop]).all(axis=0)
        row=daily['candidate'].index.get_loc(day)
        for j in np.flatnonzero(good):
            z=bucket_imbalances(x[:,j],b[:,j],p['buckets'])
            a,e,tail,excess=sequence_statistics(z,p['tail_buckets'])
            if not np.isfinite(a+e+tail+excess):continue
            daily['candidate'].iat[row,j]=tail*a
            daily['control'].iat[row,j]=tail*e
            daily['state'].iat[row,j]=excess
    n=p['smoothing_days']
    result={k:v.rolling(n,min_periods=n).mean() for k,v in daily.items()}
    result['state']=result['state'].clip(lower=0)
    return result


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
