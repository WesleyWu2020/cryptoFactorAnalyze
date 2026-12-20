"""Private measurements for the six preregistered intraday mechanisms.

No input I/O or labels. Calendar-day outputs become observable at UTC day end.
"""
import numpy as np
import pandas as pd

FIELDS = ['open','high','low','close','volume','quote_volume','trade_count',
          'taker_buy_quote_volume']


def panels(ctx, params):
    """Align raw axes, preserve all calendar days, enforce complete coherent days."""
    base=ctx['close']
    if not base.index.is_monotonic_increasing or not base.index.is_unique:
        raise ValueError('5m timestamp index must be unique and increasing')
    arrays={k:ctx[k].reindex(index=base.index,columns=base.columns).to_numpy(float) for k in FIELDS}
    eligible=ctx.get('__eligible__')
    if eligible is None:
        raise ValueError('context_eligible requires __eligible__ bar mask')
    mask=eligible.reindex(index=base.index,columns=base.columns).eq(True).to_numpy()
    days=pd.date_range(base.index.min().normalize(),base.index.max().normalize(),freq='D',name='date')
    result={k:pd.DataFrame(np.nan,index=days,columns=base.columns) for k in ('candidate','control','state')}
    for day in days:
        pos=np.flatnonzero(base.index.normalize()==day)
        expected=pd.date_range(day,periods=params['bars_per_day'],freq='5min')
        if len(pos)!=params['bars_per_day'] or not base.index[pos].equals(expected):
            yield day,None,None,result
            continue
        a={k:v[pos] for k,v in arrays.items()}
        good=np.ones(a['close'].shape,bool)
        for v in a.values(): good &= np.isfinite(v)
        for k in ['open','high','low','close','volume','quote_volume','trade_count']: good &= a[k]>0
        good &= ((a['low']<=np.minimum(a['open'],a['close'])) &
                 (a['high']>=np.maximum(a['open'],a['close'])) &
                 (a['low']<=a['high']))
        b,q=a['taker_buy_quote_volume'],a['quote_volume']
        good &= (b>=0)&(b<=q)
        with np.errstate(invalid='ignore',divide='ignore'):
            vwap=q/a['volume']
            previous=np.concatenate([a['open'][:1],a['close'][:-1]],axis=0)
            a['r']=np.log(a['close']/previous)
            a['f']=2*b/q-1
        tol=params['vwap_tolerance']
        good &= (vwap>=a['low']*(1-tol))&(vwap<=a['high']*(1+tol))
        a['eligible']=mask[pos]&good
        good=good.all(axis=0)&mask[pos].all(axis=0)
        good &= np.std(np.where(np.isfinite(a['r']),a['r'],0),axis=0)>params['epsilon']
        yield day,a,good,result


def volume_segments(q,r,segments):
    """Exact equal cumulative quote-mass buckets with fractional boundary bars.

Returns are allocated linearly in cumulative quote mass inside a boundary
bar; this is an explicit within-bar approximation, not reconstructed trades.
"""
    total=q.sum(); edges=np.linspace(0,total,segments+1)
    end=np.cumsum(q);start=end-q
    overlap=np.maximum(0,np.minimum(end[None,:],edges[1:,None])-np.maximum(start[None,:],edges[:-1,None]))
    fractions=overlap/q[None,:]
    return {'returns':fractions@r,'durations':fractions.sum(axis=1),'quote':overlap.sum(axis=1)}


def partial_corr(x,y,z,epsilon):
    """Day-local descriptive partial correlation, not a predictive fit."""
    if min(np.std(x),np.std(y),np.std(z))<=epsilon: return np.nan
    c=np.corrcoef(np.array([x,y,z]));den=(1-c[0,2]**2)*(1-c[1,2]**2)
    if den<=epsilon: return np.nan
    return float(np.clip((c[0,1]-c[0,2]*c[1,2])/np.sqrt(den),-1,1))
