"""Point-in-time cross-venue E ablations on group-specific common coverage."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic, normalize
from scripts import align_cmc50_e_inputs as align
from scripts import attribute_cmc50_e_inputs as a

r=a.r
OUT=Path('outputs/cmc50_cross_venue_e')
GROUPS=('funding_spread','oi_growth_spread','bybit_account_ratio')
ARMS=('A2','A2+E frozen','A2+E matched refit','A2+E+source')
DATE_MS=86_400_000
HOUR_MS=3_600_000
EPS=1e-12


def daily_events(frame, field, method):
    raw=frame[['event_time_ms','available_at_ms','binance_symbol',field]].copy()
    raw[field]=pd.to_numeric(raw[field],errors='coerce').astype(float)
    raw['day_id']=raw.event_time_ms//DATE_MS
    if method=='hour23':
        raw=raw[raw.event_time_ms.mod(DATE_MS).eq(23*HOUR_MS)].copy()
    allowed=raw.available_at_ms.le((raw.day_id+1)*DATE_MS)
    checked=dict(rows=len(raw),late=int((~allowed).sum()))
    assert raw.available_at_ms.ge(raw.event_time_ms).all()
    return raw.loc[allowed],checked


def gather(store,columns):
    data={}
    records=[]
    sources=[
        ('binance_funding','binance','funding','funding_rate','sum'),
        ('bybit_funding','bybit','funding','funding_rate','sum'),
        ('bybit_oi','bybit','oi_1h','oi','hour23'),
        ('bybit_ratio','bybit','ratio_1d','buy_ratio','last'),
    ]
    args=dict(universe='CMC50',instruments=list(columns),start='2024-01-01',end=r.END+r.DAY)
    for key,venue,dataset,field,rule in sources:
        fields=[field,'sell_ratio'] if key=='bybit_ratio' else [field]
        result=store.read(**args,venue=venue,dataset=dataset,fields=fields)
        frame=result.data
        if key=='bybit_ratio':
            good=frame.buy_ratio.between(0,1)&frame.sell_ratio.between(0,1)&frame.sell_ratio.gt(0)
            good &= (frame.buy_ratio+frame.sell_ratio).sub(1).abs().le(.005)
            frame=frame.assign(account_ratio=frame.buy_ratio.div(frame.sell_ratio).where(good))
            field='account_ratio'
        data[key],stats=daily_events(frame,field,rule)
        records.append(dict(source=key,**stats))
        print('read',key,stats,flush=True)
    frames=[]
    for symbol in columns:
        bar=store.read_native(venue='binance',dataset='metrics_5m',instruments=symbol,
            start='2024-01-01',end=r.END+r.DAY,fields=['oi'])
        bar['binance_symbol']=symbol
        raw,stats=daily_events(bar,'oi','hour23')
        frames.append(raw)
        records.append(dict(source='binance_oi',symbol=symbol,**stats))
    data['binance_oi']=pd.concat(frames,ignore_index=True)
    pd.DataFrame(records).to_csv(OUT/'availability_source_audit.csv',index=False)
    return data


def wide(frame,value,dates,columns,mode='last'):
    keys=['day_id','binance_symbol']
    if mode=='sum':
        values=frame.groupby(keys)[value].sum(min_count=1)
    else:
        assert not frame.duplicated(keys).any()
        values=frame.set_index(keys)[value]
    panel=values.unstack()
    panel.index=pd.to_datetime(panel.index,unit='D')
    return panel.reindex(index=dates,columns=columns).astype(float)


def identity_grid(dates,columns):
    m=pd.read_hdf(r.H5,'/meta/symbol_mapping',mode='r')
    confirmed=m[m.status.str.startswith('matched')]
    out=pd.DataFrame(np.nan,index=dates,columns=columns)
    for x in confirmed.itertuples(index=False):
        if x.binance_symbol not in out:
            continue
        begin=pd.Timestamp(x.segment_start_utc).ceil('D')
        end=pd.Timestamp(x.segment_end_utc).floor('D')
        if begin<end:
            out.loc[begin:end-r.DAY,x.binance_symbol]=float(x.bybit_instrument_id)
    return out


def feature_panels(data,identity,dates,columns):
    bf=wide(data['binance_funding'],'funding_rate',dates,columns,'sum')
    yf=wide(data['bybit_funding'],'funding_rate',dates,columns,'sum')
    bo=wide(data['binance_oi'],'oi',dates,columns)
    yo=wide(data['bybit_oi'],'oi',dates,columns)
    stable=identity.notna()
    for n in range(1,8):
        stable &= identity.eq(identity.shift(n))
    ratio=wide(data['bybit_ratio'],'account_ratio',dates,columns)
    return dict(funding_spread=bf.sub(yf).where(identity.notna()),
        oi_growth_spread=(np.log(bo.where(bo.gt(0))).diff(7)-np.log(yo.where(yo.gt(0))).diff(7)).where(stable),
        bybit_account_ratio=ratio.where(ratio.ge(0)&identity.notna()))


def cutoff_audit(data,identity,features,dates,columns):
    checks=[]
    for day in ['2024-12-31','2025-12-31','2026-09-30']:
        end=pd.Timestamp(day)
        decision=(end+r.DAY).value//1_000_000
        prefix={k:x.loc[x.available_at_ms.le(decision)&x.event_time_ms.lt(decision)] for k,x in data.items()}
        fit=feature_panels(prefix,identity.loc[:end],dates[dates<=end],columns)
        for key in GROUPS:
            pd.testing.assert_frame_equal(features[key].loc[:end],fit[key],check_exact=True)
            checks.append(dict(cutoff=day,feature=key,compared_finite=int(fit[key].count().sum()),
                               max_abs_diff=0,mask_diff=0))
    pd.DataFrame(checks).to_csv(OUT/'cutoff_validation.csv',index=False)


def fit_group(api,ctx,fixed,labels,eligible,regimes,feature,config,name):
    mask=eligible&feature.notna()
    # Decision-day availability and breadth only. Forward labels never govern trade coverage.
    mask=mask&mask.sum(axis=1).ge(10).to_numpy()[:,None]
    p=align.panel_for(api,{**ctx},fixed,mask,labels.where(mask))
    added=api._cross_rank(feature.to_numpy(),p.eligible)
    p.X=np.concatenate([p.X,added[:,:,None]],axis=-1)
    orig=np.full(p.eligible.shape,np.nan)
    extended=orig.copy()
    records=[]
    for f in pd.read_csv(r.OLD/'fits.csv').itertuples(index=False):
        q=pd.Period(f.quarter,freq='Q')
        train=np.flatnonzero((p.dates>=pd.Timestamp('2024-01-01'))&(p.dates<=pd.Timestamp(f.train_end))
                           &((p.eligible&np.isfinite(p.y)).sum(axis=1)>=2))
        assert len(train)>0 and p.dates[train[-1]]+6*r.DAY<=q.start_time
        test=p.dates[(p.dates>=q.start_time)&(p.dates<=min(q.end_time,r.END))]
        X,y,codes,weights,info=api.training_weights(p,train,regimes)
        base=[p.names.index(x) for x in f.features.split(',')]
        test_rows=p.dates.isin(test)
        for ids,destination in [(base,orig),([*base,p.X.shape[-1]-1],extended)]:
            model=api._estimator('gbdt',config,codes)
            model.fit(X[:,ids],y,sample_weight=weights)
            destination[test_rows]=api.predict(model,p,ids,test)[test_rows]
        records.append(dict(group=name,quarter=f.quarter,
                            train_rows=len(y),train_dates=len(train),last_label_exit=str((p.dates[train[-1]]+6*r.DAY).date()),
                            score_days=int(mask.loc[test].any(axis=1).sum()),score_cells=int(mask.loc[test].sum().sum()),
                            median_coins=float(mask.loc[test].sum(axis=1).median())))
    empty=lambda x:pd.DataFrame(x,index=mask.index,columns=mask.columns).loc[r.START:r.END]
    return mask,empty(orig),empty(extended),records


def interval(x,width,seed=20261215):
    x=x.dropna().to_numpy()
    rng=np.random.default_rng(seed)
    starts=rng.integers(len(x),size=(4000,(len(x)+width-1)//width))
    picks=((starts[...,None]+np.arange(width))%len(x)).reshape(4000,-1)[:,:len(x)]
    lo,hi=np.quantile(x[picks].mean(axis=1),[.05,.95])
    return float(x.mean()),float(lo),float(hi),len(x)


def simulate(task):
    name,offset,scores,opens,events,quality,settlement,labels,execution=task
    p=r.resolve_profile('perp_1d',{'rebalance_days':5,**execution})
    p=replace(p,anchor_date=str((pd.Timestamp(p.anchor_date)+offset*r.DAY).date()))
    dates=opens.index
    t=dates+p.signal_delay_days*r.DAY
    days=dates[((t-pd.Timestamp(p.anchor_date)).days%5==0)&(t+5*r.DAY<=r.END)]
    ledger,ics={},{}
    for arm in ARMS:
        s=scores[arm]
        co,n=daily_ic(s.loc[days].to_numpy(),labels.loc[days].to_numpy(),rank=True)
        ics[arm]=pd.Series(np.where(n>=8,co,np.nan),index=days)
        weights=r.target_weights(s,p)['long_short'].loc[days].fillna(0).reindex(dates)
        weights.loc[days[-1]+5*r.DAY]=0
        result=r.run_target_backtest(weights,opens,events,quality,p,signal_start=days[0],signal_end=days[-1],
               scenario_names=('all_costs',),force_exit_on_missing_open=True,settlement_prices=settlement)
        assert result['status']=='complete',(name,offset,arm,result['diagnostics'])
        book=result['scenarios']['all_costs']
        assert book['positions'].loc['2025-01-06':,a.FTM].eq(0).all()
        ledger[arm]=book['ledger']['return']*10000
    pnl=pd.DataFrame(ledger)
    ic=pd.DataFrame(ics)
    pnl.to_csv(OUT/f'{name}_{offset}_daily_net.csv',index_label='date')
    ic.to_csv(OUT/f'{name}_{offset}_daily_ic.csv',index_label='date')
    paired={(metric,base):values[ARMS[-1]]-values[base] for metric,values in
            [('net_bp',pnl),('rank_ic',ic)] for base in ARMS[:-1]}
    pd.DataFrame(paired).to_csv(OUT/f'{name}_{offset}_daily_paired.csv',index_label='date')
    metrics=[]
    for what,values,width in [('net_bp',pnl,10),('rank_ic',ic,2)]:
        values=values.dropna()
        for arm in ARMS:
            metrics.append(dict(group=name,offset=offset,metric=what,comparison='level',arm=arm,baseline='',
                               mean=values[arm].mean(),n=len(values),
                               compound_net_pct=((1+values[arm]/10000).prod()-1)*100 if what=='net_bp' else np.nan))
        for base in ARMS[:-1]:
            mean,low,high,n=interval(values[ARMS[-1]]-values[base],width)
            metrics.append(dict(group=name,offset=offset,metric=what,comparison='paired',arm=ARMS[-1],baseline=base,
                               mean=mean,low90=low,high90=high,n=n))
    print('finished',name,offset,flush=True)
    return metrics


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads(a.CONFIG.read_text())
    protocol=json.loads((r.OLD/'protocol.json').read_text())
    aligned=Path('outputs/cmc100_h5_e_alignment/aligned_e_scores.parquet')
    protected=[r.H5,r.ORIGINAL,a.CONFIG,a.PROJECTION,a.SHORT,r.OLD/'fits.csv',aligned]
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    assert r.sha(r.H5)==json.loads((r.H5.parent/'manifest.json').read_text())['sha256']
    assert r.sha(a.PROJECTION)==json.loads((a.RECOVERY/'feature_projection_manifest.json').read_text())['sha256']
    assert r.sha(a.CONFIG)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    assert r.sha(a.SHORT)=='8504f34c74e1b60c5b542461cfc1afd410296b99f97d328c6c4275627657323b'
    old,new,fixed,eligible,events,quality,_=a.native_inputs()
    dates,columns=eligible.index,eligible.columns
    reader=r.ResearchStore(r.H5)
    cache=OUT/'native_daily_inputs'
    cache_meta=cache/'receipt.json'
    if cache_meta.exists() and json.loads(cache_meta.read_text())=={'snapshot_sha256':r.sha(r.H5)}:
        raw={p.stem:pd.read_parquet(p) for p in sorted(cache.glob('*.parquet'))}
    else:
        raw=gather(reader,columns)
        cache.mkdir(exist_ok=True)
        for key,frame in raw.items():
            frame.to_parquet(cache/f'{key}.parquet',index=False)
        cache_meta.write_text(json.dumps({'snapshot_sha256':r.sha(r.H5)}))
    ids=identity_grid(dates,columns)
    features=feature_panels(raw,ids,dates,columns)
    cutoff_audit(raw,ids,features,dates,columns)
    pd.concat(features,axis=1).to_parquet(OUT/'daily_features.parquet')
    print('availability and cutoff passed',flush=True)
    api=a.registered_definitions()
    common_open,_=align.common_open_at_day_end(old['open'],new['open'],reader)
    regimes=api.causal_regimes(common_open)
    source_labels=[r.make_labels(z['open'].where(z['open'].gt(0)),5).where(eligible) for z in (old,new)]
    labels=source_labels[0].where(source_labels[1].notna())
    pd.testing.assert_frame_equal(labels,source_labels[1].where(source_labels[0].notna()),check_exact=True)
    a2=a.point_a2(new,fixed,eligible,json.loads(a.SHORT.read_text()))
    frozen_e=pd.read_parquet(aligned)['common_sample','h5'].reindex_like(a2)
    frozen_mask=eligible.loc[r.START:r.END].to_numpy()
    assert frozen_e.notna().equals(eligible.loc[r.START:r.END])
    frozen_overlay=pd.DataFrame(normalize(a2.to_numpy()+protocol['weight']*
                                  normalize(frozen_e.to_numpy(),frozen_mask,fill=True),frozen_mask,fill=True),
                                  index=a2.index,columns=a2.columns)
    record=next(x for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records'] if x['symbol']==a.FTM)
    effective=pd.Timestamp(record['effective_date'])
    opens=new['open'].loc[r.START:r.END].copy()
    opens.loc[effective:,a.FTM]=np.nan
    settlement=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns)
    settlement.at[pd.Timestamp(record['last_valid_date']),a.FTM]=record['settlement_price']
    events=events[events.funding_time.ge(r.START.tz_localize('UTC'))&
                  (~events.instrument.eq(a.FTM)|events.funding_time.lt(effective.tz_localize('UTC')))]
    tasks=[]
    coverage=[]
    for name,feature in features.items():
        mask,baseline,new_score,training=fit_group(api,new,fixed,labels,eligible,regimes,feature,protocol['model'],name)
        coverage+=training
        mm=mask.loc[r.START:r.END].copy()
        mm.loc[effective:,a.FTM]=False
        aa=a2.where(mm)
        def overlay(pred):
            m=mm.to_numpy()
            z=normalize(aa.to_numpy()+protocol['weight']*normalize(pred.to_numpy(),m,fill=True),m,fill=True)
            return pd.DataFrame(z,index=aa.index,columns=aa.columns)
        scores=dict(zip(ARMS,(aa,frozen_overlay.where(mm),overlay(baseline),overlay(new_score))))
        assert all(z.notna().equals(mm) for z in scores.values())
        pd.concat(scores,axis=1).to_parquet(OUT/f'{name}_scores.parquet')
        tasks.extend((name,i,scores,opens,events,quality,settlement,labels.where(mask),config['execution']) for i in range(5))
        print('fit',name,flush=True)
    pd.DataFrame(coverage).to_csv(OUT/'group_quarter_coverage.csv',index=False)
    with ProcessPoolExecutor(max_workers=7) as pool:
        metrics=[r for batch in pool.map(simulate,tasks) for r in batch]
    pd.DataFrame(metrics).to_csv(OUT/'five_anchor_results.csv',index=False)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    (OUT/'audit.json').write_text(json.dumps(dict(protected_stats_unchanged=True,original_H5_sha256=r.sha(r.H5),
        weight=protocol['weight'],model=protocol['model'],common_eval='within group',ftm_settlement=record),indent=2))


if __name__=='__main__':
    main()
