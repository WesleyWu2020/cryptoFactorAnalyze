"""Decompose OI overlay changes, account for coverage, and stress episode dependence."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic, normalize
from scripts import evaluate_cmc50_cross_venue_e as study

r,a=study.r,study.a
OUT=Path('outputs/cmc50_oi_growth_deep_dive')
PHASE=study.OUT
ALIGN=Path('outputs/cmc100_h5_e_alignment')
D=86_400_000
STEPS={
    'coverage':('full','masked'),
    'matched_refit':('masked','refit'),
    'oi_feature':('refit','oi'),
    'total':('full','oi'),
}
MATCHED_NAMES=['A2+E frozen','A2+E matched refit','A2+E+source']


def full_account(task):
    offset,score,opens,events,quality,settlement,labels,config=task
    p=r.resolve_profile('perp_1d',{'rebalance_days':5,**config})
    p=replace(p,anchor_date=str((pd.Timestamp(p.anchor_date)+offset*r.DAY).date()))
    dates=opens.index
    exe=dates+p.signal_delay_days*r.DAY
    days=dates[((exe-pd.Timestamp(p.anchor_date)).days%5==0)&(exe+5*r.DAY<=r.END)]
    mask=score.notna()
    assert mask.loc['2025-01-07':,a.FTM].sum()==0
    targets=r.target_weights(score,p)['long_short'].loc[days].fillna(0).reindex(dates)
    targets.loc[days[-1]+5*r.DAY]=0
    run=r.run_target_backtest(targets,opens,events,quality,p,signal_start=days[0],signal_end=days[-1],
        scenario_names=('all_costs',),force_exit_on_missing_open=True,settlement_prices=settlement)
    assert run['status']=='complete',(offset,run['diagnostics'])
    ledger=run['scenarios']['all_costs']['ledger']['return']*10000
    co,n=daily_ic(score.loc[days].to_numpy(),labels.loc[days].to_numpy(),rank=True)
    ic=pd.Series(np.where(n>=8,co,np.nan),index=days)
    baseline=pd.read_csv(ALIGN/f'offset{offset}_daily.csv',header=[0,1,2],index_col=0,parse_dates=True)
    for name,x in [('net_bp',ledger),('rank_ic',ic)]:
        x0=baseline['A2+E','h5',name].reindex(x.index)
        np.testing.assert_allclose(x,x0,rtol=0,atol=1e-10,equal_nan=True)
    pd.concat({'net_bp':ledger,'rank_ic':ic},axis=1).to_csv(OUT/f'full_overlay_{offset}.csv',index_label='date')
    print('verified full overlay',offset,flush=True)
    return offset,ledger,ic


def quality_grid(store,ctx,venue,dataset):
    """Unmasked native candidate inventory for distinguishing timing from coverage."""
    columns=ctx.columns
    wanted=[]
    for symbol in columns:
        x=store.read_native(venue=venue,dataset=dataset,instruments=symbol,start='2024-01-01',
                            end=r.END+r.DAY,fields=['oi'])
        if not len(x):
            continue
        day_id=x.event_time_ms//D
        valid=x.oi.gt(0)&x.available_at_ms.le((day_id+1)*D)
        observations=day_id[valid]
        counts=observations.value_counts()
        t23=day_id[valid&x.event_time_ms.mod(D).eq(23*3_600_000)].unique()
        wanted.extend((pd.Timestamp(int(day),unit='D'),symbol,int(n),day in t23) for day,n in counts.items())
    raw=pd.DataFrame(wanted,columns=['date','symbol','day_observations','has_23_raw'])
    fields={}
    for col in ('day_observations','has_23_raw'):
        fields[col]=raw.pivot(index='date',columns='symbol',values=col).reindex_like(ctx)
    return fields


def coverage_audit(store,eligible):
    idx=eligible.index
    cols=eligible.columns
    cached=PHASE/'native_daily_inputs'
    recorded=pd.read_parquet(PHASE/'daily_features.parquet')['oi_growth_spread'].reindex_like(eligible)
    observations={}
    for code in ('binance','bybit'):
        data=pd.read_parquet(cached/f'{code}_oi.parquet')
        observations[code]=study.wide(data,'oi',idx,cols).gt(0)
    ids=study.identity_grid(idx,cols)
    stable=ids.notna()
    for span in range(1,8):
        stable &= ids.eq(ids.shift(span))
    b,y=observations.values()
    endpoints=b&y&b.shift(7,fill_value=False)&y.shift(7,fill_value=False)
    reproduced=eligible & endpoints & stable
    pd.testing.assert_frame_equal(reproduced,eligible&recorded.notna())
    mask=reproduced&reproduced.sum(axis=1).ge(10).to_numpy()[:,None]
    actual=pd.read_parquet(PHASE/'oi_growth_spread_scores.parquet')['A2']
    mask.loc['2025-01-07':,a.FTM]=False
    pd.testing.assert_frame_equal(actual.notna(),mask.loc[r.START:r.END],check_freq=False)
    # Count candidates at other timestamps even when a historical cross-venue match is absent.
    inventory={}
    for venue,dataset in [('binance','metrics_5m'),('bybit','oi_1h')]:
        inventory[venue]=quality_grid(store,eligible,venue,dataset)
        print('OI timestamp audit',venue,flush=True)
    i,j=np.where(eligible.loc[r.START:r.END])
    e=eligible.loc[r.START:r.END]
    dates=e.index[i]
    syms=e.columns[j]
    def export(x):
        return x.loc[r.START:r.END].to_numpy()[i,j]
    out=pd.DataFrame(dict(date=dates,symbol=syms,binance_23=export(b),bybit_23_mapped=export(y),
        binance_lag_23=export(b.shift(7,fill_value=False)),bybit_lag_23_mapped=export(y.shift(7,fill_value=False)),
        mapped_today=export(ids.notna()),mapped_lag=export(ids.shift(7).notna()),
        same_endpoint_contract=export(ids.notna()&ids.eq(ids.shift(7))),stable_mapping_8_days=export(stable),
        feature_present=export(reproduced),tradable_oi_group=export(mask)))
    for venue,panels in inventory.items():
        for field,grid in panels.items():
            out[f'{venue}_{field}']=export(grid.fillna(0).astype(int))
            out[f'{venue}_lag_{field}']=export(grid.shift(7).fillna(0).astype(int))
    out['first_loss']=np.select([
        ~out.binance_23|~out.bybit_23_mapped,
        ~out.binance_lag_23|~out.bybit_lag_23_mapped,
        ~out.stable_mapping_8_days,
        ~out.tradable_oi_group],['day_23_pair','lag_23_pair','mapping_7d','breadth'],default='kept')
    out['quarter']=out.date.dt.to_period('Q').astype(str)
    out.to_csv(OUT/'oi_coin_day_coverage.csv',index=False)
    out.groupby(['quarter','first_loss']).size().rename('coin_days').reset_index().to_csv(OUT/'coverage_waterfall_quarter.csv',index=False)
    out.groupby(['symbol','first_loss']).size().rename('coin_days').reset_index().to_csv(OUT/'coverage_loss_by_coin.csv',index=False)
    segment_flag=mask.loc[r.START:r.END].sum(axis=1).ge(10)
    seg=segment_flag.ne(segment_flag.shift()).cumsum()
    info=pd.DataFrame({'segment':seg,'active':segment_flag}).reset_index().groupby('segment').agg(
        start=('date','min'),end=('date','max'),days=('date','size'),active=('active','first'))
    info.to_csv(OUT/'segments.csv')
    return seg,info


def diff_summary(x, metric, offset, quarter):
    rows=[]
    width=10 if metric=='net_bp' else 2
    for name,(base,comparison) in STEPS.items():
        d=x[comparison]-x[base]
        m,lo,hi,n=study.interval(d,width)
        rows.append(dict(offset=offset,quarter=quarter,metric=metric,component=name,
                         base_level=x[base].mean(),treatment_level=x[comparison].mean(),
                         delta=m,low90=lo,high90=hi,n=n))
    return rows


def masked_ci(values, keep, width):
    x=np.asarray(values,dtype=float)
    valid=np.asarray(keep,dtype=bool)&np.isfinite(x)
    if not valid.any():
        return (np.nan,np.nan,np.nan,0)
    rng=np.random.default_rng(20261215)
    n=len(x)
    starts=rng.integers(n,size=(4000,(n+width-1)//width))
    picks=((starts[...,None]+np.arange(width))%n).reshape(4000,-1)[:,:n]
    counts=valid[picks].sum(axis=1)
    total=np.where(valid,x,0)[picks].sum(axis=1)
    lo,hi=np.quantile(total[counts>0]/counts[counts>0],[.05,.95])
    return x[valid].mean(),lo,hi,int(valid.sum())


def compare_and_stress(archives,segments):
    metrics=[]
    deltas={}
    attribution=[]
    for offset,full_net,full_ic in archives:
        old=pd.read_csv(PHASE/f'oi_growth_spread_{offset}_daily_net.csv',index_col='date',parse_dates=True)
        old_ic=pd.read_csv(PHASE/f'oi_growth_spread_{offset}_daily_ic.csv',index_col='date',parse_dates=True)
        daily_parts={}
        for kind,archive,full in [('net_bp',old,full_net),('rank_ic',old_ic,full_ic)]:
            assert full.index.equals(archive.index)
            x=archive[MATCHED_NAMES].set_axis(['masked','refit','oi'],axis=1).assign(full=full)
            assert x.index.is_unique
            values=x.dropna()
            steps=pd.DataFrame({key:values[b]-values[a] for key,(a,b) in STEPS.items()})
            np.testing.assert_allclose(steps.total,steps[['coverage','matched_refit','oi_feature']].sum(axis=1),atol=1e-12,rtol=0)
            x.to_csv(OUT/f'offset{offset}_{kind}_levels.csv')
            if kind=='rank_ic':
                day_segments=segments.reindex(x.index)
            else:
                # Execution is at next open. The latest scheduled execution cohort owns the ledger day.
                exec_dates=old_ic.index+r.DAY
                ix=np.searchsorted(exec_dates,x.index,side='right')-1
                assert (ix>=0).all()
                day_segments=pd.Series(segments.reindex(old_ic.index).to_numpy()[ix],index=x.index)
            delta=pd.DataFrame({key:x[b]-x[a] for key,(a,b) in STEPS.items()}).where(x.notna().all(axis=1))
            delta['segment']=day_segments
            deltas[offset,kind]=delta
            delta.to_csv(OUT/f'offset{offset}_{kind}_daily_components.csv')
            for comp in STEPS:
                for segment,g in delta.groupby('segment'):
                    attribution.append(dict(offset=offset,metric=kind,component=comp,segment=int(segment),
                        matched_days=int(g[comp].count()),sum_delta=g[comp].sum(min_count=1)))
            metrics.extend(diff_summary(values,kind,offset,'all'))
            for q,g in values.groupby(values.index.to_period('Q')):
                metrics.extend(diff_summary(g,kind,offset,str(q)))
    pd.DataFrame(metrics).to_csv(OUT/'quarterly_paired_components.csv',index=False)
    contrib=pd.DataFrame(attribution)
    contrib.to_csv(OUT/'segment_contributions.csv',index=False)
    sensitivity=[]
    for component in STEPS:
        net=contrib[contrib.component.eq(component)&contrib.metric.eq('net_bp')]
        shared=net.groupby('segment').sum_delta.sum(min_count=1)
        shared=shared[shared.gt(0)].sort_values(ascending=False)
        for offset in range(5):
            own=net[net.offset.eq(offset)].set_index('segment').sum_delta
            own=own[own.gt(0)].sort_values(ascending=False)
            variants=[('all',[])]+[(f'{type_}_top{k}',series.head(k).index.tolist())
                for type_,series in [('own',own),('shared',shared)] for k in (1,3,5)]
            for metric,width in [('net_bp',10),('rank_ic',2)]:
                vals=deltas[offset,metric]
                for case,cut in variants:
                    keep=~vals.segment.isin(cut)
                    mean,lo,hi,n=masked_ci(vals[component],keep,width)
                    sensitivity.append(dict(offset=offset,metric=metric,component=component,scenario=case,n=n,
                        delta=mean,low90=lo,high90=hi,segments_excluded='|'.join(map(str,cut))))
    pd.DataFrame(sensitivity).to_csv(OUT/'leave_top_segments_out.csv',index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[r.H5,r.ORIGINAL,a.CONFIG,a.PROJECTION,a.SHORT,ALIGN/'aligned_e_scores.parquet',
               PHASE/'daily_features.parquet',PHASE/'oi_growth_spread_scores.parquet']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    expected=json.loads((r.H5.parent/'manifest.json').read_text())['sha256']
    assert r.sha(r.H5)==expected
    assert r.sha(a.CONFIG)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    old,new,fixed,eligible,events,quality,_=a.native_inputs()
    config=json.loads(a.CONFIG.read_text())
    protocol=json.loads((r.OLD/'protocol.json').read_text())
    aligned=pd.read_parquet(ALIGN/'aligned_e_scores.parquet')['common_sample','h5']
    a2=a.point_a2(new,fixed,eligible,json.loads(a.SHORT.read_text()))
    m=eligible.loc[r.START:r.END].to_numpy()
    full=pd.DataFrame(normalize(a2.to_numpy()+protocol['weight']*normalize(aligned.to_numpy(),m,fill=True),m,fill=True),
                      index=a2.index,columns=a2.columns)
    stored=pd.read_parquet(PHASE/'oi_growth_spread_scores.parquet')
    pd.testing.assert_frame_equal(full.where(stored['A2+E frozen'].notna()),stored['A2+E frozen'],check_exact=True,check_freq=False)
    record=next(x for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records'] if x['symbol']==a.FTM)
    effective=pd.Timestamp(record['effective_date'])
    opens=new['open'].loc[r.START:r.END].copy()
    opens.loc[effective:,a.FTM]=np.nan
    settlement=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns)
    settlement.at[pd.Timestamp(record['last_valid_date']),a.FTM]=record['settlement_price']
    full.loc[effective:,a.FTM]=np.nan
    label_open=new['open'].copy()
    label_open.loc[effective:,a.FTM]=np.nan
    labels=r.make_labels(label_open.where(label_open.gt(0)),5).where(eligible)
    events=events[events.funding_time.ge(r.START.tz_localize('UTC'))&
        (~events.instrument.eq(a.FTM)|events.funding_time.lt(effective.tz_localize('UTC')))]
    with ProcessPoolExecutor(max_workers=5) as pool:
        runs=[pool.submit(full_account,(i,full,opens,events,quality,settlement,labels,config['execution'])) for i in range(5)]
        segments,meta=coverage_audit(r.ResearchStore(r.H5),eligible)
        archives=[x.result() for x in runs]
    compare_and_stress(archives,segments)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    (OUT/'audit.json').write_text(json.dumps(dict(snapshot_sha256=expected,protected_stats_unchanged=True,
        full_baseline_replayed_and_compared=True,ftm_settlement=record,segments=len(meta)),indent=2))


if __name__=='__main__':
    main()
