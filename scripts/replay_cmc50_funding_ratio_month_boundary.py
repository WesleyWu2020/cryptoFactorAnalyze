"""Replay funding and account-ratio ablations with the audited mapping bridge."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic, normalize
from scripts import replay_cmc50_oi_month_boundary as patch

study,r,a,align=patch.study,patch.r,patch.a,patch.align
OUT=Path('outputs/cmc50_cross_venue_month_boundary')
BRIDGES=patch.OUT/'mapping_bridges.csv'
GROUPS=('funding_spread','bybit_account_ratio')
ARMS=('A2','A2+E full','A2+E matched refit','A2+E+source')


def add_native(store,patch_rows,bases):
    """Read only the two Bybit series needed on explicitly accepted days."""
    additions={k:[] for k in bases}
    audit=[]
    for sym,wants in patch_rows.groupby('bybit_symbol'):
        for name,dataset,fields in [
            ('bybit_funding','funding',['funding_rate']),
            ('bybit_ratio','ratio_1d',['buy_ratio','sell_ratio'])]:
            native=store.read_native(venue='bybit',dataset=dataset,instruments=sym,
                start=wants.date.min(),end=wants.date.max()+r.DAY,fields=fields)
            for field in fields:
                native[field]=pd.to_numeric(native[field],errors='coerce').astype(float)
            native=native.assign(day_id=native.event_time_ms//study.DATE_MS)
            for row in wants.itertuples(index=False):
                day=row.date.value//1_000_000//study.DATE_MS
                records=native[native.day_id.eq(day)].copy()
                ontime=records.available_at_ms.le((day+1)*study.DATE_MS)
                visible=records.loc[ontime].copy()
                assert visible.available_at_ms.ge(visible.event_time_ms).all()
                if name=='bybit_ratio':
                    valid=visible.buy_ratio.between(0,1)&visible.sell_ratio.between(0,1)&visible.sell_ratio.gt(0)
                    valid &= (visible.buy_ratio+visible.sell_ratio).sub(1).abs().le(.005)
                    visible=visible.loc[valid].assign(account_ratio=lambda x:x.buy_ratio/x.sell_ratio)
                    assert len(visible)<=1
                    field='account_ratio'
                else:
                    field='funding_rate'
                    visible=visible.loc[np.isfinite(visible[field])]
                visible['binance_symbol']=row.binance_symbol
                additions[name].append(visible[['event_time_ms','available_at_ms','binance_symbol','day_id',field]])
                audit.append(dict(source=name,date=row.date,symbol=row.binance_symbol,bybit_symbol=sym,
                    contract_id=row.bybit_instrument_id,raw_rows=len(records),late_rows=int((~ontime).sum()),
                    usable_rows=len(visible),latest_available_at_ms=visible.available_at_ms.max()))
    for name,frames in additions.items():
        bases[name]=pd.concat([bases[name],*frames],ignore_index=True)
        assert not bases[name].duplicated(['binance_symbol','event_time_ms']).any()
    pd.DataFrame(audit).to_csv(OUT/'bridged_availability.csv',index=False)
    return bases


def features(raw,ids,dates,columns):
    bf=study.wide(raw['binance_funding'],'funding_rate',dates,columns,'sum')
    yf=study.wide(raw['bybit_funding'],'funding_rate',dates,columns,'sum')
    ratio=study.wide(raw['bybit_ratio'],'account_ratio',dates,columns)
    return dict(funding_spread=(bf-yf).where(ids.notna()),
                bybit_account_ratio=ratio.where(ratio.ge(0)&ids.notna()))


def check_cutoffs(raw,ids,full,bridges,dates,cols):
    rows=[]
    for day in ['2024-12-31','2025-12-31','2026-09-30','2026-10-01']:
        cutoff=pd.Timestamp(day)
        t=(cutoff+r.DAY).value//1_000_000
        forced={key:x.loc[x.available_at_ms.le(t)&x.event_time_ms.lt(t)] for key,x in raw.items()}
        used=bridges.loc[bridges.date.le(cutoff)]
        assert used.next_decision_date.le(used.date).all()
        part=features(forced,ids.loc[:cutoff],dates[dates<=cutoff],cols)
        for group in GROUPS:
            pd.testing.assert_frame_equal(part[group],full[group].loc[:cutoff],check_exact=True)
            rows.append(dict(cutoff=day,group=group,cells=int(part[group].count().sum()),
                             max_abs_diff=0,mask_diff=0))
    pd.DataFrame(rows).to_csv(OUT/'cutoff_validation.csv',index=False)


def simulate(task):
    offset,groups,opens,events,quality,settlement,labels,execution=task
    p=r.resolve_profile('perp_1d',{'rebalance_days':5,**execution})
    p=replace(p,anchor_date=str((pd.Timestamp(p.anchor_date)+offset*r.DAY).date()))
    dates=opens.index
    t=dates+p.signal_delay_days*r.DAY
    signals=dates[((t-pd.Timestamp(p.anchor_date)).days%5==0)&(t+5*r.DAY<=r.END)]
    baseline=pd.read_csv(patch.DEEP/f'full_overlay_{offset}.csv',index_col='date',parse_dates=True)
    full_net,full_ic=baseline.net_bp.dropna(),baseline.rank_ic.reindex(signals)
    output=[]
    cached={}
    for group,scores in groups.items():
        net={'A2+E full':full_net}
        ic={'A2+E full':full_ic}
        for arm,score in scores.items():
            co,n=daily_ic(score.loc[signals].to_numpy(),labels.loc[signals].to_numpy(),rank=True)
            ic[arm]=pd.Series(np.where(n>=8,co,np.nan),index=signals)
            target=r.target_weights(score,p)['long_short'].loc[signals].fillna(0).reindex(dates)
            target.loc[signals[-1]+5*r.DAY]=0
            key=a.signature(target.to_numpy(dtype=float))
            if key not in cached:
                result=r.run_target_backtest(target,opens,events,quality,p,signal_start=signals[0],
                    signal_end=signals[-1],scenario_names=('all_costs',),force_exit_on_missing_open=True,
                    settlement_prices=settlement)
                assert result['status']=='complete',(group,offset,arm,result['diagnostics'])
                b=result['scenarios']['all_costs']
                assert b['positions'].loc['2025-01-06':,a.FTM].eq(0).all()
                cached[key]=b['ledger']['return']*10000
            net[arm]=cached[key]
            assert net[arm].index.equals(full_net.index)
        for metric,data,width in [('net_bp',net,10),('rank_ic',ic,2)]:
            levels=pd.DataFrame(data).reindex(columns=ARMS)
            filename=OUT/f'{group}_{offset}_{metric}'
            levels.to_csv(filename.with_name(filename.name+'_daily_levels.csv'),index_label='date')
            deltas=pd.DataFrame({arm:levels[ARMS[-1]]-levels[arm] for arm in ARMS[:-1]}).where(levels.notna().all(axis=1))
            deltas.to_csv(filename.with_name(filename.name+'_daily_paired.csv'),index_label='date')
            common=levels.dropna()
            test=[('all',common),*((str(q),v) for q,v in common.groupby(common.index.to_period('Q')))]
            for quarter,g in test:
                for arm in ARMS[:-1]:
                    mean,lo,hi,n=study.interval(g[ARMS[-1]]-g[arm],width)
                    output.append(dict(group=group,offset=offset,quarter=quarter,metric=metric,baseline=arm,
                        baseline_mean=g[arm].mean(),source_mean=g[ARMS[-1]].mean(),
                        delta=mean,low90=lo,high90=hi,n=n))
        print('finished',group,offset,flush=True)
    return output


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cache=patch.PHASE/'native_daily_inputs'
    dependencies=[r.H5,r.ORIGINAL,a.CONFIG,a.PROJECTION,a.SHORT,r.OLD/'fits.csv',BRIDGES,
                  patch.OUT/'audit.json',patch.PHASE/'daily_features.parquet',
                  *(cache/f'{k}.parquet' for k in ('binance_funding','bybit_funding','bybit_ratio')),
                  *(patch.DEEP/f'full_overlay_{i}.csv' for i in range(5))]
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in dependencies}
    digest=r.sha(r.H5)
    assert digest==json.loads((r.H5.parent/'manifest.json').read_text())['sha256']
    assert digest==json.loads((patch.OUT/'audit.json').read_text())['snapshot_sha256']
    assert digest==json.loads((patch.DEEP/'audit.json').read_text())['snapshot_sha256']
    assert digest==json.loads((cache/'receipt.json').read_text())['snapshot_sha256']
    assert r.sha(a.CONFIG)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    assert r.sha(a.PROJECTION)==json.loads((a.RECOVERY/'feature_projection_manifest.json').read_text())['sha256']
    assert r.sha(a.SHORT)=='8504f34c74e1b60c5b542461cfc1afd410296b99f97d328c6c4275627657323b'
    old,new,fixed,eligible,events,quality,_=a.native_inputs()
    dates,cols=eligible.index,eligible.columns
    store=r.ResearchStore(r.H5)
    bridge=pd.read_csv(BRIDGES,parse_dates=['date','next_decision_date'])
    assert bridge.reason.eq('accepted').all() and bridge.next_decision_date.le(bridge.date).all()
    assert not bridge.duplicated(['date','binance_symbol']).any()
    ids=study.identity_grid(dates,cols)
    repaired=ids.copy()
    for row in bridge.itertuples(index=False):
        assert pd.isna(repaired.at[row.date,row.binance_symbol])
        repaired.at[row.date,row.binance_symbol]=row.bybit_instrument_id
    raw={k:pd.read_parquet(cache/f'{k}.parquet') for k in ('binance_funding','bybit_funding','bybit_ratio')}
    original=features(raw,ids,dates,cols)
    archived=pd.read_parquet(patch.PHASE/'daily_features.parquet')
    for group in GROUPS:
        pd.testing.assert_frame_equal(original[group],archived[group],check_exact=True,check_freq=False)
    patched=add_native(store,bridge,{k:raw[k] for k in ('bybit_funding','bybit_ratio')})
    data={**raw,**patched}
    full=features(data,repaired,dates,cols)
    check_cutoffs(data,repaired,full,bridge,dates,cols)
    for group in GROUPS:
        np.testing.assert_array_equal(full[group].where(original[group].notna()).to_numpy(),original[group].to_numpy())
    pd.concat(full,axis=1).to_parquet(OUT/'corrected_features.parquet')
    record=next(x for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records'] if x['symbol']==a.FTM)
    effective=pd.Timestamp(record['effective_date'])
    coverage=[]
    expected_masks={}
    for group in GROUPS:
        mm=(eligible&full[group].notna()).loc[r.START:r.END]
        mm=mm&mm.sum(axis=1).ge(10).to_numpy()[:,None]
        mm.loc[effective:,a.FTM]=False
        expected_masks[group]=mm
        prev=pd.read_parquet(patch.PHASE/f'{group}_scores.parquet')['A2'].notna()
        e=eligible.loc[r.START:r.END]
        i,j=np.where(e)
        xp=prev.to_numpy()[i,j]
        xn=mm.to_numpy()[i,j]
        assert not (xp&~xn).any()
        coverage.append(pd.DataFrame(dict(group=group,date=e.index[i],symbol=e.columns[j],old=xp,new=xn,recovered=xn&~xp)))
    cov=pd.concat(coverage,ignore_index=True)
    cov['quarter']=cov.date.dt.to_period('Q').astype(str)
    cov.to_csv(OUT/'coverage_coin_days.csv',index=False)
    for key in ('quarter','date','symbol'):
        cov.groupby(['group',key]).agg(eligible=('symbol','size'),old=('old','sum'),
            corrected=('new','sum'),recovered=('recovered','sum')).to_csv(OUT/f'coverage_by_{key}.csv')
    print('bridge coverage and availability checked',flush=True)
    api=a.registered_definitions()
    common,_=align.common_open_at_day_end(old['open'],new['open'],store)
    regimes=api.causal_regimes(common)
    both=[r.make_labels(x['open'].where(x['open'].gt(0)),5).where(eligible) for x in (old,new)]
    labels=both[0].where(both[1].notna())
    pd.testing.assert_frame_equal(labels,both[1].where(both[0].notna()),check_exact=True)
    protocol=json.loads((r.OLD/'protocol.json').read_text())
    config=json.loads(a.CONFIG.read_text())
    a2=a.point_a2(new,fixed,eligible,json.loads(a.SHORT.read_text()))
    scores={}
    fits=[]
    for group in GROUPS:
        mask,p0,p1,fit=study.fit_group(api,new,fixed,labels,eligible,regimes,full[group],protocol['model'],group)
        fits.extend(fit)
        mm=mask.loc[r.START:r.END].copy()
        mm.loc[effective:,a.FTM]=False
        pd.testing.assert_frame_equal(mm,expected_masks[group])
        aa=a2.where(mm)
        def overlay(pred):
            m=mm.to_numpy()
            value=normalize(aa.to_numpy()+protocol['weight']*normalize(pred.to_numpy(),m,fill=True),m,fill=True)
            return pd.DataFrame(value,index=aa.index,columns=aa.columns)
        arms={'A2':aa,'A2+E matched refit':overlay(p0),'A2+E+source':overlay(p1)}
        assert all(x.notna().equals(mm) for x in arms.values())
        scores[group]=arms
        pd.concat(arms,axis=1).to_parquet(OUT/f'{group}_scores.parquet')
        print('fit',group,flush=True)
    pd.DataFrame(fits).to_csv(OUT/'quarterly_fit_coverage.csv',index=False)
    opens=new['open'].loc[r.START:r.END].copy()
    opens.loc[effective:,a.FTM]=np.nan
    settle=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns)
    settle.at[pd.Timestamp(record['last_valid_date']),a.FTM]=record['settlement_price']
    events=events[events.funding_time.ge(r.START.tz_localize('UTC'))&
        (~events.instrument.eq(a.FTM)|events.funding_time.lt(effective.tz_localize('UTC')))]
    tasks=[(i,scores,opens,events,quality,settle,labels,config['execution']) for i in range(5)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        metrics=[row for batch in pool.map(simulate,tasks) for row in batch]
    pd.DataFrame(metrics).to_csv(OUT/'quarterly_paired_results.csv',index=False)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in dependencies}
    (OUT/'audit.json').write_text(json.dumps(dict(snapshot_sha256=digest,protected_stats_unchanged=True,
                bridge_rows=len(bridge),ftm_settlement=record),indent=2))


if __name__=='__main__':
    main()
