"""Repair confirmed month-boundary OI mapping gaps without editing the snapshot."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic, normalize
from scripts import audit_cmc50_oi_growth as deep

study,r,a,align=deep.study,deep.r,deep.a,deep.study.align
OUT=Path('outputs/cmc50_oi_month_boundary')
PHASE=study.OUT
DEEP=deep.OUT
ALIGN=Path('outputs/cmc100_h5_e_alignment')
REGISTRY=Path('outputs/cmc100_dual_venue_mapping/bybit_contract_registry.csv')
ARMS=tuple(deep.MATCHED_NAMES)


def accepted_bridges(mapping,registry,ids,known_members):
    m=mapping.copy()
    for col in ('segment_start_utc','segment_end_utc','decision_date','bybit_launch_utc','bybit_delisting_utc'):
        m[col]=pd.to_datetime(m[col],format='mixed')
    registry=registry.copy()
    for col in ('launch','end'):
        registry[col]=pd.to_datetime(registry[col],format='mixed')
    accepted=[]
    notes=[]
    for symbol,g in m.groupby('binance_symbol'):
        if symbol not in ids:
            continue
        g=g.sort_values('segment_start_utc')
        records=list(g.itertuples(index=False))
        for left,right in zip(records,records[1:]):
            day=left.segment_end_utc
            after=day+r.DAY
            if pd.isna(day) or day!=day.normalize() or day.day!=1 or right.segment_start_utc!=after:
                continue
            if day not in ids.index or after not in ids.index or day-r.DAY not in ids.index:
                continue
            if pd.notna(ids.at[day,symbol]) or symbol not in known_members.get(day,set()):
                continue
            token=left.bybit_symbol
            cid=left.bybit_instrument_id
            reason='accepted'
            if not (left.status.startswith('matched') and right.status.startswith('matched')):
                reason='unconfirmed_endpoint'
            elif not token or pd.isna(cid) or left.cmc_id!=right.cmc_id or cid!=right.bybit_instrument_id or token!=right.bybit_symbol:
                reason='contract_identity_changed'
            elif pd.isna(right.decision_date) or right.decision_date.normalize()>day or left.decision_date.normalize()>day:
                reason='future_membership_decision'
            elif not (ids.at[day-r.DAY,symbol]==cid and ids.at[after,symbol]==cid):
                reason='endpoint_day_not_fully_mapped'
            elif not all(pd.notna(s.bybit_launch_utc) and s.bybit_launch_utc<=day and
                         (pd.isna(s.bybit_delisting_utc) or s.bybit_delisting_utc>=after) for s in (left,right)):
                reason='mapping_lifecycle_does_not_cover_day'
            else:
                live=registry[registry.symbol.eq(token)&registry.launch.lt(after)&
                              (registry.end.isna()|registry.end.gt(day))]
                confirmed=live[live.id.eq(cid)&live.launch.le(day)&(live.end.isna()|live.end.ge(after))&
                                live.state.isin(['Trading','Closed'])]
                if confirmed.empty or live.id.nunique()!=1:
                    reason='registry_incomplete_or_conflicting'
            receipt=dict(date=day,binance_symbol=symbol,bybit_symbol=token,bybit_instrument_id=cid,
                previous_segment_end=left.segment_end_utc,next_segment_start=right.segment_start_utc,
                next_decision_date=right.decision_date,cmc_id=left.cmc_id,reason=reason)
            notes.append(receipt)
            if reason=='accepted':
                ids.at[day,symbol]=float(cid)
                accepted.append(receipt)
    columns=['date','binance_symbol','bybit_symbol','bybit_instrument_id','previous_segment_end','next_segment_start','next_decision_date','cmc_id','reason']
    return pd.DataFrame(accepted,columns=columns),pd.DataFrame(notes,columns=columns)


def add_readings(store, Bybit, bridges):
    rows=[]
    reports=[]
    for code,wants in bridges.groupby('bybit_symbol'):
        start=wants.date.min()
        end=wants.date.max()+r.DAY
        raw=store.read_native(venue='bybit',dataset='oi_1h',instruments=code,start=start,end=end,fields=['oi'])
        for x in wants.itertuples(index=False):
            end_ms=(x.date+r.DAY).value//1_000_000
            t=end_ms-study.HOUR_MS
            at=raw[raw.event_time_ms.eq(t)]
            found=at[at.available_at_ms.le(end_ms)&at.oi.gt(0)]
            assert len(found)<=1
            reports.append(dict(date=x.date,binance_symbol=x.binance_symbol,bybit_symbol=code,
                                raw_at_2300=len(at),eligible_at_2300=len(found)))
            if len(found):
                item=found.iloc[0]
                rows.append(dict(event_time_ms=int(item.event_time_ms),available_at_ms=int(item.available_at_ms),
                                 binance_symbol=x.binance_symbol,oi=float(item.oi),
                                 day_id=int(item.event_time_ms)//study.DATE_MS))
    pd.DataFrame(reports).to_csv(OUT/'bridged_2300_observations.csv',index=False)
    patched=pd.concat([Bybit,pd.DataFrame(rows)],ignore_index=True)
    assert not patched.duplicated(['binance_symbol','day_id']).any()
    return patched


def oi_feature(raw,ids,dates,columns):
    bo=study.wide(raw['binance_oi'],'oi',dates,columns)
    yo=study.wide(raw['bybit_oi'],'oi',dates,columns)
    stable=ids.notna()
    for n in range(1,8):
        stable &= ids.eq(ids.shift(n))
    return (np.log(bo.where(bo.gt(0))).diff(7)-np.log(yo.where(yo.gt(0))).diff(7)).where(stable)


def check_cutoffs(raw,ids,feature,bridges,dates,columns):
    tests=[]
    for day in ['2024-12-31','2025-12-31','2026-09-30','2026-10-01']:
        cut=pd.Timestamp(day)
        end_ms=(cut+r.DAY).value//1_000_000
        past={key:frame.loc[frame.available_at_ms.le(end_ms)&frame.event_time_ms.lt(end_ms)] for key,frame in raw.items()}
        eligible=bridges.loc[bridges.date.le(cut)]
        assert eligible.next_decision_date.le(eligible.date).all()
        output=oi_feature(past,ids.loc[:cut],dates[dates<=cut],columns)
        pd.testing.assert_frame_equal(output,feature.loc[:cut],check_exact=True)
        tests.append(dict(cutoff=day,cells=int(output.count().sum()),score_diff=0,mask_diff=0,
                          applied_bridge_days=len(eligible)))
    pd.DataFrame(tests).to_csv(OUT/'cutoff_validation.csv',index=False)


def run_anchor(task):
    offset,scores,opens,events,quality,settlement,labels,execution=task
    p=r.resolve_profile('perp_1d',{'rebalance_days':5,**execution})
    p=replace(p,anchor_date=str((pd.Timestamp(p.anchor_date)+offset*r.DAY).date()))
    dates=opens.index
    t=dates+p.signal_delay_days*r.DAY
    signals=dates[((t-pd.Timestamp(p.anchor_date)).days%5==0)&(t+5*r.DAY<=r.END)]
    net,ics={},{}
    for arm,score in scores.items():
        co,n=daily_ic(score.loc[signals].to_numpy(),labels.loc[signals].to_numpy(),rank=True)
        ics[arm]=pd.Series(np.where(n>=8,co,np.nan),index=signals)
        target=r.target_weights(score,p)['long_short'].loc[signals].fillna(0).reindex(dates)
        target.loc[signals[-1]+5*r.DAY]=0
        result=r.run_target_backtest(target,opens,events,quality,p,signal_start=signals[0],
               signal_end=signals[-1],scenario_names=('all_costs',),force_exit_on_missing_open=True,settlement_prices=settlement)
        assert result['status']=='complete',(offset,arm,result['diagnostics'])
        book=result['scenarios']['all_costs']
        assert book['positions'].loc['2025-01-06':,a.FTM].eq(0).all()
        net[arm]=book['ledger']['return']*10000
    n=pd.DataFrame(net)
    ic=pd.DataFrame(ics)
    n.to_csv(OUT/f'oi_growth_spread_{offset}_daily_net.csv',index_label='date')
    ic.to_csv(OUT/f'oi_growth_spread_{offset}_daily_ic.csv',index_label='date')
    baseline=pd.read_csv(DEEP/f'full_overlay_{offset}.csv',index_col='date',parse_dates=True)
    full_net=baseline.net_bp.dropna()
    assert full_net.index.equals(n.index)
    full_ic=baseline.rank_ic.reindex(signals)
    assert len(full_ic)==len(signals)
    print('finished',offset,flush=True)
    return offset,full_net,full_ic


def report_coverage(eligible,old,new,old_trade,new_trade):
    i,j=np.where(eligible)
    detail=pd.DataFrame(dict(date=eligible.index[i],symbol=eligible.columns[j],
        old_feature=old.to_numpy()[i,j],new_feature=new.to_numpy()[i,j],
        old_tradable=old_trade.to_numpy()[i,j],new_tradable=new_trade.to_numpy()[i,j]))
    detail['recovered']=~detail.old_tradable&detail.new_tradable
    detail['lost']=detail.old_tradable&~detail.new_tradable
    assert not detail.lost.any()
    detail['quarter']=detail.date.dt.to_period('Q').astype(str)
    detail.to_csv(OUT/'coverage_coin_days.csv',index=False)
    keys=['old_tradable','new_tradable','recovered','lost']
    for group,filename in [('date','coverage_daily.csv'),('quarter','coverage_quarter.csv'),('symbol','coverage_by_symbol.csv')]:
        agg=detail.groupby(group).agg(eligible_coin_days=('symbol','size'),**{k:(k,'sum') for k in keys})
        agg.to_csv(OUT/filename)
    return detail


def coverage_segments(active):
    # After repairing the boundary, one continuous run can span almost the
    # whole sample. Keep calendar months as fixed, return-independent cuts.
    month=pd.Series(active.index.to_period('M'),index=active.index)
    segment=(active.ne(active.shift())|month.ne(month.shift())).cumsum()
    info=pd.DataFrame({'segment':segment,'active':active}).reset_index().groupby('segment').agg(
        start=('date','min'),end=('date','max'),days=('date','size'),active=('active','first'))
    return segment,info


def refresh_stress():
    daily=pd.read_csv(OUT/'coverage_daily.csv',index_col='date',parse_dates=True)
    segments,info=coverage_segments(daily.new_tradable.ge(10))
    jobs=[]
    for offset in range(5):
        net=pd.read_csv(OUT/f'oi_growth_spread_{offset}_daily_net.csv',index_col='date',parse_dates=True)
        ic=pd.read_csv(OUT/f'oi_growth_spread_{offset}_daily_ic.csv',index_col='date',parse_dates=True)
        baseline=pd.read_csv(DEEP/f'full_overlay_{offset}.csv',index_col='date',parse_dates=True)
        full=baseline.net_bp.dropna()
        assert full.index.equals(net.index)
        jobs.append((offset,full,baseline.rank_ic.reindex(ic.index)))
    deep.OUT=deep.PHASE=OUT
    deep.compare_and_stress(jobs,segments)
    info.to_csv(OUT/'segments.csv')
    receipt=OUT/'audit.json'
    audit=json.loads(receipt.read_text())
    audit.update(segments=len(info),segmentation='contiguous coverage status within UTC calendar month')
    receipt.write_text(json.dumps(audit,indent=2))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cache=PHASE/'native_daily_inputs'
    audit_files=[DEEP/f'full_overlay_{i}.csv' for i in range(5)]
    protected=[r.H5,r.ORIGINAL,REGISTRY,a.CONFIG,a.PROJECTION,a.SHORT,study.r.OLD/'fits.csv',
               PHASE/'daily_features.parquet',*audit_files,*cache.glob('*.parquet')]
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    digest=r.sha(r.H5)
    assert digest==json.loads((r.H5.parent/'manifest.json').read_text())['sha256']
    assert json.loads((cache/'receipt.json').read_text())['snapshot_sha256']==digest
    assert json.loads((DEEP/'audit.json').read_text())['snapshot_sha256']==digest
    assert r.sha(a.CONFIG)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    assert r.sha(a.PROJECTION)==json.loads((a.RECOVERY/'feature_projection_manifest.json').read_text())['sha256']
    assert r.sha(a.SHORT)=='8504f34c74e1b60c5b542461cfc1afd410296b99f97d328c6c4275627657323b'
    old,new,fixed,eligible,events,quality,_=a.native_inputs()
    store=r.ResearchStore(r.H5)
    dates,columns=eligible.index,eligible.columns
    config=json.loads(a.CONFIG.read_text())
    protocol=json.loads((r.OLD/'protocol.json').read_text())
    raw={venue:pd.read_parquet(cache/f'{venue}.parquet') for venue in ('binance_oi','bybit_oi')}
    orig=study.identity_grid(dates,columns)
    ids=orig.copy()
    original=oi_feature(raw,orig,dates,columns)
    saved_feature=pd.read_parquet(PHASE/'daily_features.parquet')['oi_growth_spread']
    pd.testing.assert_frame_equal(original,saved_feature,check_exact=True,check_freq=False)
    m=pd.read_hdf(r.H5,'/meta/symbol_mapping',mode='r')
    observed=store.membership(universe='CMC50',start=r.HIST,end=r.MATURITY+r.DAY)
    bridges,review=accepted_bridges(m,pd.read_csv(REGISTRY),ids,observed)
    review.to_csv(OUT/'mapping_bridge_review.csv',index=False)
    bridges.to_csv(OUT/'mapping_bridges.csv',index=False)
    assert len(bridges)>0
    raw['bybit_oi']=add_readings(store,raw['bybit_oi'],bridges)
    fixed_feature=oi_feature(raw,ids,dates,columns)
    np.testing.assert_array_equal(original.to_numpy()[original.notna().to_numpy()],
                                  fixed_feature.to_numpy()[original.notna().to_numpy()])
    check_cutoffs(raw,ids,fixed_feature,bridges,dates,columns)
    fixed_feature.to_parquet(OUT/'oi_growth_spread_corrected.parquet')
    print('bridge and cutoff verified',len(bridges),flush=True)
    api=a.registered_definitions()
    market_open,_=align.common_open_at_day_end(old['open'],new['open'],store)
    regimes=api.causal_regimes(market_open)
    label_sides=[r.make_labels(x['open'].where(x['open'].gt(0)),5).where(eligible) for x in (old,new)]
    labels=label_sides[0].where(label_sides[1].notna())
    pd.testing.assert_frame_equal(labels,label_sides[1].where(label_sides[0].notna()),check_exact=True)
    mask,control,oi,fits=study.fit_group(api,new,fixed,labels,eligible,regimes,fixed_feature,protocol['model'],'oi_growth_spread_corrected')
    pd.DataFrame(fits).to_csv(OUT/'quarterly_fits.csv',index=False)
    a2=a.point_a2(new,fixed,eligible,json.loads(a.SHORT.read_text()))
    aligned=pd.read_parquet(ALIGN/'aligned_e_scores.parquet')['common_sample','h5'].reindex_like(a2)
    e=eligible.loc[r.START:r.END]
    mfull=e.to_numpy()
    base_full=normalize(a2.to_numpy()+protocol['weight']*normalize(aligned.to_numpy(),mfull,fill=True),mfull,fill=True)
    mm=mask.loc[r.START:r.END].copy()
    record=next(x for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records'] if x['symbol']==a.FTM)
    effective=pd.Timestamp(record['effective_date'])
    mm.loc[effective:,a.FTM]=False
    aa=a2.where(mm)
    def overlay(x):
        m=mm.to_numpy()
        y=normalize(aa.to_numpy()+protocol['weight']*normalize(x.to_numpy(),m,fill=True),m,fill=True)
        return pd.DataFrame(y,index=aa.index,columns=aa.columns)
    scores=dict(zip(ARMS,(pd.DataFrame(base_full,index=a2.index,columns=a2.columns).where(mm),overlay(control),overlay(oi))))
    assert all(x.notna().equals(mm) for x in scores.values())
    pd.concat(scores,axis=1).to_parquet(OUT/'corrected_scores.parquet')
    old_mask=pd.read_parquet(PHASE/'oi_growth_spread_scores.parquet')['A2'].notna()
    report_coverage(e,original.loc[r.START:r.END].notna(),fixed_feature.loc[r.START:r.END].notna(),old_mask,mm)
    active=mm.sum(axis=1).ge(10)
    segments,info=coverage_segments(active)
    info.to_csv(OUT/'segments.csv')
    opens=new['open'].loc[r.START:r.END].copy()
    opens.loc[effective:,a.FTM]=np.nan
    settlement=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns)
    settlement.at[pd.Timestamp(record['last_valid_date']),a.FTM]=record['settlement_price']
    events=events[events.funding_time.ge(r.START.tz_localize('UTC'))&
        (~events.instrument.eq(a.FTM)|events.funding_time.lt(effective.tz_localize('UTC')))]
    tasks=[(i,scores,opens,events,quality,settlement,labels.where(mask),config['execution']) for i in range(5)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        archive=list(pool.map(run_anchor,tasks))
    deep.OUT=deep.PHASE=OUT
    deep.compare_and_stress(archive,segments)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    (OUT/'audit.json').write_text(json.dumps(dict(snapshot_sha256=digest,protected_stats_unchanged=True,
        bridged_coin_days=len(bridges),candidate_bridge_rows=len(review),
        old_active_days=int(old_mask.any(axis=1).sum()),new_active_days=int(active.sum()),segments=len(info),
        segmentation='contiguous coverage status within UTC calendar month',ftm_settlement=record),indent=2))


if __name__=='__main__':
    refresh_stress() if '--refresh-stress' in sys.argv else main()
