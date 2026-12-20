"""Attribution and contribution stress test for the repaired Bybit account ratio."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic
from scripts import audit_cmc50_oi_growth as audit
from scripts import replay_cmc50_funding_ratio_month_boundary as phase

r,a,study=phase.r,phase.a,phase.study
OUT=Path('outputs/cmc50_bybit_account_ratio_deep_dive')
SOURCE=phase.OUT
NAME='bybit_account_ratio'
BASE='A2+E matched refit'
TEST='A2+E+source'
COMP=('price','funding','fee','slippage','net')
TOL=1e-9


def attribution(book,opens,profile):
    """Reconcile per-symbol sides including explicit contract settlements."""
    ledger=book['ledger']
    positions=book['positions']
    prev=positions.shift(fill_value=0)
    previous_mark=book['valuation_prices'].shift()
    observed_open=opens.reindex_like(positions)
    # On forced missing-open exits the engine uses the previous mark.
    opening=(prev*(observed_open-previous_mark)).replace([np.inf,-np.inf],np.nan).fillna(0)
    index=pd.MultiIndex.from_product([ledger.index,positions.columns,['long','short']],
                                     names=['date','symbol','side'])
    result=pd.DataFrame(0.0,index=index,columns=list(COMP))
    for side,signed in [('long',prev.gt(0)),('short',prev.lt(0))]:
        leg=opening.where(signed,0).stack()
        result.loc[(slice(None),slice(None),side),'price']=leg.reindex(index.droplevel('side').unique(),fill_value=0).to_numpy()
    funding=book['funding'].copy()
    if not funding.empty:
        funding=funding.assign(date=pd.to_datetime(funding.funding_time,utc=True).dt.tz_localize(None).dt.normalize(),
                               side=np.where(funding.quantity.gt(0),'long','short'))
        result['funding']=funding.groupby(['date','instrument','side']).cashflow.sum().reindex(index,fill_value=0)
    filled=book['orders'].loc[book['orders'].status.eq('filled')].copy()
    before=filled.target_quantity-filled.order_quantity
    after=filled.target_quantity
    for cost in ('fee','slippage'):
        signed=[]
        for side,sign in [('long',1),('short',-1)]:
            frac=((after*sign).clip(lower=0)-(before*sign).clip(lower=0)).abs().div(filled.order_quantity.abs()).fillna(0)
            signed.append(filled.assign(side=side,amount=filled[cost]*frac))
        result[cost]=-pd.concat(signed).groupby(['date','instrument','side']).amount.sum().reindex(index,fill_value=0)
    for order in filled.loc[filled.reason.eq('contract_settlement')].itertuples(index=False):
        quantity=-order.order_quantity
        entry_mark=observed_open.at[order.date,order.instrument]
        assert np.isfinite(entry_mark)
        side='long' if quantity>0 else 'short'
        result.at[(order.date,order.instrument,side),'price']+=quantity*(order.price-entry_mark)
    expected=ledger[['price_pnl','funding_cashflow','fee','slippage']].copy()
    expected.columns=list(COMP[:-1])
    expected[['fee','slippage']]*=-1
    np.testing.assert_allclose(result[list(COMP[:-1])].groupby(level='date').sum(),expected,atol=1e-9,rtol=0)
    denom=ledger.equity.shift(fill_value=profile.initial_equity)
    result=result.mul(10000/denom,axis=0,level='date')
    result['net']=result[list(COMP[:-1])].sum(axis=1)
    np.testing.assert_allclose(result.groupby(level='date').net.sum(),ledger['return']*10000,atol=1e-8,rtol=0)
    return result


def archived(offset,metric):
    return pd.read_csv(SOURCE/f'{NAME}_{offset}_{metric}_daily_levels.csv',index_col='date',parse_dates=True)


def worker(args):
    offset,scores,opens,events,quality,settlement,labels,cfg=args
    profile=r.resolve_profile('perp_1d',{'rebalance_days':5,**cfg})
    profile=replace(profile,anchor_date=str((pd.Timestamp(profile.anchor_date)+offset*r.DAY).date()))
    dates=opens.index
    execution=dates+profile.signal_delay_days*r.DAY
    signals=dates[((execution-pd.Timestamp(profile.anchor_date)).days%5==0)&(execution+5*r.DAY<=r.END)]
    basenet=archived(offset,'net_bp')
    baseic=archived(offset,'rank_ic')
    assert baseic.index.equals(signals)
    target={}
    legs={}
    for arm in (BASE,TEST):
        s=scores[arm]
        co,n=daily_ic(s.loc[signals].to_numpy(),labels.loc[signals].to_numpy(),rank=True)
        rank=pd.Series(np.where(n>=8,co,np.nan),index=signals)
        np.testing.assert_allclose(rank,baseic[arm],atol=1e-12,rtol=0,equal_nan=True)
        w=r.target_weights(s,profile)['long_short'].loc[signals].fillna(0)
        target[arm]=w
        w=w.reindex(dates)
        w.loc[signals[-1]+5*r.DAY]=0
        result=r.run_target_backtest(w,opens,events,quality,profile,signal_start=signals[0],
              signal_end=signals[-1],scenario_names=('all_costs',),force_exit_on_missing_open=True,
              settlement_prices=settlement)
        assert result['status']=='complete',(offset,arm,result['diagnostics'])
        b=result['scenarios']['all_costs']
        assert b['ledger'].index.equals(basenet.index)
        np.testing.assert_allclose(b['ledger']['return']*10000,basenet[arm],atol=1e-10,rtol=0)
        assert b['positions'].loc['2025-01-06':,a.FTM].eq(0).all()
        legs[arm]=attribution(b,opens,profile)
    delta=legs[TEST]-legs[BASE]
    by_side=delta.groupby(level=['date','side']).sum()
    by_side.to_csv(OUT/f'offset{offset}_daily_sides.csv')
    by_coin=delta.groupby([delta.index.get_level_values('date').to_period('Q'),
                           delta.index.get_level_values('symbol'),delta.index.get_level_values('side')]).sum()
    by_coin.index.names=['quarter','symbol','side']
    by_coin.to_csv(OUT/f'offset{offset}_quarter_coin_sides.csv')
    affected=(target[TEST]-target[BASE]).abs().gt(1e-12).any(axis=1)
    sequence=affected.ne(affected.shift()).cumsum()
    mapping=pd.DataFrame(dict(affected=affected,episode=sequence),index=signals)
    assignment=np.searchsorted(signals+profile.signal_delay_days*r.DAY,basenet.index,side='right')-1
    assert (assignment>=0).all()
    date_episodes=mapping.iloc[assignment].set_axis(basenet.index)
    mapping['month_segment']=mapping.index.to_period('M').astype(str)
    date_episodes['month_segment']=date_episodes.index.to_period('M').astype(str)
    side=by_side.net.unstack()
    net=basenet[[BASE,TEST]].copy()
    net['delta']=net[TEST]-net[BASE]
    np.testing.assert_allclose(side.sum(axis=1),net.delta,atol=1e-8,rtol=0)
    net=net.join(side.rename(columns={'long':'long_delta','short':'short_delta'})).join(date_episodes)
    ic=baseic[[BASE,TEST]].copy()
    ic['delta']=ic[TEST]-ic[BASE]
    ic=ic.join(mapping)
    net.to_csv(OUT/f'offset{offset}_daily_net.csv',index_label='date')
    ic.to_csv(OUT/f'offset{offset}_daily_ic.csv',index_label='date')
    print('ledger and sides verified',offset,flush=True)
    return offset,net,ic,by_side


def summarize(results):
    periods=[]
    episodes=[]
    stress=[]
    side_rows=[]
    for offset,net,ic,sides in results:
        for metric,frame,width in [('net_bp',net,10),('rank_ic',ic,2)]:
            cuts=[('all',frame),*((str(q),v) for q,v in frame.groupby(frame.index.to_period('Q')))]
            for quarter,x in cuts:
                g=x.dropna(subset=[BASE,TEST])
                if g.empty:
                    continue
                mean,lo,hi,n=study.interval(g.delta,width)
                periods.append(dict(offset=offset,metric=metric,quarter=quarter,n=n,base_level=g[BASE].mean(),
                    treatment_level=g[TEST].mean(),delta=mean,low90=lo,high90=hi,
                    sum_delta=g.delta.sum()))
        for quarter,idx in [('all',net.index),*((str(q),g.index) for q,g in net.groupby(net.index.to_period('Q')))]:
            s=sides.loc[idx]
            for leg,k in s.groupby(level='side'):
                q=k.droplevel('side').reindex(idx,fill_value=0)
                for component in COMP:
                    mean,lo,hi,n=study.interval(q[component],10)
                    side_rows.append(dict(offset=offset,quarter=quarter,side=leg,component=component,
                                          delta=mean,low90=lo,high90=hi,n=n,sum_delta=q[component].sum()))
        for scheme,col in [('target_episode','episode'),('calendar_month','month_segment')]:
            sums=net.groupby(col).delta.sum().sort_values(ascending=False)
            ranked=sums[sums.gt(TOL)]
            for seg,g in net.groupby(col):
                sig=(ic[col]==seg)
                episodes.append(dict(offset=offset,scheme=scheme,segment=seg,
                    ledger_start=str(g.index[0].date()),ledger_end=str(g.index[-1].date()),
                    signal_start=str(ic.index[sig][0].date()) if sig.any() else '',
                    signal_end=str(ic.index[sig][-1].date()) if sig.any() else '',
                    affected_signals=int(ic.loc[sig,'affected'].sum()),net_bp_sum=g.delta.sum(),
                    long_bp_sum=g.long_delta.sum(),short_bp_sum=g.short_delta.sum(),ledger_days=len(g),
                    rank_ic_mean=ic.loc[sig,'delta'].mean()))
            for k in (0,1,3,5):
                dropped=ranked.head(k).index
                for metric,frame,width in [('net_bp',net,10),('rank_ic',ic,2)]:
                    keep=~frame[col].isin(dropped)
                    mean,lo,hi,n=audit.masked_ci(frame.delta,keep,width)
                    x=frame.loc[keep,[BASE,TEST]].dropna()
                    stress.append(dict(offset=offset,scheme=scheme,metric=metric,requested_top=k,
                        excluded_count=len(dropped),excluded_segments='|'.join(map(str,dropped)),
                        delta=mean,low90=lo,high90=hi,n=n,base_level=x[BASE].mean(),treatment_level=x[TEST].mean()))
    for rows,name in [(periods,'quarterly_paired.csv'),(episodes,'segment_contributions.csv'),
                      (stress,'leave_top_segments_out.csv'),(side_rows,'side_attribution.csv')]:
        pd.DataFrame(rows).to_csv(OUT/name,index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=SOURCE/f'{NAME}_scores.parquet'
    paths=[r.H5,r.ORIGINAL,a.CONFIG,frozen,SOURCE/'audit.json',
           *(SOURCE/f'{NAME}_{i}_{m}_daily_levels.csv' for i in range(5) for m in ('net_bp','rank_ic'))]
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    digest=r.sha(r.H5)
    assert digest==json.loads((r.H5.parent/'manifest.json').read_text())['sha256']
    assert digest==json.loads((SOURCE/'audit.json').read_text())['snapshot_sha256']
    assert r.sha(a.CONFIG)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    old,new,_,eligible,events,quality,_=a.native_inputs()
    e=[r.make_labels(ctx['open'].where(ctx['open'].gt(0)),5).where(eligible) for ctx in (old,new)]
    labels=e[0].where(e[1].notna())
    pd.testing.assert_frame_equal(labels,e[1].where(e[0].notna()),check_exact=True)
    record=next(x for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records'] if x['symbol']==a.FTM)
    effective=pd.Timestamp(record['effective_date'])
    opens=new['open'].loc[r.START:r.END].copy()
    opens.loc[effective:,a.FTM]=np.nan
    settle=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns)
    settle.at[pd.Timestamp(record['last_valid_date']),a.FTM]=record['settlement_price']
    events=events[events.funding_time.ge(r.START.tz_localize('UTC'))&
        (~events.instrument.eq(a.FTM)|events.funding_time.lt(effective.tz_localize('UTC')))]
    scores=pd.read_parquet(frozen)
    cfg=json.loads(a.CONFIG.read_text())['execution']
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(worker,[(i,scores,opens,events,quality,settle,labels,cfg) for i in range(5)]))
    summarize(results)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    (OUT/'audit.json').write_text(json.dumps(dict(snapshot_sha256=digest,protected_stats_unchanged=True,
        archived_scores_sha256=r.sha(frozen),replay_ledgers_and_ic_exact_within_tolerance=True,
        reconciliation_bp_tolerance=1e-8,ftm_settlement=record),indent=2))


if __name__=='__main__':
    main()
