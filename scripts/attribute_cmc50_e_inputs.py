"""Isolate CMC50 E input changes with a common, read-only execution market."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.grammar import Evaluator, FEATURE_SETS
from Reinforcement_Learning.pool import daily_ic, normalize
from scripts import replay_cmc50_research_h5 as r
from scripts.rebuild_cmc50_recovered_models import registered_definitions, parse_record

OUT=Path('outputs/cmc100_h5_e_attribution')
RECOVERY=Path('outputs/cmc100_h5_recovery')
PROJECTION=RECOVERY/'ext_v2_cmc50_member_projection.h5'
CONFIG=RECOVERY/'recovered/training_config.json'
SHORT=RECOVERY/'recovered/shortlist.json'
FTM='FTMUSDT'
ARMS=('E','A2+E','High dispersion A2+E')
STEPS=('old','daily','funding','label_values','sample','state_weights')
EPS=1e-12


def deltas(a,b):
    a,b=np.asarray(a),np.asarray(b)
    good=np.isfinite(a)&np.isfinite(b)
    d=np.abs(a[good]-b[good])
    return dict(common=int(good.sum()),mask_diff=int((np.isfinite(a)^np.isfinite(b)).sum()),
                changed=int((d>EPS).sum()),max_abs=float(d.max(initial=0)))


def native_inputs():
    saved=pd.read_parquet(r.OLD/'scores.parquet')
    columns=saved['A2'].columns
    provider=r.DataProvider(r.ORIGINAL,as_of=r.MATURITY)
    old_frame=pd.read_hdf(r.ORIGINAL,'klines_daily',mode='r')
    old_frame=old_frame.loc[old_frame.symbol.isin(columns)&old_frame.date.between(r.HIST,r.MATURITY)]
    dates=pd.date_range(r.HIST,r.MATURITY,name='date')
    old={field:old_frame.pivot(index='date',columns='symbol',values=field).reindex(index=dates,columns=columns).rename_axis(columns=None)
         for field in r.FIELDS}
    old['funding']=provider.get_single_data('funding',start=r.HIST,end=r.MATURITY).reindex(columns=columns)
    research=r.ResearchStore(r.H5)
    new,universe,events=r.h5_inputs(research,columns,r.MATURITY)
    pd.testing.assert_frame_equal(universe,provider.get_universe(start=r.HIST,end=r.MATURITY).reindex(columns=columns))
    quality=provider.get_quality(start=r.HIST,end=r.MATURITY,symbols=columns)
    q=r._quality_mask_from_frame(quality,expected=(dates,columns))
    eligibility=[universe&q&ctx['open'].gt(0)&ctx['close'].gt(0) for ctx in (old,new)]
    pd.testing.assert_frame_equal(*eligibility)
    eligible=eligibility[0]
    funded=events.assign(date=events.funding_time.dt.tz_localize(None).dt.normalize())
    new['funding']=funded.groupby(['date','instrument']).funding_rate.mean().unstack().reindex(index=dates,columns=columns).where(universe)
    fixed={}
    with pd.HDFStore(PROJECTION,'r') as hdf:
        for key in hdf.keys():
            if key.startswith('/ext_features/'):
                fixed[key.rsplit('/',1)[-1]]=hdf[key].reindex(index=dates,columns=columns)
    return old,new,fixed,eligible,events,quality,saved


def construct_panels(api,old,new,fixed,eligible):
    def label(x):
        return r.make_labels(x.open.where(x.open.gt(0)),5).where(eligible)
    a=label(SimpleNamespace(**old))
    b=label(SimpleNamespace(**new))
    retain=b.where(a.notna()).combine_first(a).where(a.notna())
    contexts=[old,dict(new,funding=old['funding']),new,new,new,new]
    labels=[a,a,a,retain,b,b]
    panels=[]
    for context,y in zip(contexts,labels):
        y=pd.DataFrame(normalize(y.to_numpy(),eligible.to_numpy(),fill=False),index=y.index,columns=y.columns)
        evaluator=Evaluator({**context,**fixed},eligible,features=FEATURE_SETS['ext_v2'])
        panels.append(api.PanelData(SimpleNamespace(open=context['open'],eligible=eligible,labels=y,evaluator=evaluator)))
    panels += [panels[0]]
    return panels,a,b


def signature(*arrays):
    sha=hashlib.sha256()
    for item in arrays:
        contiguous=np.ascontiguousarray(item)
        sha.update(repr((contiguous.shape,contiguous.dtype.str)).encode())
        sha.update(memoryview(contiguous).cast('B'))
    return sha.hexdigest()


def fit_all(api,panels,regimes,model_cfg):
    names=(*STEPS,'weights_only')
    output={name:np.full(panels[0].eligible.shape,np.nan) for name in names}
    overlap=[]
    quarter_rows=[]
    fits=pd.read_csv(r.OLD/'fits.csv')
    for row in fits.itertuples(index=False):
        quarter=pd.Period(row.quarter,freq='Q')
        panel=panels[0]
        train=np.flatnonzero((panel.dates>=pd.Timestamp('2024-01-01'))&(panel.dates<=pd.Timestamp(row.train_end)))
        assert len(train)==row.train_dates and panel.dates[train[-1]]+6*r.DAY<=quarter.start_time
        test=panel.dates[(panel.dates>=quarter.start_time)&(panel.dates<=min(quarter.end_time,r.END))]
        selected=[panel.names.index(name) for name in row.features.split(',')]
        test_rows=panel.dates.isin(test)
        previous=None
        cache={}
        for j,(name,panel) in enumerate(zip(names,panels)):
            regime=regimes[int(name in ('state_weights','weights_only'))]
            X,y,codes,w,info=api.training_weights(panel,train,regime)
            X=X[:,selected]
            rowmask=panel.eligible[train]&np.isfinite(panel.y[train])
            key=signature(X,y,codes,w)
            if key not in cache:
                model=api._estimator('gbdt',model_cfg,codes)
                model.fit(X,y,sample_weight=w)
                cache[key]=model
            score=api.predict(cache[key],panel,selected,test)[test_rows]
            output[name][test_rows]=score
            if j==0:
                root=(X,y,w,rowmask,score,regime)
            reference=root if previous is None or name=='weights_only' else previous
            old_X,old_y,old_w,old_mask,old_score,old_regime=reference
            same_rows=np.array_equal(old_mask,rowmask)
            train_d=deltas(old_X,X) if same_rows else {}
            label_d=deltas(old_y,y) if same_rows else {}
            weight_d=deltas(old_w,w) if same_rows else {}
            score_d=deltas(old_score,score)
            lead=np.flatnonzero(np.any((np.abs(score-old_score)>EPS)| (np.isfinite(score)^np.isfinite(old_score)),axis=1))
            quarter_rows.append(dict(quarter=row.quarter,step=name,relative_to='old' if j==0 or name=='weights_only' else names[j-1],
                train_rows=len(y),saved_train_rows=row.train_rows,rows_added=int((~old_mask&rowmask).sum()),
                rows_removed=int((old_mask&~rowmask).sum()),train_feature_cells_changed=train_d.get('changed'),
                training_rank_labels_changed=label_d.get('changed'),weights_changed=weight_d.get('changed'),
                regime_dates_changed=int(old_regime.iloc[train].ne(regime.iloc[train]).sum()),
                weight_min=w.min(),weight_max=w.max(),saved_weight_min=row.weight_min,saved_weight_max=row.weight_max,
                first_score_difference=str(test[lead[0]].date()) if len(lead) else '',
                **{f'step_score_{k}':v for k,v in score_d.items()},
                **{f'vs_old_score_{k}':v for k,v in deltas(root[4],score).items()}))
            if j==0:
                old_mask_for_quarter=rowmask
            if name=='state_weights':
                changed=np.argwhere(old_mask_for_quarter^rowmask)
                for ti,ci in changed:
                    overlap.append((row.quarter,panel.dates[train[ti]],panel.columns[ci],
                                    bool(old_mask_for_quarter[ti,ci]),bool(rowmask[ti,ci])))
            previous=(X,y,w,rowmask,score,regime)
        print('quarter',row.quarter,'unique fits',len(cache),flush=True)
    pd.DataFrame(quarter_rows).to_csv(OUT/'quarterly_substitutions.csv',index=False)
    pd.DataFrame(overlap,columns=['quarter','signal_date','symbol','old_train','h5_train']).to_csv(OUT/'training_sample_differences.csv',index=False)
    return {name:pd.DataFrame(x,index=panels[0].dates,columns=panels[0].columns).loc[r.START:r.END] for name,x in output.items()}


def point_a2(ctx,fixed,eligible,shortlist):
    evaluator=Evaluator({**ctx,**fixed},eligible,features=FEATURE_SETS['ext_v2'])
    total=np.zeros(eligible.shape)
    for member in shortlist['base']:
        term=parse_record(member['ast'])
        assert term.formula()==member['formula']
        total+=member['weight']*normalize(evaluator(term).to_numpy(),eligible.to_numpy(),fill=True)
    return pd.DataFrame(total,index=eligible.index,columns=eligible.columns).where(eligible).loc[r.START:r.END]


def score_set(pred,a2,high,weight,eligible):
    mask=eligible.loc[pred.index].to_numpy()
    overlay=pd.DataFrame(normalize(a2.to_numpy()+weight*normalize(pred.to_numpy(),mask,fill=True),
                                   mask,fill=True),index=pred.index,columns=pred.columns)
    return dict(zip(ARMS,(pred,overlay,overlay.where(high,a2,axis=0))))


def backtest(task):
    offset,left,right,opens,events,quality,targets_mask,settlement,labels,config=task
    profile=r.resolve_profile('perp_1d',{'rebalance_days':5,**config['execution']})
    profile=replace(profile,anchor_date=str((pd.Timestamp(profile.anchor_date)+offset*r.DAY).date()))
    dates=opens.index
    exe=dates+profile.signal_delay_days*r.DAY
    days=dates[((exe-pd.Timestamp(profile.anchor_date)).days%5==0)&(exe+5*r.DAY<=r.END)]
    rows=[]
    ledgers={}
    for arm in ARMS:
        for mode,scores in [('old',left),('h5',right)]:
            s=scores[arm].loc[days]
            rank,n=daily_ic(s.to_numpy(),labels.reindex(days).to_numpy(),rank=True)
            ic=pd.Series(np.where(n>=8,rank,np.nan),index=days)
            target=r.target_weights(scores[arm].where(targets_mask),profile)['long_short'].loc[days].fillna(0).reindex(dates)
            target.loc[days[-1]+5*r.DAY]=0
            result=r.run_target_backtest(target,opens,events,quality,profile,signal_start=days[0],
                signal_end=days[-1],scenario_names=('all_costs',),force_exit_on_missing_open=True,
                settlement_prices=settlement)
            assert result['status']=='complete',(offset,arm,mode,result['diagnostics'])
            book=result['scenarios']['all_costs']
            orders=book['orders']
            explicit=orders.loc[orders.instrument.eq(FTM)&orders.reason.eq('contract_settlement')&orders.status.eq('filled')]
            if len(explicit):
                assert len(explicit)==1 and explicit.price.iat[0]==settlement[FTM].dropna().iat[0]
                assert book['positions'].loc[explicit.date.iat[0]:,FTM].eq(0).all()
            ledgers[arm,mode,'net_bp']=book['ledger']['return']*10000
            ledgers[arm,mode,'rank_ic']=ic
            ledgers[arm,mode,'ftm_qty']=book['positions'][FTM]
        a,b=ledgers[arm,'old','net_bp'].align(ledgers[arm,'h5','net_bp'],join='inner')
        ai,bi=ledgers[arm,'old','rank_ic'].align(ledgers[arm,'h5','rank_ic'],join='inner')
        shared=ai.notna()&bi.notna()
        sc=deltas(left[arm].loc[days],right[arm].loc[days])
        rows.append(dict(offset=offset,arm=arm,paired_ledger_days=len(a),paired_ic_days=int(shared.sum()),
            net_old_bp=a.mean(),net_h5_bp=b.mean(),net_delta_bp=(b-a).mean(),
            ic_old=ai[shared].mean(),ic_h5=bi[shared].mean(),ic_delta=(bi[shared]-ai[shared]).mean(),
            **{f'score_{k}':v for k,v in sc.items()}))
        print('offset',offset,arm,flush=True)
    pd.DataFrame(ledgers).to_csv(OUT/f'offset{offset}_daily.csv',index_label='date')
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[r.H5,r.ORIGINAL,PROJECTION,CONFIG,SHORT,r.OLD/'fits.csv']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    assert r.sha(PROJECTION)==json.loads((RECOVERY/'feature_projection_manifest.json').read_text())['sha256']
    assert r.sha(CONFIG)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    assert r.sha(SHORT)=='8504f34c74e1b60c5b542461cfc1afd410296b99f97d328c6c4275627657323b'
    assert r.sha(r.H5)==json.loads((r.H5.parent/'manifest.json').read_text())['sha256']
    config=json.loads(CONFIG.read_text())
    assert (config['label_days'],config['train_stride'],config['label_transform'])==(5,1,'cross_section_zscore')
    protocol=json.loads((r.OLD/'protocol.json').read_text())
    api=registered_definitions()
    old,new,fixed,eligible,events,quality,saved=native_inputs()
    print('built inputs',flush=True)
    panels,old_y,new_y=construct_panels(api,old,new,fixed,eligible)
    history_mask=old['open'].notna()&new['open'].notna()
    shared_old=old['open'].where(history_mask)
    states=[api.causal_regimes(ctx['open']) for ctx in (old,new)]
    shared_states=api.causal_regimes(shared_old)
    pd.DataFrame({'old_state':states[0],'h5_state':states[1],'shared_open_mask_state':shared_states,
        'old_open_count':old['open'].count(axis=1),'h5_open_count':new['open'].count(axis=1),
        'old_open_median':old['open'].median(axis=1),'h5_open_median':new['open'].median(axis=1),
        'shared_open_mask_median':shared_old.median(axis=1)}).to_csv(OUT/'state_inputs_daily.csv',index_label='date')
    changes=[]
    for name in (*r.FIELDS,'funding'):
        changes.append(dict(item=name,scope='all',**deltas(old[name],new[name])))
        changes.append(dict(item=name,scope='eligible',**deltas(old[name].where(eligible),new[name].where(eligible))))
    changes.append(dict(item='raw_forward_label',scope='eligible',**deltas(old_y,new_y)))
    pd.DataFrame(changes).to_csv(OUT/'input_differences.csv',index=False)
    preds=fit_all(api,panels,states,protocol['model'])
    audit_scores=pd.read_parquet(RECOVERY/'independent_scores.parquet')
    audit_pred=deltas(audit_scores['E'],preds['state_weights'])
    a2=point_a2(new,fixed,eligible,json.loads(SHORT.read_text()))
    _,g=r.gate(new,eligible)
    left=score_set(preds['old'],a2,g.eq('high'),protocol['weight'],eligible)
    right=score_set(preds['state_weights'],a2,g.eq('high'),protocol['weight'],eligible)
    old_frozen=deltas(saved['A2+E'],left['A2+E'])
    pd.concat(preds,axis=1).to_parquet(OUT/'e_step_scores.parquet')
    record=next(x for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records'] if x['symbol']==FTM)
    last_date=pd.Timestamp(record['last_valid_date'])
    effective=pd.Timestamp(record['effective_date'])
    opens=new['open'].loc[r.START:r.END].copy()
    opens.loc[effective:,FTM]=np.nan
    settlement=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns)
    settlement.at[last_date,FTM]=record['settlement_price']
    target_universe=eligible.loc[r.START:r.END].copy()
    target_universe.loc[effective:,FTM]=False
    label_open=new['open'].copy()
    label_open.loc[effective:,FTM]=np.nan
    common_labels=r.make_labels(label_open.where(label_open.gt(0)),5).where(eligible)
    common_events=events[events.funding_time.ge(r.START.tz_localize('UTC'))&
        (~events.instrument.eq(FTM)|events.funding_time.lt(effective.tz_localize('UTC')))]
    meta=dict(projection_sha256=r.sha(PROJECTION),config_sha256=r.sha(CONFIG),
        independent_h5_e_match=audit_pred,old_overlay_vs_archived=old_frozen,settlement=record,
        old_market_sha256=r.sha(r.ORIGINAL),original_frozen_market_sha256=protocol['original_sha256'])
    (OUT/'fit_audit.json').write_text(json.dumps(meta,indent=2))
    tasks=[(i,left,right,opens,common_events,quality,target_universe,settlement,common_labels,config) for i in range(5)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=[row for block in pool.map(backtest,tasks) for row in block]
    pd.DataFrame(rows).to_csv(OUT/'five_anchor_differences.csv',index=False)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    (OUT/'final_audit.json').write_text(json.dumps({**meta,'source_stats_unchanged':True},indent=2))


if __name__=='__main__':
    main()
