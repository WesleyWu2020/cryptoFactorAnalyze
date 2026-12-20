"""Align archived CMC50 E training inputs and replay on a shared execution market."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.grammar import Evaluator, FEATURE_SETS
from Reinforcement_Learning.pool import normalize
from scripts import attribute_cmc50_e_inputs as a

r=a.r
OUT=Path('outputs/cmc100_h5_e_alignment')
PREVIOUS=Path('outputs/cmc100_h5_e_attribution')
STAGES=('common_state','common_labels','common_sample')


def panel_for(api,ctx,features,eligible,returns):
    normalized=pd.DataFrame(normalize(returns.to_numpy(),eligible.to_numpy(),fill=False),
                            index=returns.index,columns=returns.columns)
    evaluator=Evaluator({**ctx,**features},eligible,features=FEATURE_SETS['ext_v2'])
    return api.PanelData(SimpleNamespace(open=ctx['open'],eligible=eligible,labels=normalized,evaluator=evaluator))


def common_open_at_day_end(old,new,store):
    """The legacy date is a UTC daily bar key. Require H5 availability by that day's end."""
    native=store.read_native(venue='binance',dataset='perp_1d',instruments=old.columns,
                             start=r.HIST,end=r.MATURITY+r.DAY,fields=['open'])
    decision=(native.event_time_ms//86_400_000+1)*86_400_000
    known=native.loc[native.available_at_ms.le(decision)].copy()
    late_count=len(native)-len(known)
    known['date']=pd.to_datetime(known.event_time_ms,unit='ms')
    known=r.pivot(known,'open',old.index,old.columns)
    pd.testing.assert_frame_equal(known,new)
    shared=old.notna()&known.notna()
    np.testing.assert_array_equal(old.where(shared).to_numpy(),known.where(shared).to_numpy())
    return known.where(shared),late_count


def fit_check(api,panels,eligible,regimes,params):
    base=pd.read_parquet(PREVIOUS/'e_step_scores.parquet')
    baseline={'old':base['old'],'h5':base['state_weights']}
    dates=eligible.index
    score_index=base.index
    preds={stage:{side:pd.DataFrame(np.nan,index=score_index,columns=eligible.columns) for side in ('old','h5')}
           for stage in STAGES}
    results=[]
    row_receipts=[]
    for fit in pd.read_csv(r.OLD/'fits.csv').itertuples(index=False):
        quarter=pd.Period(fit.quarter,freq='Q')
        train=np.flatnonzero((dates>=pd.Timestamp('2024-01-01'))&(dates<=pd.Timestamp(fit.train_end)))
        test=score_index[score_index.to_period('Q')==quarter]
        assert len(train)==fit.train_dates and dates[train[-1]]+6*r.DAY<=quarter.start_time
        models={}
        raw=a.deltas(baseline['old'].loc[test],baseline['h5'].loc[test])
        for stage in STAGES:
            arrays={}
            for side in ('old','h5'):
                p=panels[stage,side]
                ids=[p.names.index(f) for f in fit.features.split(',')]
                X,y,codes,weights,info=api.training_weights(p,train,regimes)
                X=X[:,ids]
                key=a.signature(X,y,codes,weights)
                if key not in models:
                    model=api._estimator('gbdt',params,codes)
                    model.fit(X,y,sample_weight=weights)
                    models[key]=model
                selected=dates.isin(test)
                pred=api.predict(models[key],p,ids,test)[selected]
                preds[stage][side].loc[test]=pred
                mask=p.eligible[train]&np.isfinite(p.y[train])
                weight_grid=np.full(mask.shape,np.nan)
                weight_grid[mask]=weights
                arrays[side]=(mask,weight_grid,p.y[train],p.X[train][:,:,ids],pred)
                row_receipts.append(dict(quarter=fit.quarter,stage=stage,side=side,train_rows=len(y),
                                         weight_min=weights.min(),weight_max=weights.max(),features=fit.features))
            om,ow,oy,ox,op=arrays['old']
            hm,hw,hy,hx,hp=arrays['h5']
            common=om&hm
            d=a.deltas(op,hp)
            if stage=='common_sample':
                np.testing.assert_array_equal(om,hm)
                np.testing.assert_array_equal(oy,hy)
                np.testing.assert_array_equal(ow,hw)
            results.append(dict(quarter=fit.quarter,stage=stage,train_dates=len(train),old_train_rows=int(om.sum()),
                h5_train_rows=int(hm.sum()),sample_xor=int((om^hm).sum()),shared_weight_changed=a.deltas(ow[common],hw[common])['changed'],
                shared_label_changed=a.deltas(oy[common],hy[common])['changed'],
                shared_feature_changed=a.deltas(ox[common],hx[common])['changed'],
                native_score_changed=raw['changed'],native_score_max_abs=raw['max_abs'],
                **{f'score_{k}':v for k,v in d.items()}))
        print(fit.quarter,'models',len(models),flush=True)
    pd.DataFrame(results).to_csv(OUT/'quarterly_alignment.csv',index=False)
    pd.DataFrame(row_receipts).to_csv(OUT/'fit_receipts.csv',index=False)
    pd.concat({(stage,side):frame for stage,sides in preds.items() for side,frame in sides.items()},axis=1).to_parquet(OUT/'aligned_e_scores.parquet')
    return preds


def worker():
    a.OUT=OUT


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=[r.H5,r.ORIGINAL,a.PROJECTION,a.CONFIG,a.SHORT,r.OLD/'fits.csv',PREVIOUS/'e_step_scores.parquet']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs}
    config=json.loads(a.CONFIG.read_text())
    assert config['label_transform']=='cross_section_zscore' and config['label_days']==5 and config['train_stride']==1
    assert r.sha(a.CONFIG)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    assert r.sha(a.PROJECTION)==json.loads((a.RECOVERY/'feature_projection_manifest.json').read_text())['sha256']
    assert r.sha(r.H5)==json.loads((r.H5.parent/'manifest.json').read_text())['sha256']
    old,new,fixed,eligible,events,quality,_=a.native_inputs()
    common_open,late=common_open_at_day_end(old['open'],new['open'],r.ResearchStore(r.H5))
    api=a.registered_definitions()
    regimes=api.causal_regimes(common_open)
    cutoff=pd.Timestamp('2024-03-26')
    pd.testing.assert_series_equal(regimes.loc[:cutoff],api.causal_regimes(common_open.loc[:cutoff]))
    raw=[r.make_labels(ctx['open'].where(ctx['open'].gt(0)),5).where(eligible) for ctx in (old,new)]
    shared=raw[0].notna()&raw[1].notna()
    common_label=raw[0].where(shared)
    np.testing.assert_array_equal(common_label.to_numpy(),raw[1].where(shared).to_numpy())
    panels={}
    for side,ctx,labels in zip(('old','h5'),(old,new),raw):
        # Retain side-only labels until the shared-sample step.
        filled=common_label.combine_first(labels)
        assert filled.notna().equals(labels.notna())
        panels['common_state',side]=panel_for(api,ctx,fixed,eligible,labels)
        panels['common_labels',side]=panel_for(api,ctx,fixed,eligible,filled)
        panels['common_sample',side]=panel_for(api,ctx,fixed,eligible,common_label)
    protocol=json.loads((r.OLD/'protocol.json').read_text())
    preds=fit_check(api,panels,eligible,regimes,protocol['model'])
    a2=a.point_a2(new,fixed,eligible,json.loads(a.SHORT.read_text()))
    _,g=r.gate(new,eligible)
    left=a.score_set(preds['common_sample']['old'],a2,g.eq('high'),protocol['weight'],eligible)
    right=a.score_set(preds['common_sample']['h5'],a2,g.eq('high'),protocol['weight'],eligible)
    record=next(x for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records'] if x['symbol']==a.FTM)
    last=pd.Timestamp(record['last_valid_date'])
    effective=pd.Timestamp(record['effective_date'])
    opens=new['open'].loc[r.START:r.END].copy()
    opens.loc[effective:,a.FTM]=np.nan
    settlement=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns)
    settlement.at[last,a.FTM]=record['settlement_price']
    target_mask=eligible.loc[r.START:r.END].copy()
    target_mask.loc[effective:,a.FTM]=False
    common_events=events[events.funding_time.ge(r.START.tz_localize('UTC'))&
        (~events.instrument.eq(a.FTM)|events.funding_time.lt(effective.tz_localize('UTC')))]
    label_open=new['open'].copy()
    label_open.loc[effective:,a.FTM]=np.nan
    evaluation=r.make_labels(label_open.where(label_open.gt(0)),5).where(eligible)
    tasks=[(i,left,right,opens,common_events,quality,target_mask,settlement,evaluation,config) for i in range(5)]
    with ProcessPoolExecutor(max_workers=5,initializer=worker) as pool:
        rows=[x for batch in pool.map(a.backtest,tasks) for x in batch]
    pd.DataFrame(rows).to_csv(OUT/'five_anchor_differences.csv',index=False)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs}
    epoch_opt=pd.DataFrame({'shared_open_count':common_open.count(axis=1),'state':regimes})
    epoch_opt.to_csv(OUT/'common_state_daily.csv',index_label='date')
    (OUT/'audit.json').write_text(json.dumps(dict(protected_stats_unchanged=True,h5_late_open_rows_excluded=late,
        source_stats=before,first_training_state_prefix_exact=True,settlement=record),indent=2))


if __name__=='__main__':
    main()
