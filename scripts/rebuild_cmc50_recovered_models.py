"""Rebuild A2/E with the recovered shortlist and documented member feature projection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from Reinforcement_Learning.grammar import Evaluator, FEATURE_SETS, Node
from Reinforcement_Learning.pool import normalize
import scripts.replay_cmc50_research_h5 as replay

OUT=Path('outputs/cmc100_h5_recovery')
SCORE_ROOT=replay.OLD


def registered_definitions():
    """Load the pure fitting definitions without import-time reads of missing run files."""
    root=Path('Reinforcement_Learning/dfq_improvements')
    scope=dict(np=np,pd=pd,HistGradientBoostingRegressor=HistGradientBoostingRegressor)
    for filename,names in {
        'ceiling.py':{'_cross_rank','_label_rank','PanelData'},
        'ml_nested.py':{'causal_regimes','training_weights','_min_leaf','_estimator','predict'},
    }.items():
        path=root/filename
        tree=ast.parse(path.read_text(),filename=str(path))
        selected=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
        if {x.name for x in selected}!=names:
            raise ValueError(f'Missing registered definitions in {path}')
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),scope)
    return SimpleNamespace(**scope)


def parse_record(record):
    return Node(record['name'],tuple(parse_record(v) if isinstance(v,dict) else v for v in record['args']))


def fit_e(market,model_protocol):
    api=registered_definitions()
    panel=api.PanelData(market)
    regimes=api.causal_regimes(market.open)
    fits=pd.read_csv(SCORE_ROOT/'fits.csv')
    prediction=np.full(panel.eligible.shape,np.nan)
    receipts=[]
    for item in fits.itertuples(index=False):
        quarter=pd.Period(item.quarter,freq='Q')
        train=panel.dates[(panel.dates>=pd.Timestamp('2024-01-01'))&(panel.dates<=pd.Timestamp(item.train_end))]
        assert train[-1]+6*replay.DAY<=quarter.start_time
        assert len(train)==item.train_dates
        test=panel.dates[(panel.dates>=quarter.start_time)&(panel.dates<=min(quarter.end_time,replay.END))]
        selected=[panel.names.index(name) for name in item.features.split(',')]
        X,y,codes,weights,info=api.training_weights(panel,np.flatnonzero(panel.dates.isin(train)),regimes)
        model=api._estimator('gbdt',model_protocol,codes)
        model.fit(X[:,selected],y,sample_weight=weights)
        pred=api.predict(model,panel,selected,test)
        where=panel.dates.isin(test)
        prediction[where]=pred[where]
        receipts.append(dict(quarter=item.quarter,original_train_rows=item.train_rows,
                             rebuilt_train_rows=info['train_rows'],original_weight_min=item.weight_min,
                             rebuilt_weight_min=info['weight_min'],original_weight_max=item.weight_max,
                             rebuilt_weight_max=info['weight_max'],features=item.features))
        print('fit completed',item.quarter,info['train_rows'],flush=True)
    pd.DataFrame(receipts).to_csv(OUT/'independent_e_fits.csv',index=False)
    return prediction


def main():
    replay.OUT=OUT/'independent_daily'
    replay.OUT.mkdir(exist_ok=True)
    reference=pd.read_parquet(SCORE_ROOT/'scores.parquet')
    columns=reference['A2'].columns
    short=OUT/'recovered/shortlist.json'
    assert replay.sha(short)=='8504f34c74e1b60c5b542461cfc1afd410296b99f97d328c6c4275627657323b'
    shortlist=json.loads(short.read_text())
    protocol=json.loads((SCORE_ROOT/'protocol.json').read_text())
    config_path=OUT/'recovered/training_config.json'
    assert replay.sha(config_path)=='63ed085ec6a1161c5ee9d6607d6875b5aa0b82620cb06072a4e37d758eb3e0c3'
    config=json.loads(config_path.read_text())
    assert config['rebalance_days']==config['label_days']==5 and config['train_stride']==1
    assert replay.resolve_profile('perp_1d',{'rebalance_days':5,**config['execution']})==replay.frozen_profile()
    inputs=[replay.H5,replay.ORIGINAL,short,config_path]
    protected={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs}
    assert replay.sha(replay.H5)==json.loads(replay.H5.with_name('manifest.json').read_text())['sha256']
    store=replay.ResearchStore(replay.H5)
    ctx,universe,funding=replay.h5_inputs(store,columns,replay.MATURITY)
    provider=replay.DataProvider(replay.ORIGINAL,as_of=replay.MATURITY)
    quality=provider.get_quality(start=replay.HIST,end=replay.MATURITY,symbols=columns)
    dates=ctx['open'].index
    q=replay._quality_mask_from_frame(quality,expected=(dates,columns))
    eligible=universe&q&ctx['open'].gt(0)&ctx['close'].gt(0)
    temp=funding.assign(date=funding.funding_time.dt.tz_localize(None).dt.normalize(),venue_symbol=funding.instrument)
    ctx['funding']=temp.groupby(['date','venue_symbol']).funding_rate.mean().unstack().reindex(index=dates,columns=columns).where(universe)
    exact=OUT/'recovered/ext_v2_test.h5'
    projected=OUT/'ext_v2_cmc50_member_projection.h5'
    source=exact if exact.exists() else projected
    expected=('6e32a4751bfd383180b218ec57065170272beb23c712942d54cce67fc7c2f330' if source==exact else
              json.loads((OUT/'feature_projection_manifest.json').read_text())['sha256'])
    assert replay.sha(source)==expected
    with pd.HDFStore(source,'r') as features:
        for key in features.keys():
            if key.startswith('/ext_features/'):
                ctx[key.rsplit('/',1)[-1]]=features[key].reindex(index=dates,columns=columns)
    evaluator=Evaluator(ctx,eligible,features=FEATURE_SETS['ext_v2'])
    total=np.zeros(eligible.shape)
    for member in shortlist['base']:
        term=parse_record(member['ast'])
        assert term.formula()==member['formula'] and list(term.rpn())==member['rpn']
        total+=member['weight']*normalize(evaluator(term).to_numpy(),eligible.to_numpy(),fill=True)
    a2=pd.DataFrame(total,index=dates,columns=columns).where(eligible)
    labels=replay.make_labels(ctx['open'].where(ctx['open'].gt(0)),5).where(eligible)
    if config['label_transform']=='cross_section_zscore':
        labels=pd.DataFrame(normalize(labels.to_numpy(),eligible.to_numpy(),fill=False),index=dates,columns=columns)
    market=SimpleNamespace(open=ctx['open'],eligible=eligible,labels=labels,evaluator=evaluator)
    prediction=fit_e(market,protocol['model'])
    e=pd.DataFrame(prediction,index=dates,columns=columns)
    overlay=pd.DataFrame(normalize(a2.to_numpy()+protocol['weight']*normalize(prediction,eligible.to_numpy(),fill=True),
                                   eligible.to_numpy(),fill=True),index=dates,columns=columns)
    _,classes=replay.gate(ctx,eligible)
    score={arm:z.loc[replay.START:replay.END] for arm,z in zip(replay.ARMS,(a2,overlay,overlay.where(classes.eq('high'),a2,axis=0)))}
    rows=[dict(arm=arm,**replay.compare(reference[arm],score[arm])) for arm in replay.ARMS]
    if '--verify-recovered-config' in sys.argv:
        earlier=pd.read_parquet(OUT/'independent_scores.parquet')
        configuration_check=pd.DataFrame([dict(arm=arm,**replay.compare(earlier[arm],score[arm])) for arm in replay.ARMS])
        configuration_check.to_csv(OUT/'restored_config_equivalence.csv',index=False)
        if not configuration_check[['mask_diff','changed']].to_numpy().any():
            (OUT/'restored_config_verified.json').write_text(json.dumps({'training_config_sha256':replay.sha(config_path),
                'effective_execution_matches_registry':True,'label_transform_rechecked':config['label_transform'],
                'score_tolerance':1e-12,'identical_to_completed_fitting_scores':True},indent=2))
            return
        raise RuntimeError('Restored training config generated different scores')
    pd.DataFrame(rows).to_csv(OUT/'independent_score_differences.csv',index=False)
    pd.concat({**score,'E':e.loc[replay.START:replay.END]},axis=1).to_parquet(OUT/'independent_scores.parquet')
    old_open=provider.get_single_data('open',start=replay.HIST,end=replay.MATURITY).reindex(columns=columns)
    old_events=provider.get_funding(start=replay.START,end=replay.MATURITY,symbols=columns)
    events=funding.loc[funding.funding_time.ge(replay.START.tz_localize('UTC'))]
    tasks=[(i,score,reference,classes.eq('high'),eligible,ctx['open'],events,quality,old_open,old_events) for i in range(5)]
    with ProcessPoolExecutor(max_workers=5,initializer=init_worker) as pool:
        results=[r for batch in pool.map(replay.replay,tasks) for r in batch]
    pd.DataFrame(results).to_csv(OUT/'independent_five_anchor_differences.csv',index=False)
    assert protected=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs}
    (OUT/'independent_audit.json').write_text(json.dumps(dict(ext_source=str(source),ext_sha256=expected,
        model=protocol['model'],training_config='effective recipe from registered code and quarterly receipts',
        original_training_config_file_recovered=True,protected_stats_unchanged=True),indent=2))


def init_worker():
    replay.OUT=OUT/'independent_daily'


if __name__=='__main__':
    main()
