"""Forward comparison of three A2 books with frozen September E choices."""
import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_cmc50_source_ablation import (
    OUT as DEVELOPMENT, CONTROL, STORE, digest, ceiling, e, ml_nested,
    ml_objective_monthly, source_panels,
)
from factor_common.labels import label_dates
from Reinforcement_Learning.pool import normalize

OUT = Path('outputs/cmc50_premium_q4')
FROZEN = OUT/'frozen_protocol.json'
SNAPSHOT = DEVELOPMENT/'cmc50_source_features.h5'
CHOICES = CONTROL/'fits_2026Q1Q3.csv'
PREMIUM = ['premium_mean','premium_last','premium_std']
START, END = pd.Timestamp('2026-10-01'), pd.Timestamp('2026-11-30')
SOURCE_E = source_panels.INPUTS/'ext_v2_test.h5'


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if FROZEN.exists():
        raise FileExistsError(FROZEN)
    last = pd.read_csv(CHOICES).set_index('month').loc['2026-09']
    params = next(c for c in ml_nested.SHALLOW_GRID if c['name']==last.config)
    shortlist_path = source_panels.RUN/'shortlist.json'
    shortlist = e.runner.load(shortlist_path)
    magnitude = float((shortlist.get('magnitude') or e.net_eval.magnitude_stats(shortlist['base']))['new'])
    design = dict(
        score_start=str(START.date()), score_end=str(END.date()), snapshot_maturity='2026-12-06',
        config_origin='September 2026 deployed E choices', features=last.features.split(','),
        premium_features=PREMIUM, model_config=params, overlay_magnitude=magnitude,
        fitting='two expanding monthly fits with fixed feature names, fixed hyperparameters and original E purge',
        common_coverage='CMC50 eligible and complete three Premium Index features',
        pair_intervals=dict(block_days=10,draws=4000,seed=20261215,nominal_level=.90),
        history='October–November outside source-ablation scoring; reused in a separate E regime-guard study',
        inputs={str(path):digest(path) for path in (STORE,SNAPSHOT,CHOICES,SOURCE_E,shortlist_path)},
        code_sha256=digest(Path(__file__)),
    )
    FROZEN.write_text(json.dumps(design,ensure_ascii=False,indent=2)+'\n')
    print(FROZEN,flush=True)


def run():
    design=json.loads(FROZEN.read_text())
    for path,sha in design['inputs'].items():
        assert digest(Path(path))==sha, path
    assert digest(Path(__file__))==design['code_sha256']
    market=source_panels.data_market('test')
    dates=market.open.index
    assert dates.max()==pd.Timestamp(design['snapshot_maturity'])
    with pd.HDFStore(SNAPSHOT,'r') as store:
        added={name:store[f'/premium/{name}'].reindex_like(market.open) for name in design['premium_features']}
    mask=market.eligible & np.logical_and.reduce([np.isfinite(frame) for frame in added.values()])
    matched=copy(market)
    matched.eligible=mask
    matched.labels=market.labels.where(mask)
    plain=ceiling.PanelData(matched)
    extended=copy(plain)
    extended.names=[*plain.names,*added]
    extended.X=np.concatenate([plain.X,np.stack([
        ceiling._cross_rank(x.to_numpy(),plain.eligible) for x in added.values()],axis=-1)],axis=-1)
    extended.P=len(extended.names)
    regimes=ml_nested.causal_regimes(market.open)
    predictions={}
    fits=[]
    for key,panel,names in [('e',plain,design['features']),
                            ('premium',extended,[*design['features'],*design['premium_features']])]:
        chosen=[panel.names.index(name) for name in names]
        values=np.full((panel.T,panel.N),np.nan)
        for month in (10,11):
            month_start=pd.Timestamp(year=2026,month=month,day=1)
            month_end=month_start+pd.offsets.MonthEnd(0)
            train_start,train_end=e.train_bounds(month_start)
            train=dates[(dates>=train_start)&(dates<=train_end)]
            test=dates[(dates>=month_start)&(dates<=month_end)]
            _,exits=label_dates(train,market.config['label_days'])
            assert exits[-1]<=month_start
            _,prediction,info=ml_objective_monthly.fit_variant(
                panel,train,test,chosen,design['model_config'],regimes)
            values[dates.isin(test)]=prediction[dates.isin(test)]
            fits.append(dict(model=key,month=str(month_start.to_period('M')),train_end=str(train_end.date()),
                             last_label_exit=str(exits[-1].date()),**info))
        predictions[key]=values
    shortlist=e.runner.load(source_panels.RUN/'shortlist.json')
    a2=e.source_v4.base_scores(market,shortlist['base']).where(mask)
    magnitude=design['overlay_magnitude']
    score_panels={'A2':a2}
    for key,name in [('e','A2 + E'),('premium','A2 + E + Premium Index')]:
        scores=normalize(a2.to_numpy()+magnitude*normalize(predictions[key],plain.eligible,fill=True),
                         plain.eligible,fill=True)
        score_panels[name]=pd.DataFrame(scores,index=dates,columns=market.open.columns)
    account=e.common.Account(matched,START,END)
    books={}
    ics={}
    rows=[]
    for name,score in score_panels.items():
        books[name]=account.run(account.targets(score)).net_bp
        ics[name]=e.ml_rolling._ic_series(matched,score.to_numpy(dtype=float),START,END)
        net=e.joint_head.block_stats(books[name])
        rank=e.joint_head.block_stats(ics[name])
        rows.append(dict(strategy=name,net_bp=net['mean'],net_low90=net['low90'],net_high90=net['high90'],
                         rank_ic=rank['mean'],rank_ic_days=rank['days'],return_days=net['days']))
    paired=[]
    for treatment,control in [('A2 + E','A2'),('A2 + E + Premium Index','A2'),
                              ('A2 + E + Premium Index','A2 + E')]:
        for metric,series in [('net_bp',books),('rank_ic',ics)]:
            pd.testing.assert_index_equal(series[treatment].index,series[control].index)
            paired.append(dict(treatment=treatment,control=control,metric=metric,
                               **e.joint_head.block_stats(series[treatment]-series[control])))
    pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(books).to_csv(OUT/'daily_net_bp.csv',index_label='date')
    pd.DataFrame(ics).to_csv(OUT/'daily_rank_ic.csv',index_label='date')
    pd.DataFrame(fits).to_csv(OUT/'fits.csv',index=False)
    pd.DataFrame({'baseline':market.eligible.sum(axis=1),'matched':mask.sum(axis=1)}).loc[START:END].to_csv(OUT/'coverage.csv',index_label='date')
    assert digest(STORE)==design['inputs'][str(STORE)]
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print(pd.DataFrame(paired).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','run'])
    if parser.parse_args().stage=='freeze':
        freeze()
    else:
        run()
