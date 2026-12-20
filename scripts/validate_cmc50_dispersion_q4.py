"""Forward replay of the previously defined high-dispersion gate."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.backtest import run_target_backtest
from factor_common.grouping import target_weights
from factor_common.labels import label_dates
from Reinforcement_Learning.pool import normalize
from scripts.evaluate_cmc50_market_states import build_states, INPUT, STORE, digest, e, ml_nested, source_panels
from scripts.evaluate_cmc50_source_ablation import ceiling, ml_objective_monthly
from scripts.validate_cmc50_premium_q4 import FROZEN as E_PROTOCOL

OUT = Path('outputs/cmc50_dispersion_q4')
PROTOCOL = OUT/'frozen_protocol.json'
START, END = pd.Timestamp('2026-10-01'), pd.Timestamp('2026-11-30')
STATE_ARCHIVE = Path('outputs/cmc50_market_states/signal_states.csv')


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads(E_PROTOCOL.read_text())
    files=[Path(k) for k in config['inputs']]+[E_PROTOCOL,STATE_ARCHIVE,
          Path('scripts/evaluate_cmc50_market_states.py'),Path(__file__)]
    plan=dict(features=config['features'],model=config['model_config'],weight=config['overlay_magnitude'],
              score_dates=[str(START.date()),str(END.date())],threshold='original dynamic rule: std of daily log returns over eligible CMC50, minimum 25, seven-day mean; strictly above prior 90-day rolling median (minimum 60)',
              fitting='fixed September features and parameters; expanding monthly retraining with original purge',
              offsets=list(range(5)),interval='10-day circular blocks, 4000 draws, nominal 90%',
              prior_observation='October–November previously evaluated for the Premium Index and E guard studies',
              hashes={str(path):digest(path) for path in files})
    with PROTOCOL.open('x') as stream:
        json.dump(plan,stream,indent=2)


def main():
    plan=json.loads(PROTOCOL.read_text())
    for path,sha in plan['hashes'].items():
        assert digest(Path(path))==sha,path
    market=source_panels.data_market('test')
    with pd.HDFStore(INPUT/'cmc50_source_features.h5','r') as hdf:
        oi=hdf['/oi/oi_7d_log_change'].reindex_like(market.open)
        premium=hdf['/premium/premium_mean'].reindex_like(market.open)
    inputs=(market.context['close'],market.eligible,oi,premium)
    raw,states=build_states(*inputs)
    cutoff=pd.Timestamp('2026-10-31')
    prefix,prefix_states=build_states(*(x.loc[:cutoff] for x in inputs))
    pd.testing.assert_frame_equal(raw.loc[:cutoff],prefix)
    pd.testing.assert_frame_equal(states.loc[:cutoff],prefix_states)
    archived=pd.read_csv(STATE_ARCHIVE,index_col=0,parse_dates=True)
    k=['dispersion_7d','dispersion_7d_threshold']
    np.testing.assert_allclose(raw.loc[:'2026-09-30',k],archived.loc[raw.index[raw.index<START],k],
                               equal_nan=True,rtol=0,atol=1e-12)
    assert states.dispersion.loc[START:END].notna().all()
    high=states.dispersion.eq('high')
    pd.concat([raw[k],states.dispersion],axis=1).loc[START:END].to_csv(OUT/'signal_states.csv',index_label='date')
    panel=ceiling.PanelData(market)
    regimes=ml_nested.causal_regimes(market.open)
    features=[panel.names.index(name) for name in plan['features']]
    score=np.full((panel.T,panel.N),np.nan)
    fits=[]
    for month in (10,11):
        begin=pd.Timestamp(year=2026,month=month,day=1)
        stop=begin+pd.offsets.MonthEnd(0)
        lower,upper=e.train_bounds(begin)
        train=panel.dates[(panel.dates>=lower)&(panel.dates<=upper)]
        test=panel.dates[(panel.dates>=begin)&(panel.dates<=stop)]
        _,exits=label_dates(train,market.config['label_days'])
        assert exits[-1]<=begin
        _,pred,info=ml_objective_monthly.fit_variant(panel,train,test,features,plan['model'],regimes)
        loc=panel.dates.isin(test)
        score[loc]=pred[loc]
        fits.append(dict(month=month,train_end=str(upper.date()),last_label_exit=str(exits[-1].date()),**info))
    shortlist=e.runner.load(source_panels.RUN/'shortlist.json')
    a2=e.source_v4.base_scores(market,shortlist['base']).where(market.eligible)
    combined=pd.DataFrame(normalize(a2.to_numpy()+plan['weight']*normalize(score,panel.eligible,fill=True),
                                    panel.eligible,fill=True),index=a2.index,columns=a2.columns)
    gated=combined.where(high, a2, axis=0)
    arms={'A2':a2,'A2+E':combined,'High dispersion A2+E':gated}
    eligible=market.eligible.loc[START:END]
    for value in arms.values():
        np.testing.assert_array_equal(np.isfinite(value.loc[START:END]),eligible)
    pd.concat(arms,axis=1).loc[START:END].to_parquet(OUT/'scores.parquet')
    pd.DataFrame(fits).to_csv(OUT/'fits.csv',index=False)
    rows,paired,ledgers,ic_rows=[],[],[],[]
    account=e.common.Account(market,START,END)
    for offset in range(5):
        profile=replace(account.profile,anchor_date=str((pd.Timestamp(account.profile.anchor_date)+
                                                          pd.Timedelta(days=offset)).date()))
        dates=account.opens.index
        execution=dates+pd.Timedelta(days=profile.signal_delay_days)
        days=dates[((execution-pd.Timestamp(profile.anchor_date)).days%5==0)
                   &(execution+pd.Timedelta(days=5)<=END)]
        nets,ics={},{}
        for name,values in arms.items():
            target=target_weights(values.loc[START:END],profile)['long_short'].loc[days].fillna(0).reindex(dates)
            target.loc[days[-1]+pd.Timedelta(days=5)]=0
            result=run_target_backtest(target,account.opens,account.events,account.quality,profile,
                                       signal_start=days[0],signal_end=days[-1],
                                       scenario_names=('all_costs',),force_exit_on_missing_open=True)
            assert result['status']=='complete',result['scenarios']['all_costs']['diagnostics']
            net=result['scenarios']['all_costs']['ledger']['return']*10000
            ic=e.ml_rolling._ic_series(market,values.to_numpy(),START,END).loc[days]
            nets[name],ics[name]=net,ic
            rows.append(dict(offset=offset,arm=name,net_bp=net.mean(),rank_ic=ic.mean(),
                             ledger_days=len(net),signals=len(days),valid_ic_days=int(ic.count()),
                             high_signals=int(high.reindex(days).sum())))
        for name in arms:
            pd.testing.assert_index_equal(nets[name].index,nets['A2'].index)
            pd.testing.assert_series_equal(ics[name].notna(),ics['A2'].notna())
        for test,base in [('A2+E','A2'),('High dispersion A2+E','A2'),('High dispersion A2+E','A2+E')]:
            for metric,matrix in [('net_bp',nets),('rank_ic',ics)]:
                paired.append(dict(offset=offset,treatment=test,control=base,metric=metric,
                                   **e.joint_head.block_stats(matrix[test]-matrix[base])))
        ledgers.append(pd.DataFrame(nets).assign(offset=offset))
        ic_rows.append(pd.DataFrame(ics).assign(offset=offset))
        print('completed offset',offset,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
        pd.DataFrame(paired).to_csv(OUT/'paired.csv',index=False)
    pd.concat(ledgers).to_csv(OUT/'daily_net_bp.csv',index_label='date')
    pd.concat(ic_rows).to_csv(OUT/'signal_rank_ic.csv',index_label='date')
    result=pd.DataFrame(rows)
    q4=pd.read_csv(Path('outputs/cmc50_premium_q4')/'results.csv').set_index('strategy')
    for name in ('A2','A2+E'):
        old='A2 + E' if name=='A2+E' else name
        np.testing.assert_allclose(result.loc[result.offset.eq(0)&result.arm.eq(name),'net_bp'],
                                   q4.loc[old,'net_bp'],rtol=0,atol=1e-9)
    assert digest(STORE)==plan['hashes'][str(STORE)]
    (OUT/'audit.txt').write_text('2026-10-31 cutoff: exact values and state masks\n'
                                'Every arm has the same coverage, ledger dates, and IC dates within anchor.\n'
                                'Offset 0 A2 and full A2+E net returns reproduce the frozen Q4 comparison.\n')
    print(result.to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','run'])
    if parser.parse_args().stage=='freeze':
        freeze()
    else:
        main()
