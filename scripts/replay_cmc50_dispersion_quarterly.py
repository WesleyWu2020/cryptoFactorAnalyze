"""Quarterly expanding-window E replay with the frozen high-dispersion gate."""
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from factor_common.backtest import run_target_backtest
from factor_common.grouping import target_weights
from factor_common.labels import label_dates
from Reinforcement_Learning.pool import normalize
from scripts.evaluate_cmc50_market_states import build_states, INPUT, STORE, digest, e, ml_nested, source_panels
from scripts.evaluate_cmc50_source_ablation import ceiling, ml_objective_monthly

OUT = Path('outputs/cmc50_dispersion_quarterly')
FROZEN = Path('outputs/cmc50_dispersion_q4/frozen_protocol.json')
START, END = pd.Timestamp('2024-04-01'), pd.Timestamp('2026-11-30')
ARMS = ('A2','A2+E','High dispersion A2+E')
PAIRS = ((ARMS[1],ARMS[0]),(ARMS[2],ARMS[0]),(ARMS[2],ARMS[1]))


def blocks(values, width):
    x=values.dropna().to_numpy()
    starts=np.random.default_rng(20261215).integers(len(x),size=(4000,(len(x)+width-1)//width))
    ids=((starts[...,None]+np.arange(width))%len(x)).reshape(4000,-1)[:,:len(x)]
    lo,hi=np.quantile(x[ids].mean(axis=1),[.05,.95])
    return dict(n=len(x),mean=x.mean(),low90=lo,high90=hi)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    before=digest(STORE)
    protocol=json.loads(FROZEN.read_text())
    (OUT/'protocol.json').write_text(json.dumps(dict(
        original_sha256=before, gated_rule=protocol['threshold'], weight=protocol['weight'],
        model=protocol['model'], first_test=str(START.date()), last_signal=str(END.date()),
        selection='E stability screen on first half of expanding matured training dates',
        book='continuous exposure across quarter boundaries; final full hold inside account horizon',
        benchmark='fixed historical A2 shortlist, not re-mined each quarter'),indent=2)+'\n')
    market=source_panels.data_market('test')
    panel=ceiling.PanelData(market)
    with pd.HDFStore(INPUT/'cmc50_source_features.h5','r') as hdf:
        oi=hdf['/oi/oi_7d_log_change'].reindex_like(market.open)
        premium=hdf['/premium/premium_mean'].reindex_like(market.open)
    close=market.context['close']
    raw,states=build_states(close,market.eligible,oi,premium)
    for cut in ('2024-12-31','2025-12-31','2026-09-30'):
        sub,labels=build_states(close.loc[:cut],market.eligible.loc[:cut],oi.loc[:cut],premium.loc[:cut])
        pd.testing.assert_frame_equal(raw.loc[:cut],sub)
        pd.testing.assert_frame_equal(states.loc[:cut],labels)
    high=states.dispersion.eq('high')
    assert states.dispersion.loc[START:END].notna().all()
    spans=pd.DataFrame({'high':high.loc[START:END]})
    spans['episode']=(spans.high.ne(spans.high.shift())).cumsum().where(spans.high)
    episodes=spans[spans.high].reset_index(names='date').groupby('episode').date.agg(['min','max','size'])
    episodes.columns=['start','end','length_days']
    episodes.to_csv(OUT/'episodes.csv')
    pd.concat([raw,states,spans.episode],axis=1).loc[START:END].to_csv(OUT/'signal_states.csv',index_label='date')
    regimes=ml_nested.causal_regimes(market.open)
    pred=np.full((panel.T,panel.N),np.nan)
    fits=[]
    for q in pd.period_range(START,END,freq='Q'):
        start=q.start_time
        end=min(q.end_time.normalize(),END)
        lower,upper=e.train_bounds(start)
        train=panel.dates[(panel.dates>=lower)&(panel.dates<=upper)]
        test=panel.dates[(panel.dates>=start)&(panel.dates<=end)]
        _,exits=label_dates(train,market.config['label_days'])
        assert exits[-1]<=start
        selection=train[:len(train)//2]
        # Selection labels are mature before the out-of-sample quarter.
        selected,_=ml_nested.feature_stability(panel,selection)
        _,score,info=ml_objective_monthly.fit_variant(
            panel,train,test,selected,protocol['model'],regimes)
        keep=panel.dates.isin(test)
        pred[keep]=score[keep]
        fits.append(dict(quarter=str(q),train_end=str(upper.date()),
                         last_label_exit=str(exits[-1].date()),selection_end=str(selection[-1].date()),
                         features=','.join(panel.names[i] for i in selected),**info))
        print('trained',q,info['train_rows'],flush=True)
    pd.DataFrame(fits).to_csv(OUT/'fits.csv',index=False)
    shortlist=e.runner.load(source_panels.RUN/'shortlist.json')
    a2=e.source_v4.base_scores(market,shortlist['base']).where(market.eligible)
    overlay=pd.DataFrame(normalize(a2.to_numpy()+protocol['weight']*
                                   normalize(pred,panel.eligible,fill=True),panel.eligible,fill=True),
                         index=a2.index,columns=a2.columns)
    scores=dict(zip(ARMS,(a2,overlay,overlay.where(high,a2,axis=0))))
    for values in scores.values():
        np.testing.assert_array_equal(np.isfinite(values.loc[START:END]),market.eligible.loc[START:END])
    pd.concat(scores,axis=1).loc[START:END].to_parquet(OUT/'scores.parquet')
    ic={key:e.ml_rolling._ic_series(market,v.to_numpy(),START,END) for key,v in scores.items()}
    account=e.common.Account(market,START,END)
    ledgers,ic_days,triggers,executions=[],[],[],[]
    for offset in range(5):
        profile=replace(account.profile,anchor_date=str((pd.Timestamp(account.profile.anchor_date)
                                                        +pd.Timedelta(days=offset)).date()))
        dates=account.opens.index
        execution=dates+pd.Timedelta(days=profile.signal_delay_days)
        days=dates[((execution-pd.Timestamp(profile.anchor_date)).days%5==0)
                   &(execution+pd.Timedelta(days=5)<=END)]
        grid=pd.DataFrame(dict(signal_day=days,offset=offset,high=high.reindex(days).to_numpy(),
                               episode=spans.episode.reindex(days).to_numpy()))
        triggers.append(grid)
        nets={}
        for label,scores_panel in scores.items():
            target=target_weights(scores_panel.loc[START:END],profile)['long_short'].loc[days].fillna(0).reindex(dates)
            target.loc[days[-1]+pd.Timedelta(days=5)]=0
            result=run_target_backtest(target,account.opens,account.events,account.quality,profile,
                                       signal_start=days[0],signal_end=days[-1],
                                       scenario_names=('all_costs',),force_exit_on_missing_open=True)
            scenario=result['scenarios']['all_costs']
            if result['status']!='complete':
                raise RuntimeError((offset,label,scenario['diagnostics']))
            nets[label]=scenario['ledger']['return']*10000
            positions=scenario['positions']
            entry_days=days+pd.Timedelta(days=profile.signal_delay_days)
            exposures=positions.reindex(entry_days).fillna(0)
            exposures.index=days
            executions.append((offset,label,exposures))
        for n in nets.values():
            pd.testing.assert_index_equal(n.index,nets[ARMS[0]].index)
        ledgers.append(pd.DataFrame(nets).assign(offset=offset))
        ic_days.append(pd.DataFrame({key:v.reindex(days) for key,v in ic.items()}).assign(offset=offset))
        record={(a):v for o,a,v in executions if o==offset}
        differing=record[ARMS[0]].ne(record[ARMS[2]]).any(axis=1)
        grid['actual_position_diff_vs_a2']=differing.to_numpy()
        pd.concat(ledgers).to_csv(OUT/'daily_net_bp.csv',index_label='date')
        pd.concat(ic_days).to_csv(OUT/'signal_rank_ic.csv',index_label='date')
        pd.concat(triggers).to_csv(OUT/'triggers.csv',index=False)
        print('verified offset',offset,flush=True)
    summarize(ledgers,ic_days,pd.concat(triggers))
    assert digest(STORE)==before


def summarize(ledgers,ic_days,triggers):
    summary=[];paired=[];counts=[]
    for offset,(net,ics) in enumerate(zip(ledgers,ic_days)):
        days=triggers.loc[triggers.offset.eq(offset)].copy()
        days['quarter']=days.signal_day.dt.to_period('Q').astype(str)
        for period in ['all',*sorted(days.quarter.unique())]:
            t=days if period=='all' else days.loc[days.quarter.eq(period)]
            active=t[t.high]
            counts.append(dict(offset=offset,quarter=period,signals=len(t),trigger_days=len(active),
                               activated_episodes=active.episode.nunique(),
                               triggers_with_different_positions=int(active.actual_position_diff_vs_a2.sum())))
            for metric,full,width in [('net_bp',net,10),('rank_ic',ics,2)]:
                matrix=full if period=='all' else full.loc[full.index.to_period('Q').astype(str)==period]
                matrix=matrix.loc[:,list(ARMS)].dropna()
                if matrix.empty:
                    continue
                for arm in ARMS:
                    summary.append(dict(offset=offset,quarter=period,metric=metric,arm=arm,
                                        n=len(matrix),mean=matrix[arm].mean()))
                for treatment,control in PAIRS:
                    paired.append(dict(offset=offset,quarter=period,metric=metric,treatment=treatment,
                                       control=control,**blocks(matrix[treatment]-matrix[control],width)))
    pd.DataFrame(summary).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'trigger_counts.csv',index=False)

if __name__=='__main__':
    run()
