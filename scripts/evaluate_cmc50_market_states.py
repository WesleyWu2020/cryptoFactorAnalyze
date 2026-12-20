"""Describe causal signal-date states across five E execution anchors."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.attribute_cmc50_e import CONTROL, INPUT, STORE, START, END, book, digest, e, make_panel, ml_nested, run_models, source_panels
from scripts.cmc50_state_metrics import build_states
from Reinforcement_Learning.pool import normalize

OUT = Path('outputs/cmc50_market_states')


def paired_interval(values, condition):
    """Calendar block bootstrap on the whole ledger before applying state mask."""
    valid=condition.to_numpy() & np.isfinite(values.to_numpy())
    arr=values.to_numpy()
    n=len(arr)
    if not valid.any():
        return np.nan,np.nan,np.nan
    rng=np.random.default_rng(20261215)
    starts=rng.integers(n,size=(4000,(n+9)//10))
    ids=(starts[...,None]+np.arange(10)).reshape(4000,-1)[:,:n]%n
    count=valid[ids].sum(axis=1)
    total=np.where(valid,arr,0)[ids].sum(axis=1)
    sample=total[count>0]/count[count>0]
    lo,hi=np.quantile(sample,[.05,.95])
    return arr[valid].mean(),lo,hi


def stratify(frame, states, kind, offset):
    rows=[]
    for dimension in states:
        for state in sorted(states[dimension].dropna().unique()):
            condition=states[dimension].eq(state)
            selected=frame.loc[condition]
            if selected.empty:
                continue
            for arm in ('A2','E','A2+E'):
                for metric in frame.columns.get_level_values(0).unique():
                    values=frame[metric,arm]
                    delta=values-frame[metric,'A2']
                    mean,lo,hi=paired_interval(delta,condition)
                    rows.append(dict(offset=offset,dimension=dimension,state=state,arm=arm,
                                     metric=metric,days=int(values.loc[condition].count()),
                                     mean=values.loc[condition].mean(),delta_vs_a2=mean,
                                     delta_low90=lo,delta_high90=hi,frequency=kind))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=digest(STORE)
    market=source_panels.data_market('test')
    with pd.HDFStore(INPUT/'cmc50_source_features.h5','r') as h:
        oi=h['/oi/oi_7d_log_change'].reindex_like(market.open)
        premium=h['/premium/premium_mean'].reindex_like(market.open)
    close=market.context['close']
    raw,states=build_states(close,market.eligible,oi,premium)
    cutoff=pd.Timestamp('2026-06-30')
    partial,partial_states=build_states(*(x.loc[:cutoff] for x in (close,market.eligible,oi,premium)))
    pd.testing.assert_frame_equal(raw.loc[:cutoff],partial)
    pd.testing.assert_frame_equal(states.loc[:cutoff],partial_states)
    pd.concat([raw,states],axis=1).to_csv(OUT/'signal_states.csv',index_label='signal_day')
    selected={n:market.evaluator.features[n] for n in market.evaluator.feature_names}
    panel=make_panel(market,market.eligible,selected)
    choices=pd.read_csv(CONTROL/'fits_2026Q1Q3.csv').set_index('month')
    pred=run_models(panel,{'E':panel},ml_nested.causal_regimes(market.open),choices)['E']
    shortlist=e.runner.load(source_panels.RUN/'shortlist.json')
    a2=e.source_v4.base_scores(market,shortlist['base']).where(market.eligible)
    magnitude=float((shortlist.get('magnitude') or e.net_eval.magnitude_stats(shortlist['base']))['new'])
    assert np.array_equal(np.isfinite(pred[market.open.index.slice_indexer(START,END)]),
                          np.isfinite(a2.loc[START:END].to_numpy()))
    scores={'A2':a2,'E':pd.DataFrame(pred,index=a2.index,columns=a2.columns),
            'A2+E':pd.DataFrame(normalize(a2.to_numpy()+magnitude*normalize(pred, panel.eligible,fill=True),
                                         panel.eligible,fill=True),index=a2.index,columns=a2.columns)}
    ics={name:e.ml_rolling._ic_series(market,score.to_numpy(),START,END) for name,score in scores.items()}
    result=[]
    all_days=[]
    for offset in range(5):
        arrays={}
        for arm,score in scores.items():
            scenario,profile=book(market,score,offset)
            ledger=scenario['ledger']
            prior=ledger.equity.shift(fill_value=profile.initial_equity)
            arrays['gross_bp',arm]=ledger.price_pnl/prior*10000
            arrays['net_bp',arm]=ledger['return']*10000
        daily=pd.DataFrame(arrays)
        opens=daily.index
        # Daily ledger reporting assigns a day's cash flows to the latest recurring
        # signal, including rebalance-day components from both holdings.
        anchor=pd.Timestamp(profile.anchor_date)
        phase=(opens-anchor).days%profile.rebalance_days
        signal=opens-pd.to_timedelta(phase+profile.signal_delay_days,unit='D')
        # Terminal liquidation still belongs to the closing cohort.
        signal=signal.where(opens!=opens[-1],signal[-2])
        assert (signal<opens).all()
        tags=states.reindex(signal).set_axis(opens)
        result.extend(stratify(daily,tags,'ledger_day',offset))
        signal_grid=pd.DatetimeIndex(signal.unique()).sort_values()
        ic=pd.DataFrame({('rank_ic',key):v.reindex(signal_grid) for key,v in ics.items()})
        result.extend(stratify(ic,states.reindex(signal_grid),'signal_day',offset))
        flat=daily.copy()
        flat.columns=['_'.join(x) for x in flat.columns]
        all_days.append(pd.concat([flat,tags],axis=1).assign(offset=offset,signal_day=signal))
        if offset==0:
            saved=pd.read_csv(INPUT/'results.csv').set_index('experiment').loc['e_full','standalone_net_bp']
            np.testing.assert_allclose(daily['net_bp','E'].mean(),saved,rtol=0,atol=1e-9)
        print('verified offset',offset,flush=True)
        pd.DataFrame(result).to_csv(OUT/'strata.csv',index=False)
    pd.concat(all_days).to_csv(OUT/'daily_ledgers.csv',index_label='date')
    assert digest(STORE)==before
    (OUT/'audit.txt').write_text(f'cutoff=2026-06-30\nstate_values_and_missing_masks_exact=True\noriginal_sha256={before}\n')

if __name__=='__main__':
    main()
