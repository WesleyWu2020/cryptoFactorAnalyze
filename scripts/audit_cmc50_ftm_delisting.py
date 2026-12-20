"""Isolate the FTM exit-day effect without modifying either market snapshot."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scripts.replay_cmc50_research_h5 import (
    ARMS, DAY, H5, OLD, ORIGINAL, START, DataProvider, ResearchStore,
    frozen_profile, h5_inputs, run_target_backtest, sha, target_weights,
)

OUT = Path('outputs/cmc100_h5_recovery')
DAY_OF_EXIT = pd.Timestamp('2025-01-07')
STOP = pd.Timestamp('2025-01-18')
COIN = 'FTMUSDT'


def trace(task):
    offset, scores, old_open, opens, events, old_events, quality = task
    profile = frozen_profile()
    profile = replace(profile, anchor_date=str((pd.Timestamp(profile.anchor_date)+offset*DAY).date()))
    date = opens.index
    execution = date+profile.signal_delay_days*DAY
    days = date[((execution-pd.Timestamp(profile.anchor_date)).days%5==0)&(execution+5*DAY<=STOP)]
    isolated = opens.copy()
    isolated.loc[DAY_OF_EXIT,COIN] = old_open.loc[DAY_OF_EXIT,COIN]
    prior, day = DAY_OF_EXIT-DAY, DAY_OF_EXIT
    detail, orders, positions = [], [], []
    for group, arm in enumerate(ARMS):
        archived = pd.read_csv(Path('outputs/cmc100_h5_replay')/f'offset{offset}_{group}_daily.csv',parse_dates=['date']).set_index('date')
        targets = target_weights(scores[arm].loc[date],profile)['long_short'].loc[days].fillna(0).reindex(date)
        targets.loc[days[-1]+5*DAY] = 0
        for label, prices, funding in [('original',old_open,old_events),('h5',opens,events),('h5_ftm_open_only',isolated,events)]:
            result=run_target_backtest(targets,prices,funding,quality,profile,signal_start=days[0],
                signal_end=days[-1],scenario_names=('all_costs',),force_exit_on_missing_open=True)
            book=result['scenarios']['all_costs']
            ledger=book['ledger']
            assert day in ledger.index and prior in ledger.index
            row=ledger.loc[day]
            before=book['positions'].at[prior,COIN]
            after=book['positions'].at[day,COIN]
            prev_eq=ledger.at[prior,'equity']
            if label in ('h5','original'):
                col='h5_net_bp' if label=='h5' else 'saved_net_bp'
                np.testing.assert_allclose(row['return']*10000,archived.at[day,col],atol=1e-9,rtol=0)
            subset=book['orders']
            subset=subset.loc[subset.instrument.eq(COIN)&subset.date.between(prior,day+2*DAY)].copy()
            if not subset.empty:
                orders.append(subset.assign(offset=offset,arm=arm,variant=label))
            detail.append(dict(offset=offset,arm=arm,variant=label,prefix_status=result['status'],
                qty_before=before,qty_after=after,input_open=prices.at[day,COIN],
                carried_valuation=book['valuation_prices'].at[prior,COIN],
                ftm_exit_price=subset.loc[subset.date.eq(day)&subset.status.eq('filled'),'price'].iloc[0]
                    if (subset.date.eq(day)&subset.status.eq('filled')).any() else np.nan,
                net_bp=row['return']*10000,
                price_bp=row.price_pnl/prev_eq*10000,funding_bp=row.funding_cashflow/prev_eq*10000,
                fee_bp=row.fee/prev_eq*10000,slippage_bp=row.slippage/prev_eq*10000))
            idx=book['positions'].loc[day-3*DAY:day+3*DAY].index
            positions.append(pd.DataFrame({'offset':offset,'arm':arm,'variant':label,'date':idx,
                'ftm_quantity':book['positions'].loc[idx,COIN].to_numpy(),
                'ftm_valuation':book['valuation_prices'].loc[idx,COIN].to_numpy(),
                'net_bp':ledger.loc[idx,'return'].to_numpy()*10000}))
        print('FTM',offset,arm,flush=True)
    return detail,orders,positions


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    expected=json.loads((H5.parent/'manifest.json').read_text())['sha256']
    protected=[H5,ORIGINAL,OLD/'scores.parquet']
    before=[(p.stat().st_size,p.stat().st_mtime_ns) for p in protected]
    hashes={str(p):sha(p) for p in protected}
    assert hashes[str(H5)]==expected
    scores=pd.read_parquet(OLD/'scores.parquet').loc[:STOP]
    columns=scores['A2'].columns
    provider=DataProvider(ORIGINAL,as_of=STOP)
    old_open=provider.get_single_data('open',start=START,end=STOP).reindex(columns=columns)
    quality=provider.get_quality(start=START,end=STOP,symbols=columns)
    old_events=provider.get_funding(start=START,end=STOP,symbols=columns)
    panes,_,funding=h5_inputs(ResearchStore(H5),columns,STOP)
    events=funding.loc[funding.funding_time.ge(START.tz_localize('UTC'))]
    inputs=[(o,scores,old_open,panes['open'].loc[START:STOP],events,old_events,quality) for o in range(5)]
    details,orders,positions=[],[],[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for d,o,p in pool.map(trace,inputs):
            details+=d
            orders+=o
            positions+=p
    table=pd.DataFrame(details)
    table.to_csv(OUT/'ftm_execution_detail.csv',index=False)
    pd.concat(orders,ignore_index=True).to_csv(OUT/'ftm_orders.csv',index=False)
    pd.concat(positions,ignore_index=True).to_csv(OUT/'ftm_position_path.csv',index=False)
    paired=table.pivot(index=['offset','arm'],columns='variant',values='net_bp').reset_index()
    paired['h5_delta_bp']=paired.h5-paired.original
    paired['single_open_bridge_residual_bp']=paired.h5_ftm_open_only-paired.original
    paired.to_csv(OUT/'ftm_delisting_differences.csv',index=False)
    assert len(paired)==15 and before==[(p.stat().st_size,p.stat().st_mtime_ns) for p in protected]
    (OUT/'ftm_audit.json').write_text(json.dumps(dict(sha256=hashes,source_stats_unchanged=True,
        fixture='archived scores; isolated one-cell price bridge in memory',
        matched_open_day_vs_previous_replay=True),indent=2))


if __name__=='__main__':
    main()
