"""Audit the available replay stages with immutable H5 and frozen score artifacts."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import ast
import hashlib
import json

import numpy as np
import pandas as pd

from data.crypto_quant.research_store import ResearchStore
from data.crypto_quant.panel import annotate_funding_prices
from factor_common.data_provider import DataProvider, FUNDING_FIELDS
from factor_common.value_engine import _quality_mask_from_frame
from factor_common.backtest import run_target_backtest
from factor_common.grouping import target_weights
from factor_common.labels import make_labels
from Reinforcement_Learning.pool import daily_ic
from factor_common.profiles import resolve_profile
from scripts.cmc50_state_metrics import build_states

OUT=Path('outputs/cmc100_h5_replay')
OLD=Path('outputs/cmc50_dispersion_quarterly')
ORIGINAL=Path('data/crypto_quant.h5')
H5=Path('outputs/cmc100_h5_snapshot/cmc100_binance_bybit_20261218_v1.h5')
RUN=Path('Reinforcement_Learning/runs/dfq_source_cost_2026_12_15')
TRAINING_CONFIG=Path('Reinforcement_Learning/runs/dfq_h5_ext_2024_2025_2026_2026_12_13/training/config.json')
HIST,START,END,MATURITY=map(pd.Timestamp,['2023-07-05','2024-04-01','2026-11-30','2026-12-06'])
DAY=pd.Timedelta(days=1)
ARMS=('A2','A2+E','High dispersion A2+E')
FIELDS=['open','high','low','close','volume','quote_volume','trade_count','taker_buy_base_volume','taker_buy_quote_volume']


def frozen_profile():
    # Read the registered execution literal without loading search artifacts.
    path=Path('Reinforcement_Learning/dfq_h5_preflight_2026_12_12/common.py')
    tree=ast.parse(path.read_text())
    spec=next(node.value for node in tree.body if isinstance(node,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='EXECUTION' for t in node.targets))
    return resolve_profile('perp_1d',{'rebalance_days':5,**ast.literal_eval(spec)})


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def compare(left,right):
    left,right=left.align(right,join='outer')
    a,b=left.to_numpy(dtype=float),right.to_numpy(dtype=float)
    common=np.isfinite(a)&np.isfinite(b)
    diff=np.abs(a[common]-b[common])
    return dict(cells=a.size,common=int(common.sum()),mask_diff=int((np.isfinite(a)^np.isfinite(b)).sum()),
                changed=int((diff>1e-12).sum()),max_abs=float(diff.max(initial=0)))


def pivot(frame,field,dates,columns):
    return frame.pivot(index='date',columns='venue_symbol',values=field).reindex(index=dates,columns=columns).rename_axis(columns=None)


def h5_inputs(store,columns,maturity):
    dates=pd.date_range(HIST,maturity,name='date')
    native=store.read_native(venue='binance',dataset='perp_1d',instruments=columns,start=HIST,
                             end=maturity+DAY,fields=FIELDS)
    native['date']=pd.to_datetime(native.event_time_ms,unit='ms').dt.normalize()
    panels={field:pivot(native,field,dates,columns) for field in FIELDS}
    members=store.membership(universe='CMC50',start=HIST,end=maturity+DAY)
    mask=pd.DataFrame([[code in members[day] for code in columns] for day in dates],index=dates,columns=columns)
    funding=store.read_native(venue='binance',dataset='funding',instruments=columns,start=HIST,
                             end=maturity+DAY,fields=['funding_rate','mark_price','rate_type'])
    funding['funding_time']=pd.to_datetime(funding.event_time_ms,unit='ms',utc=True)
    funding=funding.rename(columns={'venue_symbol':'instrument'})
    funding=annotate_funding_prices(funding)[list(FUNDING_FIELDS)].sort_values(['funding_time','instrument']).reset_index(drop=True)
    return panels,mask,funding


def gate(panels,eligible):
    o=panels['close']
    empty=pd.DataFrame(np.nan,index=o.index,columns=o.columns)
    raw,states=build_states(o,eligible,empty,empty)
    return raw[['dispersion_7d','dispersion_7d_threshold']],states.dispersion


def funding_diff(old,new):
    key=['funding_time','instrument']
    both=old.merge(new,on=key,how='outer',suffixes=('_original','_h5'),indicator=True,validate='one_to_one')
    both['funding_rate_delta']=both.funding_rate_h5-both.funding_rate_original
    both['mark_price_delta']=both.mark_price_h5-both.mark_price_original
    delta=both.loc[both._merge.ne('both')|both.funding_rate_delta.fillna(0).abs().gt(1e-12)|
                   both.mark_price_delta.fillna(0).abs().gt(1e-12)|both.mark_price_original.isna().ne(both.mark_price_h5.isna())]
    delta.to_csv(OUT/'funding_differences.csv',index=False)
    return len(both),len(delta)


def replay(task):
    offset,scores,stored,high,eligible,opens,events,quality,old_opens,old_events=task
    prof=frozen_profile()
    profile=replace(prof,anchor_date=str((pd.Timestamp(prof.anchor_date)+offset*DAY).date()))
    dates=opens.loc[START:END].index
    exe=dates+profile.signal_delay_days*DAY
    days=dates[((exe-pd.Timestamp(profile.anchor_date)).days%5==0)&(exe+5*DAY<=END)]
    old_returns=pd.read_csv(OLD/'daily_net_bp.csv',parse_dates=['date']).query('offset==@offset').set_index('date')
    old_ic=pd.read_csv(OLD/'signal_rank_ic.csv',parse_dates=['date']).query('offset==@offset').set_index('date')
    labels=make_labels(opens.where(opens.gt(0)),5).where(eligible)
    rows=[]
    for arm in ARMS:
        frame=scores[arm]
        coeff,n=daily_ic(frame.to_numpy(dtype=float),labels.reindex(frame.index).to_numpy(dtype=float),rank=True)
        rank=pd.Series(np.where(n>=8,coeff,np.nan),index=frame.index).reindex(days)
        target=target_weights(frame,profile)['long_short'].loc[days].fillna(0).reindex(dates)
        legacy_target=target_weights(stored[arm],profile)['long_short'].loc[days].fillna(0).reindex(dates)
        target.loc[days[-1]+5*DAY]=0
        legacy_target.loc[days[-1]+5*DAY]=0
        def account(weights,price,funding):
            result=run_target_backtest(weights,price.loc[dates],funding,quality,profile,
                signal_start=days[0],signal_end=days[-1],scenario_names=('all_costs',),force_exit_on_missing_open=True)
            return result['status'],result['scenarios']['all_costs']
        status,book=account(target,opens,events)
        control_status,control=account(legacy_target,old_opens,old_events)
        pos=compare(control['positions'],book['positions'])
        if OUT.name=='independent_daily':
            exit_day=pd.Timestamp('2025-01-07')
            tape=[]
            for variant,scenario in [('rebuilt_h5',book),('original_control',control)]:
                position=scenario['positions'].loc[exit_day-DAY:exit_day+DAY,'FTMUSDT']
                orders=scenario['orders']
                order=orders[orders.instrument.eq('FTMUSDT')&orders.date.eq(exit_day)&orders.status.eq('filled')]
                tape.append(dict(offset=offset,arm=arm,variant=variant,
                    qty_before=position.loc[exit_day-DAY],qty_after=position.loc[exit_day],
                    exit_price=order.price.iloc[0] if len(order) else np.nan,
                    exit_reason=order.reason.iloc[0] if len(order) else '',
                    net_bp=scenario['ledger'].at[exit_day,'return']*10000))
            pd.DataFrame(tape).to_csv(OUT/f'offset{offset}_{ARMS.index(arm)}_ftm.csv',index=False)
        pnl=book['ledger']['return']*10000
        control_pnl=control['ledger']['return']*10000
        risk=compare(old_ic[[arm]],rank.to_frame(arm))
        pnl_stats=compare(old_returns[[arm]],pnl.to_frame(arm))
        target_stats=compare(legacy_target,target)
        rows.append(dict(offset=offset,arm=arm,status=status,control_status=control_status,
            original_net_bp=old_returns[arm].mean(),h5_net_bp=pnl.mean(),
            h5_minus_original_bp=pnl.mean()-old_returns[arm].mean(),
            control_net_bp=control_pnl.mean(),control_vs_saved_max_abs=compare(old_returns[[arm]],control_pnl.to_frame(arm))['max_abs'],
            control_vs_saved_mask=compare(old_returns[[arm]],control_pnl.to_frame(arm))['mask_diff'],
            net_common_days=pnl_stats['common'],net_mask_diff=pnl_stats['mask_diff'],net_max_abs_bp=pnl_stats['max_abs'],
            original_rank_ic=old_ic[arm].mean(),h5_rank_ic=rank.mean(),
            rank_ic_delta=rank.mean()-old_ic[arm].mean(),rank_ic_mask_diff=risk['mask_diff'],rank_ic_max_abs=risk['max_abs'],
            target_changed=target_stats['changed'],target_mask_diff=target_stats['mask_diff'],target_max_abs=target_stats['max_abs'],
            position_changed=pos['changed'],position_mask_diff=pos['mask_diff'],position_max_abs=pos['max_abs']))
        pd.concat({'h5_net_bp':pnl,'current_original_net_bp':control_pnl,
                   'saved_net_bp':old_returns[arm],'h5_rank_ic':rank,'saved_rank_ic':old_ic[arm]},axis=1).to_csv(
                   OUT/f'offset{offset}_{ARMS.index(arm)}_daily.csv',index_label='date')
        print(offset,arm,status,control_status,flush=True)
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[H5,ORIGINAL,OLD/'scores.parquet',OLD/'daily_net_bp.csv',OLD/'signal_rank_ic.csv']
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    protocol=json.loads((OLD/'protocol.json').read_text())
    frozen=json.loads(Path('outputs/cmc50_dispersion_q4/frozen_protocol.json').read_text())
    snapshot_expected=json.loads((H5.parent/'manifest.json').read_text())['sha256']
    old_hash=sha(ORIGINAL)
    assert sha(H5)==snapshot_expected
    path_candidates=[RUN/'inputs/ext_v2_test.h5',RUN/'shortlist.json',TRAINING_CONFIG]
    artifacts=[{'path':str(p),'present':p.exists(),'expected_sha256':frozen['hashes'].get(str(p.resolve()),'')} for p in path_candidates]
    artifacts.extend([
        {'path':str(ORIGINAL),'present':True,'expected_sha256':protocol['original_sha256'],'actual_sha256':old_hash},
        {'path':str(H5),'present':True,'expected_sha256':snapshot_expected,'actual_sha256':snapshot_expected}])
    pd.DataFrame(artifacts).to_csv(OUT/'artifact_audit.csv',index=False)
    saved=pd.read_parquet(OLD/'scores.parquet')
    columns=saved['A2'].columns
    store=ResearchStore(H5)
    panes,universe,funding=h5_inputs(store,columns,MATURITY)
    print('read H5 inputs',flush=True)
    provider=DataProvider(ORIGINAL,as_of=MATURITY)
    old_panels={f:provider.get_single_data(f,start=HIST,end=MATURITY).reindex(columns=columns) for f in FIELDS}
    quality=provider.get_quality(start=HIST,end=MATURITY,symbols=columns)
    old_universe=provider.get_universe(start=HIST,end=MATURITY).reindex(columns=columns,fill_value=False)
    old_events=provider.get_funding(start=START,end=MATURITY,symbols=columns)
    events=funding.loc[funding.funding_time.ge(START.tz_localize('UTC'))]
    qmask=_quality_mask_from_frame(quality,expected=(panes['open'].index,columns))
    eligible=universe&qmask&panes['open'].gt(0)&panes['close'].gt(0)
    old_eligible=old_universe&qmask&old_panels['open'].gt(0)&old_panels['close'].gt(0)
    changes=[]
    for key in FIELDS:
        changes.append(dict(item=key,reference='current_original',**compare(old_panels[key],panes[key])))
    for key,old,new in [('membership',old_universe,universe),('eligibility',old_eligible,eligible),
                        ('frozen_score_coverage',saved['A2'].notna(),eligible.loc[START:END])]:
        changes.append(dict(item=key,reference='saved_scores' if key.startswith('frozen') else 'current_original',**compare(old,new)))
    total,funding_deltas=funding_diff(old_events,events)
    changes.append(dict(item='funding_events',reference='current_original',cells=total,changed=funding_deltas))
    dispers,states=gate(panes,eligible)
    reference=pd.read_csv(OLD/'signal_states.csv',index_col='date',parse_dates=True)
    for field in dispers:
        changes.append(dict(item=field,reference='frozen_signal_states',**compare(reference[[field]],dispers.loc[START:END,[field]])))
    high=states.eq('high')
    legacy_high=reference.dispersion.eq('high')
    gate_difference=high.loc[START:END].ne(legacy_high)
    pd.DataFrame({'h5':states.loc[START:END],'original':reference.dispersion,'different':gate_difference}).to_csv(OUT/'gate_differences.csv')
    scores={arm:saved[arm].where(eligible.loc[START:END]) for arm in ARMS[:2]}
    scores[ARMS[2]]=scores[ARMS[1]].where(high,scores[ARMS[0]],axis=0)
    for arm in ARMS:
        changes.append(dict(item=arm,reference='saved_scores_reused' if arm!=ARMS[2] else 'saved_gate_score',
                            **compare(saved[arm],scores[arm])))
    changes.extend([dict(item='A2_factor_generation',reference='frozen_shortlist_missing'),
                    dict(item='E_training_prediction',reference='frozen_ext_v2_and_config_missing')])
    pd.DataFrame(changes).to_csv(OUT/'input_factor_differences.csv',index=False)
    trunc=[]
    for cutoff in map(pd.Timestamp,['2024-12-31','2025-12-31','2026-09-30']):
        x,u,f=h5_inputs(store,columns,cutoff)
        e=u&qmask.loc[:cutoff]&x['open'].gt(0)&x['close'].gt(0)
        values,classes=gate(x,e)
        for field in FIELDS:
            pd.testing.assert_frame_equal(panes[field].loc[:cutoff],x[field])
        pd.testing.assert_frame_equal(universe.loc[:cutoff],u)
        pd.testing.assert_frame_equal(dispers.loc[:cutoff],values)
        pd.testing.assert_series_equal(states.loc[:cutoff],classes)
        expected=funding[funding.funding_time.lt((cutoff+DAY).tz_localize('UTC'))].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected,f)
        saved_prefix=saved.loc[:cutoff]
        reconstructed=saved_prefix[ARMS[1]].where(classes.eq('high'),saved_prefix[ARMS[0]],axis=0).where(e.reindex(saved_prefix.index))
        pd.testing.assert_frame_equal(scores[ARMS[2]].loc[:cutoff],reconstructed)
        rule_profile=frozen_profile()
        pd.testing.assert_frame_equal(
            target_weights(scores[ARMS[2]],rule_profile)['long_short'].loc[:cutoff],
            target_weights(reconstructed,rule_profile)['long_short'])
        trunc.append(dict(cutoff=str(cutoff.date()),daily_inputs=np.prod(x['close'].shape),funding_rows=len(f),
                          membership_diff=0,dispersion_diff=0,gate_diff=0,gated_score_diff=0,target_diff=0))
        print('cutoff passed',cutoff.date(),flush=True)
    pd.DataFrame(trunc).to_csv(OUT/'cutoff_validation.csv',index=False)
    tasks=[(i,scores,saved,high,eligible,panes['open'],events,quality,old_panels['open'],old_events) for i in range(5)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=[row for batch in pool.map(replay,tasks) for row in batch]
    pd.DataFrame(results).to_csv(OUT/'five_anchor_differences.csv',index=False)
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    (OUT/'audit.json').write_text(json.dumps(dict(snapshot_sha256=snapshot_expected,original_sha256=old_hash,
        frozen_original_sha256=protocol['original_sha256'],protected_stats_unchanged=True,
        gate_difference_days=int(gate_difference.sum()),reference_artifacts=artifacts),indent=2))


if __name__=='__main__':
    main()
