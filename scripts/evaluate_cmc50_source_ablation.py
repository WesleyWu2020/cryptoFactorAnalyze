"""Matched-sample CMC50 source ablation with frozen scheme E monthly choices."""
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements import ceiling, ml_nested, ml_objective_monthly
from Reinforcement_Learning.dfq_improvements import ml_objective_monthly_2026_eval as e
from Reinforcement_Learning.dfq_improvements import source_panels

OUT = Path('outputs/cmc50_source_ablation')
AUDIT = Path('outputs/cmc50_source_audit')
CONTROL = Path('outputs/cmc100_expansion/e_baseline_replay')
OI = Path('data/crypto_quant_oi_cmc50')
SPOT = Path('data/crypto_quant_spot_5m_cmc50')
PREMIUM = Path('data/crypto_quant_premium_5m_cmc50')
STORE = Path('data/crypto_quant.h5')
DAY = 86_400_000


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def oi_daily(cutoff, start=None):
    roster = pd.read_csv(AUDIT/'oi_cmc50_final_coverage.csv')
    roster = roster.loc[roster.date.le(str(cutoff.date())) & roster.available_slots.eq(288)]
    if start is not None:
        roster = roster.loc[roster.date.ge(str(start.date()))]
    records = []
    for row in roster.itertuples():
        candidates = []
        for folder in ('daily','rest'):
            path = OI/folder/row.symbol/f'{row.date}.csv'
            if path.is_file():
                candidates.append(pd.read_csv(path,usecols=['create_time','sum_open_interest']))
        values = pd.concat(candidates,ignore_index=True)
        values['create_time'] = pd.to_datetime(values.create_time)
        values = values.sort_values('create_time')
        assert len(values)==288 and not values.create_time.dt.floor('5min').duplicated().any()
        start,end = values.sum_open_interest.iloc[[0,-1]]
        records.append((row.symbol,row.date,start,end))
    return pd.DataFrame(records,columns=['symbol','date','oi_start','oi_end'])


def intraday_daily(root, cutoff, spot=False, start=None):
    records = []
    limit = ((cutoff+pd.Timedelta(days=1)).value//1_000_000)
    columns=['open_time_ms','open','close']
    columns += ['quote_volume','taker_buy_quote'] if spot else []
    for path in sorted((root/'klines').glob('*/*.parquet')):
        if path.stem > str(cutoff.to_period('M')) or (start is not None and path.stem < str(start.to_period('M'))):
            continue
        x = pd.read_parquet(path,columns=columns)
        x = x.loc[x.open_time_ms.lt(limit)]
        if start is not None:
            x = x.loc[x.open_time_ms.ge(start.value//1_000_000)]
        x = x.sort_values('open_time_ms')
        groups = x.groupby(x.open_time_ms//DAY)
        count = groups.close.size()
        if spot:
            daily = groups.agg(first=('open','first'),last=('close','last'),
                               quote=('quote_volume','sum'),buy=('taker_buy_quote','sum'))
        else:
            daily = groups.close.agg(['mean','last','std'])
        daily = daily.loc[count.eq(288)].reset_index()
        daily['date'] = pd.to_datetime(daily.pop('open_time_ms'),unit='D').dt.strftime('%Y-%m-%d')
        daily['symbol'] = path.parent.name
        records.append(daily)
    return pd.concat(records,ignore_index=True)


def daily_inputs(end, start=None):
    oi = oi_daily(end,start)
    spot = intraday_daily(SPOT,end,spot=True,start=start).rename(columns={'symbol':'spot_symbol'})
    mappings = pd.read_csv(AUDIT/'spot_cmc50_coverage.csv',usecols=['binance_symbol','spot_symbol','date','verified_slots'])
    spot = mappings.loc[mappings.verified_slots.eq(288)].merge(
        spot,on=['spot_symbol','date'],validate='one_to_one').rename(columns={'binance_symbol':'symbol'})
    premium = intraday_daily(PREMIUM,end,start=start)
    return dict(oi=oi,spot=spot,premium=premium)


def features(daily, dates, columns, open_, close):
    def wide(frame,field):
        return frame.assign(date=pd.to_datetime(frame.date)).pivot(
            index='date',columns='symbol',values=field).reindex(index=dates,columns=columns)

    oi, spot, premium = (daily[k] for k in ('oi','spot','premium'))
    ending = wide(oi,'oi_end')
    log_oi = np.log(ending.where(ending.gt(0)))
    start = wide(oi,'oi_start')
    log_start = np.log(start.where(start.gt(0)))
    first, last, quote, buy = (wide(spot,k) for k in ('first','last','quote','buy'))
    spot_return = np.log(last.where(last.gt(0))) - np.log(first.where(first.gt(0)))
    perp_return = np.log(close.where(close.gt(0))) - np.log(open_.where(open_.gt(0)))
    return {
        'oi':{'oi_intraday_log_change':log_oi-log_start,
              'oi_1d_log_change':log_oi.diff(1),'oi_7d_log_change':log_oi.diff(7)},
        'spot':{'spot_intraday_return':spot_return,'spot_perp_return_spread':spot_return-perp_return,
                'spot_taker_buy_share':buy.div(quote.where(quote.gt(0)))},
        'premium':{'premium_mean':wide(premium,'mean'),'premium_last':wide(premium,'last'),
                   'premium_std':wide(premium,'std')},
    }


def build(market):
    dates, columns = market.open.index, market.open.columns
    cutoff = pd.Timestamp('2026-06-30')
    raw = daily_inputs(dates[-1])
    for source, frame in raw.items():
        frame.to_parquet(OUT/f'{source}_daily.parquet',index=False)
    values = features(raw,dates,columns,market.open,market.context['close'])
    start = cutoff - pd.Timedelta(days=9)
    prefix = daily_inputs(cutoff,start)
    short_dates = dates[(dates>=start)&(dates<=cutoff)]
    bounded = features(prefix,short_dates,columns,market.open.loc[short_dates],
                       market.context['close'].loc[short_dates])
    audit = {}
    with pd.HDFStore(OUT/'cmc50_source_features.h5','w') as hdf:
        for source, panels in values.items():
            for name, frame in panels.items():
                a = frame.loc[cutoff-pd.Timedelta(days=2):cutoff].to_numpy()
                b = bounded[source][name].loc[cutoff-pd.Timedelta(days=2):].to_numpy()
                np.testing.assert_allclose(a,b,atol=1e-12,rtol=0,equal_nan=True)
                audit[name] = {'cells':int(np.isfinite(a).sum()),
                               'max_abs_diff':float(np.max(np.abs(a[np.isfinite(a)]-b[np.isfinite(a)]),initial=0))}
                hdf.put(f'/{source}/{name}',frame)
        for name in market.evaluator.feature_names:
            hdf.put(f'/frozen_e/{name}',market.evaluator.features[name])
        hdf.put('/eligible_cmc50',market.eligible)
    (OUT/'cutoff_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return values


def predictions(panel, choices, regimes, added=()):
    result = np.full((panel.T,panel.N),np.nan)
    for outer in e.outer_months_2026():
        month = outer['month']
        row = choices.loc[month]
        start, stop = e.train_bounds(outer['test_start'])
        train = panel.dates[(panel.dates>=start)&(panel.dates<=stop)]
        test = panel.dates[(panel.dates>=outer['test_start'])&(panel.dates<=outer['test_end'])]
        ids = [panel.names.index(name) for name in [*row.features.split(','),*added]]
        params = next(c for c in ml_nested.SHALLOW_GRID if c['name']==row.config)
        _, pred, _ = ml_objective_monthly.fit_variant(panel,train,test,ids,params,regimes)
        mask = panel.dates.isin(test)
        result[mask] = pred[mask]
    return {e.MODEL_NAME:result}


def evaluate(label,market,panel,pred,base,magnitude):
    result, daily, ic = e.evaluate(market,panel,pred,base,magnitude)
    result['experiment'] = label
    daily.to_parquet(OUT/f'{label}_daily.parquet',index=False)
    ic.to_parquet(OUT/f'{label}_ic.parquet',index=False)
    print(label,result[['standalone_net_bp','rank_ic','overlay_net_bp']].to_dict('records'),flush=True)
    return result,daily,ic


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=digest(STORE)
    market=source_panels.data_market('test')
    base_panel=ceiling.PanelData(market)
    regimes=ml_nested.causal_regimes(market.open)
    choices=pd.read_csv(CONTROL/'fits_2026Q1Q3.csv').set_index('month')
    shortlist=e.runner.load(source_panels.RUN/'shortlist.json')
    base=e.source_v4.base_scores(market,shortlist['base'])
    magnitude=float((shortlist.get('magnitude') or e.net_eval.magnitude_stats(shortlist['base']))['new'])
    ref,_,_=evaluate('e_full',market,base_panel,predictions(base_panel,choices,regimes),base,magnitude)
    saved=pd.read_csv(CONTROL/'results_2026Q1Q3.csv')
    metrics=['standalone_net_bp','rank_ic','overlay_net_bp']
    np.testing.assert_allclose(ref[metrics],saved[metrics],atol=1e-10,rtol=0)
    print('E replay matches frozen baseline',flush=True)
    groups=build(market)
    summaries=[ref]
    paired=[]
    coverage=[]
    for source, new in groups.items():
        mask=market.eligible & np.logical_and.reduce([np.isfinite(x) for x in new.values()])
        pair_market=copy(market)
        pair_market.eligible=mask
        pair_market.labels=market.labels.where(mask)
        pair_panel=copy(base_panel)
        pair_panel.market=pair_market
        pair_panel.eligible=mask.to_numpy()
        pair_panel.labels=pair_market.labels.to_numpy(dtype=float)
        pair_panel.y=ceiling._label_rank(pair_panel.labels,pair_panel.eligible)
        pair_panel.X=np.stack([ceiling._cross_rank(market.evaluator.features[n].to_numpy(),pair_panel.eligible)
                               for n in base_panel.names],axis=-1)
        matched_base=base.where(mask)
        r0,d0,i0=evaluate(source+'_e',pair_market,pair_panel,predictions(pair_panel,choices,regimes),matched_base,magnitude)
        added=copy(pair_panel)
        added.names=[*pair_panel.names,*new]
        added.X=np.concatenate([pair_panel.X,np.stack([
            ceiling._cross_rank(v.to_numpy(),pair_panel.eligible) for v in new.values()],axis=-1)],axis=-1)
        added.P=len(added.names)
        r1,d1,i1=evaluate(source+'_added',pair_market,added,predictions(added,choices,regimes,new),matched_base,magnitude)
        pd.testing.assert_series_equal(d0.base_net_bp,d1.base_net_bp)
        summaries.extend([r0,r1])
        for metric,left,right,col in [('net_bp',d1,d0,'standalone_net_bp'),
                                     ('rank_ic',i1,i0,'ic'),('a2_increment_bp',d1,d0,'overlay_diff_bp')]:
            diff=left.set_index('date')[col]-right.set_index('date')[col]
            paired.append({'source':source,'metric':metric,**e.joint_head.block_stats(diff)})
        for period,start,end in [('training_start_to_test_end','2024-01-01',e.TEST_END),
                                 ('test',e.TEST_START,e.TEST_END)]:
            coverage.append(dict(source=source,period=period,matched_coin_days=int(mask.loc[start:end].sum().sum()),
                                 baseline_coin_days=int(market.eligible.loc[start:end].sum().sum())))
        pd.concat(summaries).to_csv(OUT/'results.csv',index=False)
        pd.DataFrame(paired).to_csv(OUT/'paired.csv',index=False)
        pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    assert before==digest(STORE)
    (OUT/'manifest.json').write_text(json.dumps(dict(original_h5_sha256=before,
        feature_snapshot_sha256=digest(OUT/'cmc50_source_features.h5'),
        window='2026 Q1-Q3',baseline_exact=True),indent=2)+'\n')


def verify_raw_cutoff():
    cutoff = pd.Timestamp('2026-06-30')
    start = cutoff - pd.Timedelta(days=9)
    dates = pd.date_range(start,cutoff)
    from factor_common.data_provider import DataProvider
    provider = DataProvider(STORE,as_of=cutoff)
    with pd.HDFStore(OUT/'cmc50_source_features.h5','r') as hdf:
        columns = hdf['/eligible_cmc50'].columns
        opens = provider.get_single_data('open',start=start,end=cutoff).reindex(
            index=dates,columns=columns)
        close = provider.get_single_data('close',start=start,end=cutoff).reindex(
            index=dates,columns=columns)
        reconstructed = features(daily_inputs(cutoff,start),dates,opens.columns,opens,close)
        audit = {}
        for source, fields in reconstructed.items():
            for name, fresh in fields.items():
                # Compare after the maximum seven-day lag has matured.
                tail = fresh.iloc[7:]
                prior = hdf[f'/{source}/{name}'].loc[tail.index,tail.columns]
                a,b = prior.to_numpy(),tail.to_numpy()
                np.testing.assert_allclose(a,b,atol=1e-12,rtol=0,equal_nan=True)
                present = np.isfinite(a)
                audit[name] = dict(finite=int(present.sum()),
                                   mask_mismatches=int((present!=np.isfinite(b)).sum()),
                                   max_abs_diff=float(np.max(np.abs(a[present]-b[present]),initial=0)))
    (OUT/'raw_cutoff_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-raw-cutoff',action='store_true')
    if parser.parse_args().verify_raw_cutoff:
        verify_raw_cutoff()
    else:
        main()
