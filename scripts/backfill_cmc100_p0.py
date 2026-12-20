"""Backfill phase-three P0 gaps into an independent data directory."""
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts import backfill_cmc50_premium_5m as premium
from scripts import parse_cmc50_metrics_extra as metrics
from scripts import pull_bybit_cmc50 as bybit

DATA = Path('data/cmc100_p0_backfill')
OUT = Path('outputs/cmc100_p0_backfill')
AUDIT = Path('outputs/cmc100_dual_venue_audit')
MAPPING = Path('outputs/cmc100_dual_venue_mapping')
VISION = 'https://data.binance.vision/data/futures/um'
BYBIT = {'funding':'funding','perp_1d':'kline_d','oi_1h':'oi_1h','ratio_1d':'ratio_1d'}
DAY = pd.Timedelta(days=1)
bybit.ROOT = DATA/'bybit'
bybit.LIMITER = bybit.RateLimiter(14)


def save(frame, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    frame.to_parquet(tmp,index=False)
    tmp.replace(path)


def download(url):
    for attempt in range(3):
        try:
            r = bybit.session().get(url,timeout=(5,18))
            r.raise_for_status()
            return r.content
        except Exception as exc:
            if getattr(getattr(exc,'response',None),'status_code',None) in (403,404) or attempt == 2:
                raise


def archive(symbol, dataset, period, target):
    folder = {'metrics_5m':'metrics','perp_5m':'klines','premium_5m':'premiumIndexKlines'}[dataset]
    token = 'metrics' if dataset=='metrics_5m' else '5m'
    name = f'{symbol}-{token}-{target}.zip'
    middle = '' if dataset=='metrics_5m' else '/5m'
    url = f'{VISION}/{period}/{folder}/{quote(symbol,safe="")}{middle}/{quote(name,safe="")}'
    content = download(url)
    signature = download(url+'.CHECKSUM').decode().split()[0]
    if hashlib.sha256(content).hexdigest() != signature:
        raise ValueError('archive checksum mismatch')
    return content


def candle_frame(content, category):
    with ZipFile(io.BytesIO(content)) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.csv')]
        if len(names) != 1:
            raise ValueError('expected one CSV')
        with z.open(names[0]) as f:
            cols = ['ts','open','high','low','close','volume','close_ts','quote_volume','trade_count','taker_buy_base_volume','taker_buy_quote_volume','unused']
            df = pd.read_csv(f,header=None,names=cols,low_memory=False)
    df = df.apply(pd.to_numeric,errors='coerce').drop(columns='unused')
    valid = df[['ts','open','high','low','close','close_ts']].notna().all(axis=1)
    valid &= df.ts.mod(300000).eq(0) & df.close_ts.eq(df.ts+299999)
    valid &= df.low.le(df[['open','close']].min(axis=1)) & df.high.ge(df[['open','close']].max(axis=1))
    if category=='perp_5m':
        valid &= df.close.gt(0) & df.volume.ge(0) & df.quote_volume.ge(0) & df.trade_count.ge(0)
    else:
        df = df[['ts','open','high','low','close','close_ts']]
    df = df.loc[valid & ~df.ts.duplicated(keep=False)].copy()
    df['ts'] = df.ts.astype('int64')
    return df


def epoch(day):
    return pd.Timestamp(day).value//1_000_000


def run_binance(task):
    dataset, symbol, month, group = task
    path = DATA/'binance'/dataset/symbol/f'{month}.parquet'
    records, frames = [], []
    monthly = pd.DataFrame(columns=['ts'])
    month_error = ''
    if dataset!='metrics_5m':
        try:
            monthly = candle_frame(archive(symbol,dataset,'monthly',month),dataset)
        except Exception as exc:
            month_error = str(exc)
    for row in group.itertuples():
        start = epoch(row.date)
        bars = monthly.loc[monthly.ts.between(start,start+86399999)]
        errors = []
        if len(bars)!=288:
            try:
                content = archive(symbol,dataset,'daily',row.date)
                if dataset=='metrics_5m':
                    import tempfile
                    with tempfile.TemporaryDirectory() as temp:
                        p = Path(temp)/symbol/f'{symbol}-metrics-{row.date}.zip'
                        p.parent.mkdir()
                        p.write_bytes(content)
                        data, meta = metrics.parse_zip(p)
                        daily = pd.DataFrame(data,columns=metrics.COLS)
                        if meta.get('error'):
                            errors.append(meta['error'])
                else:
                    daily = candle_frame(content,dataset)
                bars = pd.concat([bars,daily],ignore_index=True).drop_duplicates('ts')
            except Exception as exc:
                errors.append(str(exc))
        if dataset=='premium_5m' and len(bars)<288:
            try:
                raw,_ = premium.rest(symbol,row.date)
                vals,_ = premium.validate(raw,start,start+86400000,'rest')
                rest = pd.DataFrame(vals.values(),columns=['ts','open','high','low','close','close_ts','source'])
                bars = pd.concat([bars,rest],ignore_index=True).drop_duplicates('ts')
            except Exception as exc:
                errors.append(str(exc))
        bars = bars.loc[bars.ts.between(start,start+86399999) & bars.ts.mod(300000).eq(0)].copy()
        accepted = len(bars)
        if dataset=='perp_5m' and accepted==288 and (symbol,row.date) in DAILY:
            reference = DAILY[symbol,row.date]
            ordered = bars.sort_values('ts')
            actual = [ordered.open.iloc[0],ordered.high.max(),ordered.low.min(),ordered.close.iloc[-1]]
            if not np.allclose(actual,reference,rtol=1e-6,atol=1e-10):
                errors.append('daily OHLC mismatch')
                bars = bars.iloc[:0]
                accepted = 0
        if accepted:
            frames.append(bars)
        records.append(dict(venue='Binance',dataset=dataset,symbol=symbol,date=row.date,
            new_slots=accepted,error='; '.join(errors or ([month_error] if accepted<288 and month_error else []))))
    if frames:
        save(pd.concat(frames,ignore_index=True).sort_values('ts'),path)
    return records


def pull_bounded_ratio(symbol, start, end):
    rows = []
    for window_start in range(start,end+1,450*86400000):
        window_end = min(window_start+450*86400000-1,end)
        result = bybit.get('/v5/market/account-ratio', dict(
            category='linear',symbol=symbol,period='1d',limit=500,
            startTime=window_start,endTime=window_end))
        rows.extend(dict(ts=int(row['timestamp']),buy_ratio=float(row['buyRatio']),
                         sell_ratio=float(row['sellRatio'])) for row in result.get('list',[]))
    if rows:
        save(pd.DataFrame(rows).drop_duplicates('ts').sort_values('ts'),
             bybit.ROOT/'ratio_1d'/f'{symbol}.parquet')


def run_bybit(task):
    dataset,symbol,group = task
    key = BYBIT[dataset]
    start = epoch(group.date.min())
    end = epoch(group.date.max())+86399999
    error = ''
    try:
        if dataset=='funding':
            bybit.pull_funding(symbol,start,end)
        elif dataset=='oi_1h':
            bybit.pull_oi(symbol,'1h',start,end,key,False)
        elif dataset=='perp_1d':
            bybit.pull_kline(symbol,start,end)
        else:
            pull_bounded_ratio(symbol,start,end)
    except Exception as exc:
        error = str(exc)
    path = bybit.ROOT/key/f'{symbol}.parquet'
    frame = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=['ts'])
    numeric = frame.select_dtypes(include='number').drop(columns='oi_value',errors='ignore')
    if len(frame):
        good = np.isfinite(numeric).all(axis=1)
        if dataset=='oi_1h':
            good &= frame.oi.ge(0) & frame.ts.mod(3600000).eq(0)
        elif dataset=='perp_1d':
            good &= frame.close.gt(0) & frame.volume.ge(0) & frame.ts.mod(86400000).eq(0)
            good &= frame.low.le(frame[['open','close']].min(axis=1)) & frame.high.ge(frame[['open','close']].max(axis=1))
        elif dataset=='ratio_1d':
            good &= frame.buy_ratio.between(0,1) & frame.sell_ratio.between(0,1)
            good &= (frame.buy_ratio+frame.sell_ratio).sub(1).abs().lt(.005)
        dates = pd.to_datetime(frame.ts,unit='ms').dt.strftime('%Y-%m-%d')
        frame = frame.loc[good & dates.isin(group.date)].drop_duplicates('ts')
        save(frame,path)
    days = pd.to_datetime(frame.ts,unit='ms').dt.strftime('%Y-%m-%d').value_counts()
    old_path = Path('data/bybit_cmc50')/key/f'{symbol}.parquet'
    union = days
    if old_path.exists() and len(frame):
        old = pd.read_parquet(old_path,columns=['ts'])
        times = pd.concat([old.ts,frame.ts]).drop_duplicates()
        union = pd.to_datetime(times,unit='ms').dt.strftime('%Y-%m-%d').value_counts()
    return [dict(venue='Bybit',dataset=dataset,symbol=symbol,date=day,new_slots=int(days.get(day,0)),
                 union_slots=int(union.get(day,0)),error=error) for day in group.date]


def plan():
    gaps = pd.read_csv(AUDIT/'gaps.csv')
    gap_bin = gaps[gaps.venue.eq('Binance') & (gaps.dataset.eq('perp_5m') & gaps.group.eq('CMC50') |
                   gaps.dataset.isin(['metrics_5m','premium_5m']) & gaps.group.eq('CMC100新增'))].copy()
    gap_bybit = gaps[gaps.venue.eq('Bybit') & gaps.dataset.isin(BYBIT)].copy()
    mapping = pd.read_csv(MAPPING/'symbol_mapping.csv',parse_dates=['segment_start_utc','segment_end_utc'],date_format='mixed')
    eligible = set()
    for row in mapping[mapping.status.str.startswith('matched')].itertuples():
        for day in pd.date_range(row.segment_start_utc.ceil('D'),row.segment_end_utc.floor('D'),inclusive='left'):
            eligible.add((row.binance_symbol,day.strftime('%Y-%m-%d')))
    use = pd.Series([(s,d) in eligible for s,d in zip(gap_bybit.symbol,gap_bybit.date)],index=gap_bybit.index)
    gap_bybit.loc[~use].to_csv(OUT/'unconfirmed_mapping_gaps.csv',index=False)
    gap_bybit = gap_bybit.loc[use]
    gap_bin['partition'] = gap_bin.date.str[:7]
    return gap_bin,gap_bybit


def execute(tasks, fn, label, workers):
    part = OUT/'receipts'/label
    part.mkdir(parents=True,exist_ok=True)
    def one(task):
        key = '-'.join(task[:-1])
        path = part/f'{key}.csv'
        if path.exists():
            return
        rows = fn(task)
        tmp = path.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(path)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(one,tasks),1):
            if i%50==0:
                print(label,i,len(tasks),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    bins,bb = plan()
    if '--sample' in sys.argv:
        sample_bin = bins[((bins.dataset=='perp_5m') & (bins.symbol=='BTCUSDT') & (bins.date=='2026-10-04')) |
                          (bins.dataset.isin(['metrics_5m','premium_5m']) & (bins.symbol=='1INCHUSDT') & (bins.date=='2024-01-02'))]
        sample_rows = []
        for key,g in sample_bin.groupby(['dataset','symbol','partition']):
            sample_rows.extend(run_binance((*key,g)))
        # Independent Bybit cross-check against known historical local values.
        sample_data = Path('data/bybit_cmc50')
        for dataset,folder in BYBIT.items():
            day = '2024-01-15'
            group = pd.DataFrame({'date':[day]})
            rows = run_bybit((dataset,'BTCUSDT',group))
            p = bybit.ROOT/folder/'BTCUSDT.parquet'
            recovered = pd.read_parquet(p).set_index('ts')
            ref = pd.read_parquet(sample_data/folder/'BTCUSDT.parquet').set_index('ts')
            pd.testing.assert_frame_equal(recovered,ref.loc[recovered.index,recovered.columns],check_exact=False,rtol=1e-8)
            assert len(recovered)>0
            sample_rows.extend(rows)
        result = pd.DataFrame(sample_rows)
        result.to_csv(OUT/'sample_validation.csv',index=False)
        assert len(result)==7 and result.loc[result.venue.eq('Binance'),'new_slots'].eq(288).all(), result
        print(result.to_string(index=False))
        return
    if '--retry-ratio' in sys.argv:
        for path in (OUT/'receipts'/'bybit').glob('ratio_1d-*.csv'):
            path.unlink()
        tasks = [(*key,g) for key,g in bb[bb.dataset.eq('ratio_1d')].groupby(['dataset','symbol'])]
        execute(tasks,run_bybit,'bybit',10)
        return
    order = {'perp_5m':0,'premium_5m':1,'metrics_5m':2}
    bt = sorted([(*key,g) for key,g in bins.groupby(['dataset','symbol','partition'])],key=lambda x:(order[x[0]],x[2],x[1]))
    yt = [(*key,g) for key,g in bb.groupby(['dataset','symbol'])]
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(execute,bt,run_binance,'binance',32)
        b = pool.submit(execute,yt,run_bybit,'bybit',10)
        a.result()
        b.result()


if __name__=='__main__':
    ref = pd.read_hdf('data/crypto_quant.h5','klines_daily')
    DAILY = {(r.symbol,r.date.strftime('%Y-%m-%d')):[r.open,r.high,r.low,r.close] for r in ref.itertuples() if r.volume>0}
    if '--sample' in sys.argv:
        DATA = DATA/'sample'
        bybit.ROOT = DATA/'bybit'
    main()
