"""Build an independent, native-frequency CMC100 research HDF5 snapshot."""
import hashlib
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('data')
OUT = Path('outputs/cmc100_h5_snapshot')
AUDIT = Path('outputs/cmc100_dual_venue_audit')
MAP = Path('outputs/cmc100_dual_venue_mapping')
P0 = Path('outputs/cmc100_p0_backfill')
UNI = Path('outputs/cmc100_expansion/universe_monthly_cmc100.csv')
DAY_MS = 86400000
AUDIT_END = pd.Timestamp('2026-12-17')
SOURCES = {
    ('binance','perp_5m'): ['crypto_quant_5m/klines/*/*.parquet','crypto_quant_5m_cmc100/klines/*/*.parquet','cmc100_p0_backfill/binance/perp_5m/*/*.parquet'],
    ('binance','spot_5m'): ['crypto_quant_spot_5m_cmc50/klines/*/*.parquet'],
    ('binance','premium_5m'): ['crypto_quant_premium_5m_cmc50/klines/*/*.parquet','cmc100_p0_backfill/binance/premium_5m/*/*.parquet'],
    ('binance','metrics_5m'): ['crypto_quant_metrics_cmc50/panel/*.parquet','cmc100_p0_backfill/binance/metrics_5m/*/*.parquet'],
    ('binance','oi_5m_archive'): ['crypto_quant_oi_cmc50/daily/*/*.csv','crypto_quant_oi_cmc50/rest/*/*.csv'],
    **{('bybit',d):[f'bybit_cmc50/{f}/*.parquet',f'cmc100_p0_backfill/bybit/{f}/*.parquet'] for d,f in
       [('perp_1d','kline_d'),('funding','funding'),('oi_1h','oi_1h'),('ratio_1d','ratio_1d')]},
    ('bybit','oi_5m'): ['bybit_cmc50/oi_5m/*.parquet'],
    ('bybit','tickers_snapshot'): ['bybit_cmc50/snapshots/*.parquet'],
}
INTERVAL = {'perp_5m':300000,'spot_5m':300000,'premium_5m':300000,'metrics_5m':300000,
            'oi_5m_archive':300000,'oi_5m':300000,'oi_1h':3600000,'perp_1d':DAY_MS,'ratio_1d':DAY_MS,
            'funding':0,'tickers_snapshot':0}
RENAMES = {'open_time_ms':'event_time_ms','close_time_ms':'close_ts','ts':'event_time_ms',
           'taker_buy_base':'taker_buy_base_volume','taker_buy_quote':'taker_buy_quote_volume'}
HDF_KEYS = {'klines_daily':'perp_1d','funding_events':'funding'}
FEATURES = {
    'perp_5m':['open','high','low','close','volume'],
    'spot_5m':['open','high','low','close','volume'],
    'premium_5m':['open','high','low','close'],
    'metrics_5m':['oi','oi_value','top_count_lsr','top_sum_lsr','count_lsr','taker_lsr'],
    'oi_5m_archive':['sum_open_interest','sum_open_interest_value'],
    'oi_1h':['oi'],'oi_5m':['oi'],'perp_1d':['open','high','low','close','volume'],
    'funding':['funding_rate'],'ratio_1d':['buy_ratio','sell_ratio'],
}


def ms(values):
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values,errors='coerce')
    result = pd.to_datetime(values,utc=True,errors='coerce').dt.as_unit('ms')
    return result.astype('int64').where(result.notna())


def safe_symbol(symbol):
    return 's_'+symbol.encode().hex()


def hdf_frame(frame):
    clean = frame.reset_index(drop=True).copy()
    for col in clean.select_dtypes(include=['string','object','category']).columns:
        clean[col] = clean[col].astype('string').fillna('').astype(object)
    return clean


def put(store,key,frame):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        store.put(key,hdf_frame(frame),format='fixed')


def normalize(frame,dataset,source,excluded=None,snapshot_day=None):
    if frame.empty:
        return frame
    frame = frame.rename(columns=RENAMES).copy()
    for field in ['funding_time','date','create_time','close_time']:
        if field in frame:
            name = 'close_ts' if field=='close_time' else 'event_time_ms'
            frame[name] = ms(frame.pop(field))
    if snapshot_day is not None:
        frame['event_time_ms'] = snapshot_day.value//1_000_000
    frame = frame.dropna(subset=['event_time_ms'])
    frame['event_time_ms'] = frame.event_time_ms.astype('int64')
    event = frame.event_time_ms
    freq = INTERVAL[dataset]
    good = event.mod(freq).eq(0) if freq>0 else pd.Series(True,index=frame.index)
    if dataset in FEATURES:
        numeric = frame[FEATURES[dataset]].apply(pd.to_numeric,errors='coerce')
        good &= np.isfinite(numeric).all(axis=1)
    if dataset in ('perp_5m','perp_1d','spot_5m'):
        good &= frame.close.gt(0)
        if dataset.startswith('perp'):
            good &= ~(frame.volume.eq(0) & frame[['open','high','low']].eq(frame.close,axis=0).all(axis=1))
    if dataset=='funding' and 'rate_type' in frame:
        good &= frame.rate_type.eq('Regular')
    if 'close_ts' in frame and dataset in ('perp_5m','spot_5m','premium_5m'):
        good &= frame.close_ts.eq(event+freq-1)
    if excluded:
        good &= ~event.floordiv(DAY_MS).isin(excluded)
    frame = frame.loc[good].copy()
    # Availability is a modeling policy where historical receipt times are unavailable.
    lag = freq or (DAY_MS if dataset=='tickers_snapshot' else 1)
    frame['available_at_ms'] = frame.event_time_ms+lag
    frame['source_id'] = source
    return frame


def list_inputs(symbols,bybit_symbols):
    jobs = defaultdict(list)
    sources = []
    for (venue,dataset),patterns in SOURCES.items():
        for pattern in patterns:
            sid = len(sources)+1
            sources.append(dict(source_id=sid,venue=venue,dataset=dataset,path_pattern=str(ROOT/pattern),precedence=sid))
            for path in sorted(ROOT.glob(pattern)):
                if dataset=='tickers_snapshot':
                    jobs[venue,dataset,'snapshot'].append((sid,path))
                    continue
                symbol = path.parent.name if pattern.endswith('*/*.parquet') or pattern.endswith('*/*.csv') else path.stem
                if symbol in (symbols if venue=='binance' else bybit_symbols):
                    jobs[venue,dataset,symbol].append((sid,path))
    return jobs,sources


def read_job(dataset,symbol,files,exclusions, allowed_bybit):
    out, rejects = [],0
    for sid,path in files:
        frame = pd.read_csv(path) if path.suffix=='.csv' else pd.read_parquet(path)
        snapshot_day=None
        if dataset=='tickers_snapshot':
            frame=frame.loc[frame.symbol.isin(allowed_bybit)]
            snapshot_day=pd.to_datetime(path.stem.split('_')[-1],format='%Y%m%d')
        root=path.parts[1]
        result=normalize(frame,dataset,sid,exclusions.get((root,symbol)),snapshot_day)
        rejects += len(frame)-len(result)
        if len(result):
            out.append(result)
    return out,rejects


def build(sample):
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/('sample.h5' if sample else 'cmc100_binance_bybit_20261218_v1.h5')
    temp=target.with_suffix('.h5.partial')
    if target.exists():
        raise FileExistsError(target)
    mapping=pd.read_csv(MAP/'symbol_mapping.csv')
    universe=pd.read_csv(UNI,parse_dates=['effective_date','effective_end_date'])
    baseline=pd.read_csv(AUDIT/'coverage_by_symbol_month.csv')
    symbols=set(universe.binance_symbol)
    # Retain raw same-code Bybit series for investigation even where segment identity is unresolved.
    bybit_symbols=symbols | set(mapping.bybit_symbol.dropna())
    if sample:
        symbols &= {'BTCUSDT','1INCHUSDT','EOSUSDT'}
        bybit_symbols &= symbols
    jobs,sources=list_inputs(symbols,bybit_symbols)
    exclusions=defaultdict(set)
    metadata=[UNI,MAP/'symbol_mapping.csv',MAP/'unconfirmed_mapping.csv',MAP/'unresolved_index_candidates.csv',
        AUDIT/'coverage_by_symbol_month.csv',P0/'coverage_by_month.csv',P0/'remaining_gaps.csv',P0/'unconfirmed_mapping_gaps.csv']
    for root in ['crypto_quant_5m','crypto_quant_5m_cmc100']:
        p=ROOT/root/'quality_exclusions.json'
        metadata.append(p)
        for row in json.loads(p.read_text()):
            exclusions[root,row['symbol']].add(pd.Timestamp(row['date']).value//1_000_000//DAY_MS)
    hdf_paths=[ROOT/'crypto_quant.h5',ROOT/'crypto_quant_cmc100.h5']
    files=sorted(set(metadata+hdf_paths+[p for job in jobs.values() for _,p in job]))
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in files}
    schemas=[]
    counts={}
    record_times={}
    with pd.HDFStore(temp,'w',complevel=5,complib='blosc:zstd') as store:
        with pd.HDFStore(hdf_paths[0],'r') as original, pd.HDFStore(hdf_paths[1],'r') as expanded:
            for key in ['cmc100_constituents','cmc100_daily','futures_contracts','universe_monthly']:
                put(store,'/universe/'+('cmc50_monthly' if key=='universe_monthly' else key),original[key])
            for key,dataset in HDF_KEYS.items():
                for source_store, source_path in zip([original,expanded],hdf_paths):
                    sid=len(sources)+1
                    sources.append(dict(source_id=sid,venue='binance',dataset=dataset,path_pattern=f'{source_path}:{key}',precedence=sid))
                    data=source_store[key]
                    for symbol,frame in data[data.symbol.isin(symbols)].groupby('symbol'):
                        jobs['binance',dataset,symbol].append((sid,frame))
        put(store,'/universe/cmc100_monthly',universe)
        put(store,'/meta/symbol_mapping',mapping)
        for p in metadata[2:8]:
            put(store,'/quality/'+p.stem,pd.read_csv(p,low_memory=False))
        put(store,'/meta/source_catalog',pd.DataFrame(sources))
        timing=pd.DataFrame([
            (d,INTERVAL[d] or (DAY_MS if d=='tickers_snapshot' else 1),
             'bar_period_end' if d in ('perp_1d','perp_5m','spot_5m','premium_5m') else 'estimated_lag')
            for d in INTERVAL],columns=['dataset','availability_lag_ms','availability_basis'])
        put(store,'/meta/availability_policy',timing)
        for i,((venue,dataset,symbol),inputs) in enumerate(sorted(jobs.items()),1):
            if isinstance(inputs[0][1],pd.DataFrame):
                parts=[normalize(frame,dataset,sid) for sid,frame in inputs]
                rejects=sum(len(frame) for _,frame in inputs)-sum(map(len,parts))
            else:
                parts,rejects=read_job(dataset,symbol,inputs,exclusions,bybit_symbols)
            if not parts:
                continue
            frame=pd.concat(parts,ignore_index=True)
            if frame.empty:
                continue
            keys=['event_time_ms','symbol'] if dataset=='tickers_snapshot' else ['event_time_ms']
            # Preserve the original valid row on overlap; older archives precede the backfill.
            duplicate=int(frame.duplicated(keys).sum())
            frame=frame.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
            key=f'/{venue}/{dataset}/{safe_symbol(symbol)}'
            assert frame.available_at_ms.gt(frame.event_time_ms).all()
            put(store,key,frame)
            restored=store[key]
            pd.testing.assert_frame_equal(hdf_frame(restored),hdf_frame(frame),check_dtype=True,check_exact=True)
            ts=restored.event_time_ms.to_numpy()
            if dataset!='tickers_snapshot':
                days,n=np.unique(ts//DAY_MS,return_counts=True)
                counts[venue,dataset,symbol]=dict(zip(days,n))
                if venue=='bybit':
                    record_times[dataset,symbol]=ts
            schemas.append(dict(venue=venue,dataset=dataset,symbol=symbol,h5_key=key,rows=len(frame),
                first_event_ms=int(ts[0]),last_event_ms=int(ts[-1]),duplicate_rows=duplicate,
                rejected_rows=rejects,fields=list(frame.columns),frequency_ms=INTERVAL[dataset]))
            if i%100==0:
                print(i,len(jobs),flush=True)
        coverage,gaps=make_coverage(universe,mapping,baseline,counts,record_times,symbols)
        put(store,'/quality/coverage',coverage)
        put(store,'/quality/snapshot_gaps',gaps)
        catalog=pd.DataFrame(schemas)
        put(store,'/meta/datasets',catalog.assign(fields=catalog.fields.map(json.dumps)))
        store.flush()
    after={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in files}
    assert before==after,'source files changed during snapshot build'
    with pd.HDFStore(temp,'r') as verify:
        assert len(verify['/meta/datasets'])==len(schemas)
        assert len(verify['/quality/snapshot_gaps'])==len(gaps)
        assert len(verify['/meta/symbol_mapping'])==len(mapping)
        if sample:
            btc=verify[f'/binance/perp_5m/{safe_symbol("BTCUSDT")}']
            day=pd.Timestamp('2026-10-04').value//1_000_000
            candles=btc[btc.event_time_ms.between(day,day+DAY_MS-1)]
            assert len(candles)==288 and candles.available_at_ms.max()==day+DAY_MS
            assert btc.event_time_ms.is_monotonic_increasing and btc.event_time_ms.is_unique
            eos=verify[f'/bybit/funding/{safe_symbol("EOSUSDT")}']
            assert eos.event_time_ms.min()<pd.Timestamp('2025-01-01').value//1_000_000
            metrics_key=f'/binance/metrics_5m/{safe_symbol("1INCHUSDT")}'
            metric=verify[metrics_key]
            t=pd.Timestamp('2024-01-02').value//1_000_000
            assert metric.event_time_ms.between(t,t+DAY_MS-1).sum()==288
    temp.replace(target)
    if sample:
        (OUT/'sample_validation.json').write_text(json.dumps(dict(h5=target.name,partitions=len(schemas),
            rows=sum(s['rows'] for s in schemas),symbols=sorted(symbols),passed=True),indent=2))
        return
    coverage.to_csv(OUT/'coverage.csv',index=False)
    gaps.to_csv(OUT/'remaining_gaps.csv',index=False)
    pd.DataFrame([(p,*stats) for p,stats in before.items()],columns=['path','bytes','mtime_ns']).to_csv(OUT/'input_files.csv',index=False)
    with target.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    manifest=dict(h5=target.name,sha256=digest,bytes=target.stat().st_size,datasets=schemas,sources=sources,
        source_file_inventory='input_files.csv',source_files=len(before),source_stat_unchanged=True,
        timestamp='UTC epoch milliseconds',coverage_through_utc='2026-12-16',
        merge_precedence='original valid rows first; original quality exclusions removed before merge',
        availability_policy={'bar':'period end','oi_metrics_ratio':'event plus one native interval; estimated',
            'funding':'event plus 1 ms; estimated after settlement','snapshot':'file UTC date plus one day; estimated'},
        bybit_pairing='requires matched mapping segment; unconfirmed raw rows are quarantined logically by the segment join')
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(target,len(schemas),sum(s['rows'] for s in schemas),len(gaps),flush=True)


def make_coverage(universe,mapping,baseline,counts,record_times,symbols):
    eligible=defaultdict(list)
    for row in mapping[mapping.status.str.startswith('matched')].itertuples():
        a=pd.Timestamp(row.segment_start_utc).value//1_000_000
        b=pd.Timestamp(row.segment_end_utc).value//1_000_000
        eligible[row.binance_symbol].append((a,b,row.bybit_symbol))
    bybit_counts={}
    for symbol, windows in eligible.items():
        for venue,dataset in SOURCES:
            if venue!='bybit' or dataset=='tickers_snapshot':
                continue
            chunks=[]
            for a,b,code in windows:
                ts=record_times.get((dataset,code))
                if ts is not None:
                    chunks.append(ts[np.searchsorted(ts,a):np.searchsorted(ts,b)])
            if chunks:
                days,n=np.unique(np.concatenate(chunks)//DAY_MS,return_counts=True)
                bybit_counts[dataset,symbol]=dict(zip(days,n))
    groups={(r.effective_date,r.cmc_id):r.group for r in mapping.assign(effective_date=pd.to_datetime(mapping.effective_date)).itertuples()}
    specs=sorted(set((r.venue.lower(),r.dataset) for r in baseline.itertuples()))
    totals=defaultdict(lambda:[0,0,0,set(),set()])
    gaps=[]
    for row in universe[universe.binance_symbol.isin(symbols)].itertuples():
        group=groups[row.effective_date,row.cmc_id]
        stop=min(AUDIT_END,row.effective_end_date) if pd.notna(row.effective_end_date) else AUDIT_END
        if stop<=row.effective_date:
            continue
        for date in pd.date_range(row.effective_date,stop,inclusive='left'):
            day=date.value//1_000_000//DAY_MS
            month=date.strftime('%Y-%m')
            for venue,dataset in specs:
                if venue=='bybit' and dataset=='oi_5m' and not pd.Timestamp('2026-06-08')<=date<=pd.Timestamp('2026-09-22'):
                    continue
                expected=max(1,DAY_MS//INTERVAL[dataset]) if INTERVAL[dataset] else 1
                values=bybit_counts.get((dataset,row.binance_symbol),{}) if venue=='bybit' else counts.get((venue,dataset,row.binance_symbol),{})
                n=min(expected,values.get(day,0))
                cell=totals[month,venue,dataset,group]
                cell[0]+=expected
                cell[1]+=n
                cell[2]+=1
                cell[3].add(row.binance_symbol)
                if n:
                    cell[4].add(row.binance_symbol)
                if n<expected:
                    reason='missing_or_invalid'
                    if venue=='bybit' and not any(a<=day*DAY_MS and b>=(day+1)*DAY_MS for a,b,_ in eligible[row.binance_symbol]):
                        reason='outside_or_unconfirmed_mapping'
                    gaps.append((month,date,row.binance_symbol,group,venue,dataset,expected,n,expected-n,reason))
    coverage=pd.DataFrame([(*key,*val[:3],len(val[3]),len(val[4]),val[1]/val[0]) for key,val in sorted(totals.items())],
        columns=['month','venue','dataset','group','expected_slots','observed_slots','member_days','member_symbols','observed_symbols','coverage'])
    detail=pd.DataFrame(gaps,columns=['month','date','symbol','group','venue','dataset','expected_slots','observed_slots','missing_slots','reason'])
    assert detail.missing_slots.sum()==(coverage.expected_slots-coverage.observed_slots).sum()
    return coverage,detail


if __name__=='__main__':
    build('--sample' in sys.argv)
