"""Inventory local CMC100 market data without writing to source directories."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path('data')
OUT = Path('outputs/cmc100_dual_venue_audit')
END = pd.Timestamp('2026-12-17')  # exclusive UTC day boundary
START = pd.Timestamp('2024-01-01')
SOURCES = [
    ('Binance', 'perp_5m', 288, 'date', 'crypto_quant_5m/klines/*/*.parquet'),
    ('Binance', 'perp_5m_extension', 288, 'date', 'crypto_quant_5m_cmc100/klines/*/*.parquet'),
    ('Binance', 'spot_5m', 288, 'open_time_ms', 'crypto_quant_spot_5m_cmc50/klines/*/*.parquet'),
    ('Binance', 'premium_5m', 288, 'open_time_ms', 'crypto_quant_premium_5m_cmc50/klines/*/*.parquet'),
    ('Binance', 'metrics_5m', 288, 'ts', 'crypto_quant_metrics_cmc50/panel/*.parquet'),
    ('Binance', 'oi_5m_archive', 288, 'create_time', 'crypto_quant_oi_cmc50/daily/*/*.csv'),
    ('Bybit', 'perp_1d', 1, 'ts', 'bybit_cmc50/kline_d/*.parquet'),
    ('Bybit', 'funding', 0, 'ts', 'bybit_cmc50/funding/*.parquet'),
    ('Bybit', 'oi_1h', 24, 'ts', 'bybit_cmc50/oi_1h/*.parquet'),
    ('Bybit', 'oi_5m', 288, 'ts', 'bybit_cmc50/oi_5m/*.parquet'),
    ('Bybit', 'ratio_1d', 1, 'ts', 'bybit_cmc50/ratio_1d/*.parquet'),
]


def describe(frame, clock, slots):
    """Count distinct valid grid timestamps by UTC day."""
    times = pd.to_datetime(frame[clock], utc=True, unit='ms' if frame[clock].dtype.kind in 'iu' else None).dt.tz_localize(None)
    keep = times.notna()
    if 'close' in frame and 'premium' not in frame.attrs.get('source', ''):
        keep &= frame.close.gt(0)
        if frame.attrs.get('source') in ('perp_1d', 'perp_5m', 'perp_5m_extension') and 'volume' in frame:
            keep &= ~(frame.volume.eq(0) & frame[['open','high','low']].eq(frame.close, axis=0).all(axis=1))
    if slots > 1:
        keep &= times.eq(times.dt.floor(f'{1440 // slots}min'))
    return times[keep].drop_duplicates().dt.normalize().value_counts(), times.min(), times.max()


def scan(job):
    venue, dataset, slots, clock, path = job
    df = pd.read_csv(path) if path.suffix == '.csv' else pd.read_parquet(path)
    df.attrs['source'] = dataset
    symbol = path.parent.name if len(path.relative_to(DATA).parts) == 4 else path.stem
    counts, start, end = describe(df, clock, slots)
    return (venue, dataset, symbol, counts, start, end, tuple(df.columns), len(df))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with pd.HDFStore(DATA / 'crypto_quant.h5', 'r') as store:
        base = store['universe_monthly']
        hdf_schema = [(key, ', '.join(store.select(key, stop=1).columns)) for key in store.keys()]
        daily, funding = store['klines_daily'], store['funding_events']
    universe = pd.read_csv('outputs/cmc100_expansion/universe_monthly_cmc100.csv', parse_dates=['effective_date', 'effective_end_date'])
    original = set(zip(base.effective_date, base.cmc_id))
    universe['group'] = ['CMC50' if (day, cid) in original else 'CMC100新增' for day, cid in zip(universe.effective_date, universe.cmc_id)]
    bybit = pd.read_csv(DATA / 'bybit_cmc50/meta/symbols.csv').set_index('binance_symbol')
    records = []
    for dataset, clock, slots, frame in [('perp_1d', 'date', 1, daily), ('funding', 'funding_time', 0, funding)]:
        for symbol, subset in frame.groupby('symbol'):
            subset.attrs['source'] = dataset
            counts, start, end = describe(subset, clock, slots)
            records.append(('Binance', dataset, symbol, counts, start, end, tuple(frame.columns), len(subset)))
    for venue, dataset, slots, clock, pattern in SOURCES:
        with ThreadPoolExecutor(max_workers=8) as pool:
            records.extend(pool.map(scan, ((venue, dataset, slots, clock, path) for path in sorted(DATA.glob(pattern)))))
        print(dataset, flush=True)

    eligibility = pd.read_csv('outputs/cmc100_expansion/eligibility_monthly.csv')
    eligibility.to_csv(OUT/'index_eligibility.csv', index=False)
    for path in sorted(DATA.glob('bybit_cmc50/snapshots/*.parquet')):
        snap = pd.read_parquet(path)
        asof = pd.to_datetime(path.stem.split('_')[-1], format='%Y%m%d')
        for symbol, subset in snap.groupby('symbol'):
            records.append(('Bybit', 'tickers_snapshot', symbol, pd.Series(dtype=int), asof, asof, tuple(snap.columns), len(subset)))

    counts = {}
    inventory = []
    for venue, dataset, symbol, days, start, end, fields, rows in records:
        inventory.append((venue, dataset, symbol, start, end, rows, ', '.join(fields)))
        if dataset.startswith('perp_5m'):
            path = DATA / ('crypto_quant_5m_cmc100' if dataset.endswith('extension') else 'crypto_quant_5m') / 'quality_exclusions.json'
            days = days.drop(exclusions[path].get(symbol, []), errors='ignore')
            dataset = 'perp_5m'
        key = venue, dataset, symbol
        counts[key] = pd.concat([counts[key], days], axis=1, sort=False).max(axis=1) if key in counts else days
    files = pd.DataFrame(inventory, columns=['venue','dataset','symbol','first_event','last_event','rows','fields'])
    files.groupby(['venue','dataset','symbol','fields'], as_index=False).agg(first_event=('first_event','min'), last_event=('last_event','max'), rows=('rows','sum')).to_csv(OUT/'inventory_by_symbol.csv', index=False)
    assets = files.groupby(['venue','dataset','fields'], as_index=False).agg(first_event=('first_event','min'),last_event=('last_event','max'),symbols=('symbol','nunique'),rows=('rows','sum'))
    assets.to_csv(OUT/'field_catalog.csv', index=False)
    pd.DataFrame(hdf_schema, columns=['key','fields']).to_csv(OUT/'hdf_schema.csv', index=False)

    specs = [(v, d, n) for v,d,n,_,_ in SOURCES if d != 'perp_5m_extension']
    specs += [('Binance','perp_1d',1),('Binance','funding',0)]
    rows, gaps = [], []
    for member in universe.itertuples():
        symbol = member.binance_symbol
        days = pd.date_range(max(START, member.effective_date), min(END, member.effective_end_date if pd.notna(member.effective_end_date) else END), inclusive='left')
        if not len(days):
            continue
        for venue, dataset, slots in specs:
            query = symbol
            reason = None
            if venue == 'Bybit':
                if symbol not in bybit.index:
                    reason = '历史映射待核'
                elif not bybit.at[symbol,'available']:
                    reason = '现有映射标记无合约'
                else:
                    query = bybit.at[symbol,'bybit_symbol']
            targeted = days
            if venue == 'Bybit' and dataset == 'oi_5m':
                targeted = days[(days >= '2026-06-08') & (days <= '2026-09-22')]
            if not len(targeted):
                continue
            data = counts.get((venue,dataset,query), pd.Series(dtype=int))
            for month in targeted.to_period('M').unique():
                dates = targeted[targeted.to_period('M') == month]
                actual = data.reindex(dates, fill_value=0)
                full = actual.ge(slots or 1)
                missing = (slots or 1) - actual.clip(upper=slots or 1)
                rows.append((str(month),member.group,symbol,venue,dataset,len(dates),int(actual.gt(0).sum()),int(full.sum()),len(dates)*(slots or 1),int(missing.sum())))
                for day in dates[~full]:
                    cause = reason or ('部分时点缺失' if actual[day] else '无有效记录')
                    if not reason and venue == 'Bybit' and pd.notna(bybit.at[symbol,'launch_ts']) and day < pd.to_datetime(bybit.at[symbol,'launch_ts'], unit='ms').normalize():
                        cause = '早于本地元数据所列当前合约上线日，需核历史合约'
                    if not reason and venue == 'Binance' and counts.get(('Binance','perp_1d',symbol),pd.Series(dtype=int)).get(day,0) == 0:
                        cause = '无有效 Binance 永续日线，需核上市下市或日线缺口'
                    gaps.append((str(month),str(day.date()),member.group,symbol,venue,dataset,int(actual[day]),int(missing[day]),cause))
    matrix = pd.DataFrame(rows,columns=['month','group','symbol','venue','dataset','member_days','observed_days','complete_days','expected_slots','missing_slots'])
    matrix = matrix.groupby(["month","group","symbol","venue","dataset"], as_index=False).sum()
    detail = pd.DataFrame(gaps,columns=['month','date','group','symbol','venue','dataset','observed_slots','missing_slots','reason'])
    matrix.to_csv(OUT/'coverage_by_symbol_month.csv',index=False)
    keys = ['month','group','venue','dataset']
    sum_cols = ['member_days','observed_days','complete_days','expected_slots','missing_slots']
    monthly = matrix.groupby(keys).agg(**{c:(c,'sum') for c in sum_cols},member_symbols=('symbol','nunique')).reset_index()
    monthly['slot_coverage'] = 1-monthly.missing_slots/monthly.expected_slots
    monthly.to_csv(OUT/'coverage_matrix.csv',index=False)
    detail.to_csv(OUT/'gaps.csv',index=False)
    eligible = detail[detail.reason.isin(['无有效记录','部分时点缺失','历史映射待核']) & detail.dataset.ne('oi_5m')]
    priority = eligible.groupby(['venue','dataset','group','symbol','month','reason'],as_index=False).agg(gap_days=('date','size'),missing_slots=('missing_slots','sum'))
    priority['priority'] = np.where(priority.reason.eq('历史映射待核'),'P0 映射',np.where(priority.dataset.isin(['spot_5m','oi_5m_archive']),'P1','P0'))
    priority.sort_values(['priority','venue','dataset','gap_days'],ascending=[True,True,True,False]).to_csv(OUT/'backfill_priority.csv', index=False)
    totals = matrix.groupby(keys[1:])[sum_cols].sum().reset_index()
    totals['slot_coverage'] = (100*(1-totals.missing_slots/totals.expected_slots)).map('{:.2f}%'.format)
    totals.to_csv(OUT/'coverage_totals.csv',index=False)
    assert not matrix.duplicated(['month','group','symbol','venue','dataset']).any()
    assert matrix.missing_slots.sum() == detail.missing_slots.sum()
    assert matrix.complete_days.le(matrix.observed_days).all()
    assert matrix.observed_days.le(matrix.member_days).all()
    print(totals.to_string(index=False),flush=True)
    print(f'{len(matrix):,} matrix detail rows, {len(detail):,} gap rows', flush=True)


exclusions = {}
for root in ['crypto_quant_5m','crypto_quant_5m_cmc100']:
    path = DATA/root/'quality_exclusions.json'
    excluded = pd.DataFrame(json.loads(path.read_text()))
    exclusions[path] = {symbol:pd.to_datetime(group.date).tolist() for symbol,group in excluded.groupby('symbol')} if len(excluded) else {}

if __name__ == '__main__':
    main()
