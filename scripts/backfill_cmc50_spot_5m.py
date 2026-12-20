"""Verify and backfill Binance Spot 5m for frozen historical CMC50 coin-days."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlencode
from zipfile import ZipFile

import pandas as pd
from requests import HTTPError

from scripts.backfill_cmc50_oi import download, write

AUDIT = Path('outputs/cmc50_source_audit')
ROOT = Path('data/crypto_quant_spot_5m_cmc50')
API = 'https://data-api.binance.vision/api/v3/klines'
VISION = 'https://data.binance.vision'
S3 = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
BAR = 300_000
COLUMNS = ['open_time_ms', 'open', 'high', 'low', 'close', 'volume', 'close_time_ms',
           'quote_volume', 'trade_count', 'taker_buy_base', 'taker_buy_quote']
FTM_NOTICE = 'https://www.binance.com/en/support/announcement/detail/aec6fcbc84b749eeab6690e6bcac2f3d'


def epoch(day):
    return pd.Timestamp(day, tz='UTC').value // 1_000_000


def timestamp(value):
    number = int(value)
    return number // 1000 if number >= 10**14 else number


def spot_api(symbol, start=None, stop=None, limit=1000):
    params = dict(symbol=symbol, interval='5m', limit=limit)
    if start is not None:
        params['startTime'] = start
    if stop is not None:
        params['endTime'] = stop - 1
    return json.loads(download(API + '?' + urlencode(params)))


def spot_bounds(symbol):
    try:
        first = spot_api(symbol, epoch('2017-01-01'), limit=1)
        last = spot_api(symbol, limit=1)
        return (timestamp(first[0][0]), timestamp(last[-1][0]), 'rest_trading_history') if first and last else (None, None, 'rest_no_trades')
    except HTTPError as error:
        if error.response.status_code == 400 and error.response.json().get('code') == -1121:
            return None, None, 'rest_invalid_symbol'
        raise


def listing(symbol, period):
    prefix = f'data/spot/{period}/klines/{symbol}/5m/{symbol}-5m-'
    args = {'list-type': 2, 'prefix': prefix, 'start-after': prefix + '2024-01'}
    dates = set()
    while True:
        response = ET.fromstring(download(S3 + '?' + urlencode(args)))
        for entry in response.findall('.//{*}Key'):
            match = re.search(r'(\d{4}-\d{2}(?:-\d{2})?)\.zip$', entry.text)
            if match:
                dates.add(match[1])
        token = response.findtext('{*}NextContinuationToken')
        if not token:
            return dates
        args.pop('start-after', None)
        args['continuation-token'] = token


def fetch_archive(symbol, period, partition):
    name = f'{symbol}-5m-{partition}.zip'
    path = ROOT / 'archives' / symbol / period / name
    checksum = path.with_suffix('.zip.CHECKSUM')
    url = f'{VISION}/data/spot/{period}/klines/{quote(symbol, safe="")}/5m/{quote(name, safe="")}'
    payload = path.read_bytes() if path.is_file() else download(url)
    signature = checksum.read_bytes() if checksum.is_file() else download(url + '.CHECKSUM')
    if hashlib.sha256(payload).hexdigest() != signature.decode().split()[0]:
        raise ValueError(f'archive SHA-256 mismatch: {url}')
    if not path.is_file():
        write(path, payload)
    if not checksum.is_file():
        write(checksum, signature)
    with ZipFile(io.BytesIO(payload)) as handle:
        if len(handle.namelist()) != 1:
            raise ValueError(f'unexpected ZIP contents: {url}')
        return list(csv.reader(io.TextIOWrapper(handle.open(handle.namelist()[0]), encoding='utf-8-sig')))


def validate(rows, start, stop):
    accepted = {}
    duplicates = set()
    bad = 0
    for row in rows:
        if row and str(row[0]).lower() in ('open_time', 'opentime'):
            continue
        try:
            stamp, close_stamp = timestamp(row[0]), timestamp(row[6])
            if not start <= stamp < stop:
                continue
            o, h, l, c, v = map(float, row[1:6])
            quote_vol, trades, buy, buy_quote = float(row[7]), int(row[8]), float(row[9]), float(row[10])
            if (stamp % BAR or close_stamp != stamp + BAR - 1
                    or not all(map(math.isfinite, (o,h,l,c,v,quote_vol,buy,buy_quote)))
                    or not (0 < l <= min(o,c) <= max(o,c) <= h)
                    or not (0 <= buy <= v + 1e-8 and 0 <= buy_quote <= quote_vol + 1e-8 and trades >= 0)):
                raise ValueError('invalid OHLCV or clock')
        except (ValueError, TypeError, IndexError, OverflowError):
            bad += 1
            continue
        if stamp in accepted:
            duplicates.add(stamp)
        accepted[stamp] = [stamp,o,h,l,c,v,close_stamp,quote_vol,trades,buy,buy_quote]
    for stamp in duplicates:
        accepted.pop(stamp)
    return accepted, bad + len(duplicates)


def fetch_task(task, *, sample=False):
    symbol, month, members, monthly, daily, bounds = task
    first, last, api_status = bounds
    dates = [d for _, d in members]
    start, stop = epoch(min(dates)), epoch(max(dates)) + 86_400_000
    values, errors = {}, []
    origins = {}

    def merge(rows, name, low, high):
        found, invalid = validate(rows, low, high)
        if invalid:
            errors.append(f'{name}: {invalid} invalid or duplicate rows')
        for key, row in found.items():
            if symbol == 'SUSDT' and key < epoch('2025-01-16') + 8 * 3_600_000:
                continue
            if symbol == 'FTMUSDT' and key >= epoch('2025-01-13') + 3 * 3_600_000:
                continue
            if symbol == 'LITUSDT':
                continue  # Historical Binance spot LIT was Litentry; CMC50 LIT is Lighter.
            if key not in values:
                values[key] = row
                origins[key] = name
        return found

    def archive(period, partition, low, high):
        try:
            merge(fetch_archive(symbol, period, partition), period, low, high)
        except (HTTPError, ValueError, OSError) as error:
            errors.append(f'{period}:{partition}: {error}')

    if month in monthly:
        archive('monthly', month, start, stop)
    for day in dates:
        begin = epoch(day)
        end = begin + 86_400_000
        slots = range(begin,end,BAR)
        if day in daily and any(t not in values for t in slots):
            archive('daily', day, begin, end)
        rest_eligible = ((first is not None and first < end and last >= begin)
                         or (api_status == 'archive_only' and (month in monthly or day in daily)))
        if any(t not in values for t in slots) and rest_eligible and symbol != 'LITUSDT':
            try:
                rows = spot_api(symbol, begin, end, 288)
                write(ROOT / 'rest' / symbol / f'{day}.json', json.dumps(rows).encode())
                merge(rows, 'rest', begin, end)
            except (HTTPError, ValueError, OSError) as error:
                errors.append(f'REST:{day}: {error}')
    reports, accepted = [], []
    for perp, day in members:
        begin = epoch(day)
        stamps = list(range(begin,begin+86_400_000,BAR))
        missing = [pd.Timestamp(t,unit='ms',tz='UTC').strftime('%H:%M') for t in stamps if t not in values]
        accepted.extend(values[t] for t in stamps if t in values)
        reasons = ('complete' if not missing else 'rest_or_archive_gap' if len(missing)<288
                   else 'different_historical_asset' if symbol == 'LITUSDT'
                   else 'outside_observed_spot_lifetime' if first is not None and (begin+86_400_000 <= first or begin > last)
                   else 'no_verified_spot_market' if api_status in ('rest_no_trades','rest_invalid_symbol') and not (monthly or daily)
                   else 'unavailable')
        reports.append(dict(binance_symbol=perp, spot_symbol=symbol, date=day,
                            expected_slots=288, verified_slots=288-len(missing), missing_slots=len(missing),
                            rest_slots=sum(origins.get(t)=='rest' for t in stamps), status=reasons,
                            missing_utc_times='|'.join(missing), errors='; '.join(errors)))
    target = (ROOT / 'samples' / f'{symbol}-{month}.parquet' if sample
              else ROOT / 'klines' / symbol / f'{month}.parquet')
    if accepted:
        target.parent.mkdir(parents=True,exist_ok=True)
        temp = target.with_suffix('.parquet.tmp')
        pd.DataFrame(accepted,columns=COLUMNS).drop_duplicates('open_time_ms').sort_values('open_time_ms').to_parquet(temp,index=False)
        temp.replace(target)
    return reports


def summarize(rows, name):
    f = pd.DataFrame(rows)
    f.to_csv(AUDIT / f'{name}_coverage.csv',index=False)
    f[f.missing_slots.gt(0)].to_csv(AUDIT / f'{name}_remaining_gaps.csv',index=False)
    print(name,len(f),f.verified_slots.sum(),f.expected_slots.sum(),f.status.value_counts().to_dict(),flush=True)
    return f


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['sample','all'])
    parser.add_argument('--resume', action='store_true')
    args=parser.parse_args()
    inventory=pd.read_csv(AUDIT/'archive_coin_days.csv')
    spot=inventory.loc[inventory.source.eq('spot')].copy()
    gap_symbols=sorted(spot.loc[spot.status.eq('no_zip_listed'),'symbol'].unique())
    if args.stage=='all':
        with ThreadPoolExecutor(8) as pool:
            bounds=dict(zip(gap_symbols,pool.map(spot_bounds,gap_symbols)))
        spot['spot_symbol']=spot.symbol
        migration=spot.symbol.eq('FTMUSDT') & spot.date.ge('2025-01-16')
        spot.loc[migration,'spot_symbol']='SUSDT'
        assert not spot[['spot_symbol','date']].duplicated().any()
        bounds['SUSDT']=spot_bounds('SUSDT')
        notes=[dict(binance_symbol=s, candidate=s, first_observed_ms=bounds[s][0],
                    last_observed_ms=bounds[s][1], evidence=bounds[s][2],
                    missing_inventory_days=int((spot.symbol.eq(s)&spot.status.eq('no_zip_listed')).sum()))
               for s in gap_symbols]
        notes.append(dict(binance_symbol='FTMUSDT',candidate='SUSDT',first_observed_ms=bounds['SUSDT'][0],
                          last_observed_ms=bounds['SUSDT'][1],evidence=FTM_NOTICE,
                          mapping_effective_utc='2025-01-16 08:00',missing_inventory_days=int(migration.sum())))
        for note in notes:
            if note['binance_symbol'] == note['candidate'] == 'LITUSDT':
                note['evidence'] = 'Legacy Litentry, separate from CMC 39125 Lighter. https://www.binance.com/en/support/announcement/detail/2a9feaa556f74dcdaa2192366f0e247c'
        pd.DataFrame(notes).to_csv(AUDIT/'spot_historical_mapping.csv',index=False)
        print('historical mapping checked',len(notes),flush=True)
    sample=summarize(fetch_task(('BTCUSDT','2024-01',
        [('BTCUSDT', d.strftime('%Y-%m-%d')) for d in pd.date_range('2024-01-01','2024-01-31')],
        {'2024-01'},set(),(None,None,'sample')), sample=True),'spot_sample')
    external=spot_api('BTCUSDT',epoch('2024-01-01'),limit=1)
    sample_path=ROOT/'samples/BTCUSDT-2024-01.parquet'
    probe,_=validate(external,epoch('2024-01-01'),epoch('2024-01-02'))
    assert sample.missing_slots.sum()==0 and not sample.errors.str.len().any()
    assert pd.read_parquet(sample_path).iloc[0].tolist()==next(iter(probe.values()))
    if args.stage=='sample':
        return
    spot['month']=spot.date.str[:7]
    symbols=sorted(spot.spot_symbol.unique())
    # Re-list daily objects only for months with no usable monthly object.
    listing_tasks=[(s,'daily') for s in symbols]
    with ThreadPoolExecutor(24) as pool:
        daily=dict(zip(symbols,pool.map(lambda task:listing(*task),listing_tasks)))
    monthly={s:set(g.loc[g.status.eq('monthly_zip'),'month']) for s,g in spot.groupby('symbol')}
    monthly['SUSDT']=listing('SUSDT','monthly')
    tasks=[(s,m,list(g[['symbol','date']].itertuples(index=False,name=None)),monthly.get(s,set()),
            daily[s],bounds.get(s,(None,None,'archive_only'))) for (s,m),g in spot.groupby(['spot_symbol','month'])]
    rows=[]
    if args.resume:
        prior = pd.read_csv(AUDIT / 'spot_cmc50_coverage.csv', keep_default_na=False)
        prior['month'] = prior.date.str[:7]
        retry = prior.status.isin(['rest_or_archive_gap', 'unavailable']) | prior.errors.ne('')
        retry |= prior.binance_symbol.eq('LITUSDT') | (prior.binance_symbol.eq('FTMUSDT') & prior.month.eq('2025-01'))
        keys = set(prior.loc[retry, ['binance_symbol', 'month']].itertuples(index=False, name=None))
        tasks = [t for t in tasks if any((perp,t[1]) in keys for perp,_ in t[2])]
        prior = prior.loc[[ (s,m) not in keys for s,m in zip(prior.binance_symbol,prior.month) ]]
        rows = prior.drop(columns='month').to_dict('records')
    with ThreadPoolExecutor(20) as pool:
        for index,result in enumerate(pool.map(fetch_task,tasks),1):
            rows.extend(result)
            if index%100==0 or index==len(tasks):
                print(f'{index}/{len(tasks)} partitions',flush=True)
    full=summarize(rows,'spot_cmc50')
    assert len(full)==len(spot) and not full[['binance_symbol','date']].duplicated().any()
    for key in ('binance_symbol','month'):
        full['month']=full.date.str[:7]
        table=full.groupby(key)[['expected_slots','verified_slots','missing_slots','rest_slots']].sum()
        table['coverage_pct']=100*table.verified_slots/table.expected_slots
        table.to_csv(AUDIT/f'spot_cmc50_by_{key}.csv')


if __name__=='__main__':
    main()
