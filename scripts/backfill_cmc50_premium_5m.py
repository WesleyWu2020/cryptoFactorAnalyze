"""Backfill Binance USD-M Premium Index candles for historical CMC50 members."""
import argparse
import csv
import hashlib
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlencode
from zipfile import ZipFile

import pandas as pd
from requests import RequestException

from scripts.backfill_cmc50_oi import download, write
from scripts.backfill_cmc50_spot_5m import epoch, timestamp

AUDIT = Path('outputs/cmc50_source_audit')
ROOT = Path('data/crypto_quant_premium_5m_cmc50')
VISION = 'https://data.binance.vision/data/futures/um'
API = 'https://fapi.binance.com/fapi/v1/premiumIndexKlines'
BAR = 300_000
DAY = 288 * BAR
COLUMNS = ['open_time_ms', 'open', 'high', 'low', 'close', 'close_time_ms', 'source']


def archive(symbol, period, partition):
    name = f'{symbol}-5m-{partition}.zip'
    path = ROOT / 'archives' / symbol / period / name
    checksum = path.with_suffix('.zip.CHECKSUM')
    url = f'{VISION}/{period}/premiumIndexKlines/{quote(symbol, safe="")}/5m/{quote(name, safe="")}'
    body = path.read_bytes() if path.is_file() else download(url)
    signature = checksum.read_bytes() if checksum.is_file() else download(url + '.CHECKSUM')
    if hashlib.sha256(body).hexdigest() != signature.decode().split()[0]:
        raise ValueError(f'SHA-256 mismatch: {url}')
    with ZipFile(io.BytesIO(body)) as zipped:
        names = zipped.namelist()
        if len(names) != 1:
            raise ValueError(f'expected one CSV: {url}')
        rows = list(csv.reader(io.TextIOWrapper(zipped.open(names[0]), encoding='utf-8-sig')))
    if not path.is_file():
        write(path, body)
    if not checksum.is_file():
        write(checksum, signature)
    return rows


def rest(symbol, date, limit=288):
    start = epoch(date)
    params = dict(symbol=symbol, interval='5m', startTime=start, endTime=start + DAY - 1, limit=limit)
    raw = download(API + '?' + urlencode(params))
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError('unexpected Premium Index REST response')
    return rows, raw


def validate(rows, start, end, source):
    values, duplicates, invalid = {}, set(), 0
    for row in rows:
        if row and str(row[0]).lower() in ('open_time', 'opentime'):
            continue
        try:
            t, close_time = timestamp(row[0]), timestamp(row[6])
            if not start <= t < end:
                continue
            o, h, l, c = map(float, row[1:5])
            if (t % BAR or close_time != t + BAR - 1 or not all(map(math.isfinite, (o,h,l,c)))
                    or not l <= min(o,c) <= max(o,c) <= h):
                raise ValueError('invalid candle')
        except (ValueError, TypeError, IndexError, OverflowError):
            invalid += 1
            continue
        if t in values:
            duplicates.add(t)
        values[t] = [t,o,h,l,c,close_time,source]
    for t in duplicates:
        values.pop(t)
    return values, invalid + len(duplicates)


def process(task, *, sample=False):
    symbol, month, schedule = task
    start, end = epoch(schedule[0][0]), epoch(schedule[-1][0]) + DAY
    values = {}
    month_error = ''
    if any(state == 'monthly_zip' for _, state in schedule):
        try:
            values, invalid = validate(archive(symbol,'monthly',month), start,end,'monthly')
            if invalid:
                month_error = f'monthly_invalid_or_duplicates={invalid}'
        except (RequestException, ValueError, OSError) as error:
            month_error = str(error)
    reports, output = [], []
    for day, inventory in schedule:
        begin = epoch(day)
        slots = list(range(begin,begin+DAY,BAR))
        errors = [month_error] if month_error else []
        archive_status = 'monthly_complete'
        if any(t not in values for t in slots):
            try:
                daily_values, invalid = validate(archive(symbol,'daily',day),begin,begin+DAY,'daily')
                values.update({t: row for t,row in daily_values.items() if t not in values})
                archive_status = 'daily_read'
                if invalid:
                    errors.append(f'daily_invalid_or_duplicates={invalid}')
            except (RequestException, ValueError, OSError) as error:
                code = error.response.status_code if isinstance(error,RequestException) and error.response is not None else ''
                archive_status = f'daily_http_{code}' if code else 'daily_error'
                if code != 404:
                    errors.append(str(error))
        archive_slots = sum(t in values for t in slots)
        rest_status = 'not_needed'
        if archive_slots < 288 and not sample:
            try:
                rows, raw = rest(symbol,day)
                write(ROOT / 'rest' / symbol / f'{day}.json',raw)
                items, invalid = validate(rows,begin,begin+DAY,'rest')
                values.update({t: row for t,row in items.items() if t not in values})
                rest_status = 'read'
                if invalid:
                    errors.append(f'rest_invalid_or_duplicates={invalid}')
            except (RequestException, ValueError, OSError) as error:
                rest_status = 'error'
                errors.append(str(error))
        retained = [values[t] for t in slots if t in values]
        output.extend(retained)
        missing = [pd.Timestamp(t,unit='ms',tz='UTC').strftime('%H:%M') for t in slots if t not in values]
        reports.append(dict(symbol=symbol,date=day,inventory=inventory,expected_slots=288,
                            archive_slots=archive_slots,rest_slots=len(retained)-archive_slots,
                            verified_slots=len(retained),missing_slots=len(missing),
                            missing_utc_times='|'.join(missing),archive_status=archive_status,
                            rest_status=rest_status,errors='; '.join(errors)))
    target = (ROOT/'samples'/f'{symbol}-{month}.parquet' if sample
              else ROOT/'klines'/symbol/f'{month}.parquet')
    if output:
        target.parent.mkdir(parents=True,exist_ok=True)
        temp = target.with_suffix('.parquet.tmp')
        pd.DataFrame(output,columns=COLUMNS).to_parquet(temp,index=False)
        temp.replace(target)
    return reports


def run_sample():
    days = [(day.strftime('%Y-%m-%d'),'monthly_zip') for day in pd.date_range('2024-01-01','2024-01-31')]
    rows = pd.DataFrame(process(('BTCUSDT','2024-01',days),sample=True))
    assert len(rows)==31 and rows.verified_slots.sum()==8928 and not rows.errors.str.len().any()
    external, raw = rest('BTCUSDT','2024-01-01',limit=1)
    write(ROOT/'samples'/'BTCUSDT-2024-01-01-rest.json',raw)
    probe,_ = validate(external,epoch('2024-01-01'),epoch('2024-01-02'),'rest')
    first = pd.read_parquet(ROOT/'samples'/'BTCUSDT-2024-01.parquet').iloc[0,:6].tolist()
    assert first == next(iter(probe.values()))[:6], (first,probe)
    rows.to_csv(AUDIT/'premium_sample_coverage.csv',index=False)
    print('sample verified: 31 days, 8928 candles, first candle matched REST',flush=True)


def run_full():
    inventory = pd.read_csv(AUDIT/'archive_coin_days.csv')
    premium = inventory.loc[inventory.source.eq('premium')].copy()
    assert not premium[['symbol','date']].duplicated().any()
    premium['month'] = premium.date.str[:7]
    tasks = [(symbol,month,list(group[['date','status']].sort_values('date').itertuples(index=False,name=None)))
             for (symbol,month), group in premium.groupby(['symbol','month'])]
    # Recheck known missing objects first, including symbols with non-ASCII names.
    tasks.sort(key=lambda task: not any(state=='no_zip_listed' for _,state in task[2]))
    records = []
    with ThreadPoolExecutor(20) as pool:
        for i, result in enumerate(pool.map(process,tasks),1):
            records.extend(result)
            if i%100==0 or i==len(tasks):
                print(f'{i}/{len(tasks)} partitions',flush=True)
    f = pd.DataFrame(records).sort_values(['symbol','date'])
    assert len(f)==len(premium) and not f[['symbol','date']].duplicated().any()
    f.to_csv(AUDIT/'premium_cmc50_coverage.csv',index=False)
    f[f.missing_slots.gt(0)].to_csv(AUDIT/'premium_cmc50_remaining_gaps.csv',index=False)
    f[f.inventory.eq('no_zip_listed')].to_csv(AUDIT/'premium_known_gap_recheck.csv',index=False)
    f['month'] = f.date.str[:7]
    for key in ('month','symbol'):
        grouped = f.groupby(key)[['expected_slots','archive_slots','rest_slots','verified_slots','missing_slots']].sum()
        grouped['coverage_pct'] = 100*grouped.verified_slots/grouped.expected_slots
        grouped.to_csv(AUDIT/f'premium_cmc50_by_{key}.csv')
    print(f[['expected_slots','archive_slots','rest_slots','verified_slots','missing_slots']].sum().to_dict(),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['sample','all'])
    stage=parser.parse_args().stage
    run_sample()
    if stage=='all':
        run_full()
