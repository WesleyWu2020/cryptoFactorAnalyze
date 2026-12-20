"""Download and verify Binance USD-M OI for the audited historical CMC50."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path('data/crypto_quant_oi_cmc50')
AUDIT = Path('outputs/cmc50_source_audit')
BASE = 'https://data.binance.vision/data/futures/um/daily/metrics'
LOCAL = threading.local()
FIELDS = ['create_time', 'symbol', 'sum_open_interest', 'sum_open_interest_value']


def download(url):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
        retry = Retry(total=3, backoff_factor=.4, status_forcelist=[429, 500, 502, 503, 504])
        LOCAL.session.mount('https://', HTTPAdapter(max_retries=retry))
    response = LOCAL.session.get(url, timeout=(8, 18))
    response.raise_for_status()
    return response.content


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(data)
    os.replace(temp, path)


def parse(payload, symbol, day):
    midnight = datetime.fromisoformat(day)
    slots = {}
    invalid = 0
    duplicate = set()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError('expected one CSV in archive')
        lines = csv.DictReader(io.TextIOWrapper(archive.open(names[0]), encoding='utf-8-sig'))
        if not set(FIELDS).issubset(lines.fieldnames or ()):
            raise ValueError('missing OI fields')
        for row in lines:
            try:
                stamp = datetime.fromisoformat(row['create_time'])
                seconds = (stamp - midnight).total_seconds()
                slot = int(seconds // 300)
                values = [float(row[key]) for key in FIELDS[2:]]
                if (row['symbol'] != symbol or not 0 <= slot < 288
                        or not all(math.isfinite(value) and value >= 0 for value in values)):
                    raise ValueError('invalid observation')
            except (TypeError, ValueError, OverflowError):
                invalid += 1
                continue
            if slot in slots:
                duplicate.add(slot)
            slots[slot] = [stamp.isoformat(sep=' '), symbol, *values]
    verified = sorted(set(slots) - duplicate)
    missing = sorted(set(range(288)) - set(verified))
    return [slots[slot] for slot in verified], missing, invalid, len(duplicate)


def fetch(task):
    symbol, day = task
    stem = f'{symbol}-metrics-{day}.zip'
    url = f'{BASE}/{quote(symbol, safe="")}/{quote(stem, safe="")}'
    raw = ROOT / 'archives' / symbol / stem
    checksum = raw.with_suffix('.zip.CHECKSUM')
    receipt = ROOT / 'receipts' / symbol / f'{day}.json'
    path = ROOT / 'daily' / symbol / f'{day}.csv'
    result = dict(symbol=symbol, date=day, expected_slots=288, verified_slots=0,
                  missing_slots=288, invalid_rows=0, duplicate_slots=0, error='')
    try:
        if receipt.is_file() and path.is_file():
            saved = json.loads(receipt.read_text())
            if (saved['csv_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
                    and saved['zip_sha256'] == hashlib.sha256(raw.read_bytes()).hexdigest()):
                return saved
        payload = raw.read_bytes() if raw.is_file() else download(url)
        check = checksum.read_bytes() if checksum.is_file() else download(url + '.CHECKSUM')
        digest = hashlib.sha256(payload).hexdigest()
        if digest != check.decode().split()[0]:
            raise ValueError('official checksum mismatch')
        values, missing, invalid, duplicates = parse(payload, symbol, day)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        writer.writerows(values)
        content = output.getvalue().encode()
        write(raw, payload)
        write(checksum, check)
        write(path, content)
        result.update(verified_slots=len(values), missing_slots=len(missing),
                      missing_utc_times='|'.join(
                          (datetime.fromisoformat(day) + timedelta(minutes=5 * slot)).strftime('%H:%M')
                          for slot in missing),
                      invalid_rows=invalid, duplicate_slots=duplicates, source=url,
                      zip_sha256=digest, csv_sha256=hashlib.sha256(content).hexdigest(),
                      status='verified' if not (missing or invalid or duplicates) else 'archive_quality_gap')
        write(receipt, json.dumps(result, ensure_ascii=False).encode())
    except Exception as exc:
        result.update(status='download_or_integrity_error', error=f'{type(exc).__name__}: {exc}')
    return result


def run(tasks, workers, prefix):
    with ThreadPoolExecutor(workers) as pool:
        results = []
        for index, result in enumerate(pool.map(fetch, tasks), 1):
            results.append(result)
            if index % 1000 == 0 or index == len(tasks):
                print(f'{prefix}: {index}/{len(tasks)}', flush=True)
                pd.DataFrame(results).to_csv(AUDIT / f'{prefix}_coverage.csv', index=False)
    frame = pd.DataFrame(results)
    gaps = frame.loc[frame.status.ne('verified')]
    gaps.to_csv(AUDIT / f'{prefix}_gaps.csv', index=False)
    summary = dict(days=len(frame), verified_days=int(frame.status.eq('verified').sum()),
                   slots=int(frame.verified_slots.sum()), expected=int(frame.expected_slots.sum()),
                   statuses=frame.status.value_counts().to_dict())
    print(summary, flush=True)
    return frame


def finalize():
    """Fill recent residual slots from REST and reconcile the full denominator."""
    frame = pd.read_csv(AUDIT / 'oi_cmc50_coverage.csv', keep_default_na=False)
    inventory = pd.read_csv(AUDIT / 'archive_coin_days.csv')
    expected = inventory.loc[inventory.source.eq('oi'), ['symbol', 'date']]
    pd.testing.assert_frame_equal(
        expected.sort_values(['symbol', 'date']).reset_index(drop=True),
        frame[['symbol', 'date']].sort_values(['symbol', 'date']).reset_index(drop=True),
    )
    frame['rest_slots'] = 0
    frame['rest_status'] = 'not_needed'
    frame['rest_error'] = ''
    cutoff = datetime.now(timezone.utc).date() - timedelta(days=29)
    for idx, row in frame.loc[frame.missing_slots.gt(0)].iterrows():
        day = datetime.fromisoformat(row.date).replace(tzinfo=timezone.utc)
        if day.date() < cutoff:
            frame.loc[idx, 'rest_status'] = 'outside_rest_window'
            continue
        endpoint = 'https://fapi.binance.com/futures/data/openInterestHist'
        params = dict(symbol=row.symbol, period='5m', limit=288,
                      startTime=int(day.timestamp() * 1000),
                      endTime=int((day + timedelta(days=1)).timestamp() * 1000) - 1)
        try:
            request = requests.Request('GET', endpoint, params=params).prepare()
            payload = download(request.url)
            observations = json.loads(payload)
            if not isinstance(observations, list):
                raise ValueError('unexpected REST response')
            missing = set(row.get('missing_utc_times', '').split('|'))
            if row.verified_slots == 0:
                missing = {(day + timedelta(minutes=5 * slot)).strftime('%H:%M')
                           for slot in range(288)}
            found = {}
            duplicate = set()
            for item in observations:
                stamp = datetime.fromtimestamp(item['timestamp'] / 1000, timezone.utc)
                slot = stamp.replace(minute=stamp.minute // 5 * 5).strftime('%H:%M')
                values = [float(item[key]) for key in ('sumOpenInterest', 'sumOpenInterestValue')]
                if (stamp.date() == day.date() and slot in missing and item['symbol'] == row.symbol
                        and all(math.isfinite(value) and value >= 0 for value in values)):
                    if slot in found:
                        duplicate.add(slot)
                    found[slot] = [stamp.replace(tzinfo=None).isoformat(sep=' '), row.symbol, *values]
            good = sorted(set(found) - duplicate)
            write(ROOT / 'rest' / row.symbol / f'{row.date}.json', payload)
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(FIELDS)
            writer.writerows(found[slot] for slot in good)
            write(ROOT / 'rest' / row.symbol / f'{row.date}.csv', output.getvalue().encode())
            frame.loc[idx, 'rest_slots'] = len(good)
            frame.loc[idx, 'missing_utc_times'] = '|'.join(sorted(missing - set(good)))
            frame.loc[idx, 'rest_status'] = 'filled' if len(good) == len(missing) else 'rest_incomplete'
        except Exception as exc:
            frame.loc[idx, 'rest_status'] = 'rest_error'
            frame.loc[idx, 'rest_error'] = f'{type(exc).__name__}: {exc}'
    frame['available_slots'] = frame.verified_slots + frame.rest_slots
    frame['remaining_slots'] = frame.expected_slots - frame.available_slots
    assert frame.remaining_slots.between(0, 288).all()
    frame.to_csv(AUDIT / 'oi_cmc50_final_coverage.csv', index=False)
    gaps = frame.loc[frame.remaining_slots.gt(0) | frame.status.eq('download_or_integrity_error')
                     & frame.rest_status.ne('filled')]
    gaps.to_csv(AUDIT / 'oi_cmc50_remaining_gaps.csv', index=False)
    frame['month'] = frame.date.str[:7]
    summary = frame.groupby('month').agg(
        coin_days=('date', 'size'), expected_slots=('expected_slots', 'sum'),
        available_slots=('available_slots', 'sum'), remaining_slots=('remaining_slots', 'sum'))
    summary['coverage_pct'] = 100 * summary.available_slots / summary.expected_slots
    summary.to_csv(AUDIT / 'oi_cmc50_monthly_coverage.csv')
    print(summary.sum(numeric_only=True).drop('coverage_pct').to_dict(), flush=True)
    print(frame.rest_status.value_counts().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['sample', 'all', 'finalize'])
    parser.add_argument('--workers', type=int, default=48)
    args = parser.parse_args()
    if args.stage == 'finalize':
        finalize()
        return
    sample = [('BTCUSDT', d.strftime('%Y-%m-%d')) for d in pd.date_range('2024-01-01', '2024-01-31')]
    frame = run(sample, min(args.workers, 12), 'oi_sample')
    if not frame.status.eq('verified').all():
        raise SystemExit('Sample failed validation')
    if args.stage == 'all':
        inventory = pd.read_csv(AUDIT / 'archive_coin_days.csv')
        oi = inventory.loc[inventory.source.eq('oi'), ['symbol', 'date']].sort_values(['date', 'symbol'])
        assert not oi.duplicated().any()
        run(list(oi.itertuples(index=False, name=None)), args.workers, 'oi_cmc50')


if __name__ == '__main__':
    main()
