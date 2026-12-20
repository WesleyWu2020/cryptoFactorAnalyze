"""Backfill and independently verify the audited CMC100 five-minute gaps."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from data.crypto_quant import intraday as bars

ROOT = Path('outputs/cmc100_expansion')
STORE = Path('data/crypto_quant_cmc100.h5')
OUTPUT = Path('data/crypto_quant_5m_cmc100')


def main():
    queue = pd.read_csv(ROOT / 'priority_5m_partitions.csv').sort_values('priority')
    gaps = pd.read_csv(ROOT / 'coverage_gaps.csv', parse_dates=['date'])
    gaps = gaps.loc[gaps.five_min_missing_bars.gt(0)].copy()
    gaps['partition'] = gaps.date.dt.strftime('%Y-%m')
    days = dict(tuple(gaps.groupby(['symbol', 'partition'])))
    plans = {(p.symbol, p.month): p for p in bars._load_plan(STORE, end=gaps.date.max())}
    sample = plans['APEUSDT', '2024-03']
    sample_path, sample_meta = bars._paths(OUTPUT, sample)
    import json
    assert json.loads(sample_meta.read_text())['validation']['ok']
    assert bars.validate_partition(pd.read_parquet(sample_path), sample.daily)['ok']
    source = bars.ArchiveClient(OUTPUT / 'archives')
    source_hash = bars._sha256(STORE)
    original = Path('data/crypto_quant.h5')
    original_hash = bars._sha256(original)

    def process(row):
        key = (row.symbol, row.partition)
        plan = plans.get(key) if row.action == 'backfill_5m' else None
        report = dict(priority=row.priority, symbol=row.symbol, partition=row.partition,
                      action=row.action, rows=0, accepted=False, daily_mismatch_days=0,
                      source_conflict_days=0, error='')
        counts = {}
        excluded = {}
        result = None
        failure = None
        if plan is not None:
            try:
                metadata = bars._process(plan, OUTPUT, source)
                path, _ = bars._paths(OUTPUT, plan)
                if bars._sha256(path) != metadata['parquet_sha256']:
                    raise ValueError('Parquet checksum mismatch')
                frame = pd.read_parquet(path)
                frame = frame.loc[frame.date.ge(plan.start) & frame.close_time.lt(plan.end)]
                quality = bars.validate_partition(frame, plan.daily)
                result = {**metadata, 'validation': quality}
                report.update(rows=quality['rows'], accepted=bars._accepted(result),
                              daily_mismatch_days=len(quality['daily_mismatch_days']),
                              source_conflict_days=len(metadata['source_conflicts']))
                counts = frame.date.groupby(frame.date.dt.normalize()).nunique().to_dict()
                for field in ('missing_days', 'gap_days', 'bad_timestamp_days', 'invalid_value_days',
                              'daily_mismatch_days'):
                    for day in quality.get(field, []):
                        excluded.setdefault(pd.Timestamp(day), []).append(field)
                for conflict in metadata['source_conflicts']:
                    excluded.setdefault(pd.Timestamp(conflict['date']), []).append('source_conflict')
                if quality['duplicate_keys']:
                    report['accepted'] = False
                    for day in frame.loc[frame.date.duplicated(keep=False), 'date'].dt.normalize().unique():
                        excluded.setdefault(pd.Timestamp(day), []).append('duplicate_keys')
            except Exception as exc:
                report['error'] = f'{type(exc).__name__}: {exc}'
                failure = dict(symbol=row.symbol, month=row.partition, error=report['error'])
        remaining = []
        reference_days = set(plan.daily.date) if plan is not None else set()
        for day, group in days[key].groupby('date'):
            missing = max(0, 288 - counts.get(day, 0))
            reasons = excluded.get(day, []).copy()
            if day not in reference_days:
                reasons.append('no_daily_reference')
            elif failure:
                reasons.append('fetch_or_validation_error')
            elif missing:
                reasons.append('missing_5m_bars')
            if reasons:
                remaining.append(dict(priority=row.priority, symbol=row.symbol, partition=row.partition,
                                      date=day.date(), windows='|'.join(sorted(set(group.window))),
                                      missing_5m_bars=missing, reason='|'.join(reasons)))
        report['remaining_gap_days'] = len(remaining)
        return report, remaining, plan, result, failure

    reports, remaining, attempted, results, failures = [], [], [], [], []
    with bars.single_writer_lock(OUTPUT / '.lock'), ThreadPoolExecutor(max_workers=12) as pool:
        for report, gaps_left, plan, result, failure in pool.map(process, queue.itertuples(index=False)):
            reports.append(report)
            remaining.extend(gaps_left)
            if plan is not None:
                attempted.append(plan)
            if result is not None:
                results.append(result)
            if failure is not None:
                failures.append(failure)
            if len(reports) == 1 or len(reports) % 25 == 0 or len(reports) == len(queue):
                print(f'{len(reports)}/{len(queue)} partitions checked; {len(failures)} exceptions', flush=True)
                pd.DataFrame(reports).to_csv(ROOT / 'backfill_5m_results.csv', index=False)
        summary = bars._summary(attempted, results, failures, STORE, source_hash)
        summary.update(universe='historical_cmc100', scope='priority_gap_partitions',
                       failed_partitions=len(failures),
                       queue_partitions=len(queue), remaining_gap_days=len(remaining),
                       original_cmc50_store_unchanged=(bars._sha256(original) == original_hash))
        summary['ok'] = summary['ok'] and not remaining and summary['source_store_unchanged'] and summary['original_cmc50_store_unchanged']
        for filename in ('manifest.json', 'validation.json'):
            bars._write_json(OUTPUT / filename, summary)
        bars._write_json(OUTPUT / 'quality_exclusions.json', summary['quality_exclusions'])
        pd.DataFrame(remaining, columns=['priority', 'symbol', 'partition', 'date', 'windows',
                                         'missing_5m_bars', 'reason']).to_csv(
            ROOT / 'remaining_5m_gaps.csv', index=False)
        print({key: summary[key] for key in ('rows', 'saved_partitions', 'failed_partitions',
              'daily_mismatch_days', 'remaining_gap_days', 'original_cmc50_store_unchanged')}, flush=True)


if __name__ == '__main__':
    main()
