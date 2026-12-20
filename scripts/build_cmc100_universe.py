"""Build and verify the separate CMC100 research store using local inputs."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from data.crypto_quant.intraday import plan_partitions
from data.crypto_quant.universe import HISTORICAL_CONTRACT_END_DATES, build_monthly_universe

SOURCE = Path('data/crypto_quant.h5')
TARGET = Path('data/crypto_quant_cmc100.h5')
AUDIT = Path('outputs/cmc100_expansion')
RAW_TABLES = ('cmc100_constituents', 'cmc100_daily', 'futures_contracts',
              'klines_daily', 'funding_events')


def build(constituents, contracts, daily, start, end):
    perpetual = contracts.loc[
        contracts.quote_asset.eq('USDT') & contracts.contract_type.eq('PERPETUAL')
    ]
    return build_monthly_universe(
        constituents, perpetual, daily, start, end, top_n=100,
        contract_end_dates=HISTORICAL_CONTRACT_END_DATES, allow_smaller=True,
    ).rename(columns={'weight': 'cmc_weight'})


def verify(expanded, baseline, eligibility):
    keys = ['decision_date', 'cmc_id', 'binance_symbol']
    assert not expanded.duplicated(['decision_date', 'cmc_id']).any()
    assert not expanded.duplicated(['decision_date', 'binance_symbol']).any()
    result = []
    expected = eligibility.loc[eligibility.status.isin(['baseline', 'added']), keys]
    pd.testing.assert_frame_equal(
        expanded[keys].sort_values(keys).reset_index(drop=True),
        expected[keys].sort_values(keys).reset_index(drop=True),
        check_dtype=False,
    )
    for decision, basket in expanded.groupby('decision_date'):
        original = baseline.loc[baseline.decision_date.eq(decision)].sort_values('market_cap_rank')
        assert len(original) == 50 and 50 <= len(basket) <= 100
        assert basket.market_cap_rank.tolist() == list(range(1, len(basket) + 1))
        assert basket.effective_date.eq(decision + pd.Timedelta(days=1)).all()
        assert basket.effective_end_date.dropna().ge(decision + pd.Timedelta(days=1)).all()
        ranked = basket.head(50).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            ranked[original.columns], original.reset_index(drop=True),
            check_dtype=False,
        )
        result.append(dict(decision_date=decision, effective_date=basket.effective_date.iloc[0],
                           cmc50=len(original), cmc100=len(basket), added=len(basket)-len(original),
                           original_top50_exact=True))
    assert len(result) == baseline.decision_date.nunique()
    return pd.DataFrame(result)


def priority_partitions(expanded, daily):
    gaps = pd.read_csv(AUDIT / 'coverage_gaps.csv', parse_dates=['date'])
    gaps = gaps.loc[gaps.five_min_missing_bars.gt(0)].copy()
    gaps['partition'] = gaps.date.dt.strftime('%Y-%m')
    gaps['membership_gap'] = gaps.window.eq('membership')
    gaps = gaps.groupby(['symbol', 'partition', 'date'], as_index=False).agg(
        membership_gap=('membership_gap', 'max'), missing_bars=('five_min_missing_bars', 'max'),
        local_partition_missing=('five_min_missing_partition', 'max'),
        daily_missing=('daily_missing', 'max'),
    )
    plans = {
        (part.symbol, part.month): part
        for part in plan_partitions(expanded, daily, start=gaps.date.min(), end=gaps.date.max())
    }
    rows = []
    for (symbol, partition), group in gaps.groupby(['symbol', 'partition']):
        plan = plans.get((symbol, partition))
        has_reference = set(plan.daily.date) if plan else set()
        downloadable = group.date.isin(has_reference)
        member = group.membership_gap
        rows.append(dict(
            symbol=symbol, partition=partition, membership_gap_days=int(member.sum()),
            downloadable_membership_days=int((downloadable & member).sum()),
            warmup_or_settlement_only_gap_days=int((~member).sum()),
            no_daily_reference_days=int((~downloadable).sum()),
            missing_bars=int(group.missing_bars.sum()),
            local_partition_missing=bool(group.local_partition_missing.any()),
            first_gap=group.date.min(), last_gap=group.date.max(),
            action=('backfill_5m' if downloadable.any() else 'review_daily_reference'),
        ))
    result = pd.DataFrame(rows).sort_values(
        ['downloadable_membership_days', 'membership_gap_days', 'missing_bars', 'partition', 'symbol'],
        ascending=[False, False, False, True, True],
    )
    result.insert(0, 'priority', range(1, len(result) + 1))
    assert not result.duplicated(['symbol', 'partition']).any()
    return result


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    before = digest(SOURCE)
    with pd.HDFStore(SOURCE, 'r') as store:
        tables = {key: store[key] for key in RAW_TABLES}
        baseline = store['universe_monthly']
    constituents, contracts, daily = (
        tables[key] for key in ('cmc100_constituents', 'futures_contracts', 'klines_daily')
    )
    start, end = baseline.decision_date.min().date(), constituents.date.max().date()
    expanded = build(constituents, contracts, daily, start, end)
    eligibility = pd.read_csv(AUDIT / 'eligibility_monthly.csv', parse_dates=['decision_date'])
    verification = verify(expanded, baseline, eligibility)
    for cutoff in sorted(expanded.decision_date.unique()):
        truncated = build(constituents.loc[constituents.date.le(cutoff)], contracts,
                          daily.loc[daily.date.le(cutoff)], start, pd.Timestamp(cutoff).date())
        columns = expanded.columns.drop('effective_end_date').tolist()
        pd.testing.assert_frame_equal(
            expanded.loc[expanded.decision_date.le(cutoff), columns].reset_index(drop=True),
            truncated[columns],
        )
    partitions = priority_partitions(expanded, daily)
    with TemporaryDirectory(dir=TARGET.parent) as temporary:
        staged = Path(temporary) / TARGET.name
        with pd.HDFStore(staged, 'w', complevel=5, complib='zlib') as store:
            for key, table in tables.items():
                store.put(key, table, format='table')
            store.put('universe_monthly', expanded, format='table')
            store.get_storer('universe_monthly').attrs.universe = 'historical_cmc100'
            store.get_storer('universe_monthly').attrs.source_sha256 = before
        with pd.HDFStore(staged, 'r') as store:
            pd.testing.assert_frame_equal(store['universe_monthly'], expanded)
            assert set(store.keys()) == {f'/{key}' for key in (*RAW_TABLES, 'universe_monthly')}
        assert before == digest(SOURCE), 'Source store changed during build'
        staged.replace(TARGET)
    verification.to_csv(AUDIT / 'universe_verification.csv', index=False)
    expanded.to_csv(AUDIT / 'universe_monthly_cmc100.csv', index=False)
    partitions.to_csv(AUDIT / 'priority_5m_partitions.csv', index=False)
    summary = dict(months=len(verification), members=len(expanded), source_sha256=before,
                   partition_count=len(partitions), cutoff_checks=len(verification),
                   original_top50_exact=True, source_unchanged=True)
    (AUDIT / 'universe_verification.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print(partitions.head(12).to_string(index=False))


if __name__ == '__main__':
    main()
