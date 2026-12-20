"""Read-only audit of the local CMC100 expansion and research data coverage."""
import argparse
import json
from pathlib import Path

import pandas as pd

from data.crypto_quant.universe import HISTORICAL_CONTRACT_END_DATES, placeholder_kline_mask

DAY = pd.Timedelta(days=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup-days', type=int, default=60)
    parser.add_argument('--settlement-days', type=int, default=4)
    args = parser.parse_args()
    output = Path('outputs/cmc100_expansion')
    output.mkdir(parents=True, exist_ok=True)
    intraday = Path('data/crypto_quant_5m')
    exclusions = pd.DataFrame(json.loads((intraday / 'quality_exclusions.json').read_text()))
    quality = exclusions.groupby('symbol')['date'].apply(lambda x: set(pd.to_datetime(x))).to_dict()
    with pd.HDFStore('data/crypto_quant.h5', 'r') as store:
        cmc, base, mapping, daily, funding = (
            store[key] for key in ('cmc100_constituents', 'universe_monthly', 'futures_contracts',
                                   'klines_daily', 'funding_events')
        )
    daily = daily.loc[~placeholder_kline_mask(daily)]
    cutoff = min(daily.date.max(), funding.funding_time.max().tz_convert(None).normalize() - DAY)
    funding['date'] = funding.funding_time.dt.tz_convert(None).dt.normalize()
    daily_days = daily.groupby('symbol').date.agg(set).to_dict()
    funding_days = funding.groupby('symbol').date.agg(set).to_dict()
    qualifying_marks = funding.mark_price.gt(0)
    bad_marks = funding.loc[~qualifying_marks].groupby('symbol').date.agg(set).to_dict()
    dates = sorted(base.decision_date.unique())
    monthly, detail, eligibility = [], [], []
    bar_cache = {}
    for index, decision in enumerate(dates):
        decision = pd.Timestamp(decision)
        month = str(decision.to_period('M'))
        snapshot = cmc.loc[cmc.date.eq(decision)].sort_values(
            ['weight', 'cmc_id'], ascending=[False, True]).copy()
        assert snapshot.cmc_id.is_unique and len(snapshot) <= 100
        snapshot['cmc_weight_rank'] = range(1, len(snapshot) + 1)
        assert decision == cmc.loc[cmc.date.dt.to_period('M').eq(decision.to_period('M')), 'date'].min()
        current_map = mapping.loc[
            mapping.quote_asset.eq('USDT') & mapping.contract_type.eq('PERPETUAL')
            & (mapping.valid_from.isna() | mapping.valid_from.le(decision))
            & (mapping.valid_to.isna() | mapping.valid_to.ge(decision))
        ]
        candidates = snapshot.merge(current_map, on='cmc_id', suffixes=('', '_mapping'))
        unique = candidates.loc[candidates.groupby('cmc_id').binance_symbol.transform('size').eq(1)]
        unique = unique.loc[unique.groupby('binance_symbol').cmc_id.transform('nunique').eq(1)]
        accepted = unique.loc[unique.binance_symbol.map(
            lambda symbol: decision - DAY in daily_days.get(symbol, set()))]
        baseline = set(base.loc[base.decision_date.eq(decision), 'binance_symbol'])
        assert len(baseline) == 50 and baseline <= set(accepted.binance_symbol), decision
        added = accepted.loc[~accepted.binance_symbol.isin(baseline)]
        mapped_symbols = unique.set_index('cmc_id').binance_symbol.to_dict()
        for row in snapshot.itertuples():
            symbol = mapped_symbols.get(row.cmc_id)
            if symbol is None:
                status = ('ambiguous_mapping' if row.cmc_id in set(candidates.cmc_id)
                          else 'no_valid_mapping')
            elif symbol in baseline:
                status = 'baseline'
            elif symbol in set(added.binance_symbol):
                status = 'added'
            else:
                status = 'no_prior_daily_bar'
            eligibility.append(dict(month=month, decision_date=decision, cmc_id=row.cmc_id,
                                    cmc_symbol=row.symbol, cmc_weight_rank=row.cmc_weight_rank,
                                    binance_symbol=symbol, status=status))
        month_rows = []
        start = decision + DAY
        end = pd.Timestamp(dates[index + 1]) if index + 1 < len(dates) else cutoff
        for row in added.itertuples():
            symbol = row.binance_symbol
            first = max(start - args.warmup_days * DAY,
                        row.onboard_date.normalize() if pd.notna(row.onboard_date) else pd.Timestamp.min,
                        row.valid_from.normalize() if pd.notna(row.valid_from) else pd.Timestamp.min)
            last = min(end + args.settlement_days * DAY, cutoff,
                       row.valid_to.normalize() if pd.notna(row.valid_to) else cutoff,
                       HISTORICAL_CONTRACT_END_DATES.get(symbol, cutoff))
            for day in pd.date_range(first, last):
                partition = str(day.to_period('M'))
                key = (symbol, partition)
                if key not in bar_cache:
                    path = intraday / 'klines' / symbol / f'{partition}.parquet'
                    if path.is_file():
                        bars = pd.to_datetime(pd.read_parquet(path, columns=['date']).date,
                                              utc=True).dt.tz_convert(None)
                        on_grid = bars[bars.eq(bars.dt.floor('5min'))]
                        bar_cache[key] = (on_grid.groupby(on_grid.dt.normalize()).nunique().to_dict(),
                                          set(bars[bars.duplicated(keep=False)].dt.normalize()),
                                          set(bars[~bars.eq(bars.dt.floor('5min'))].dt.normalize()))
                    else:
                        bar_cache[key] = None
                cached = bar_cache[key]
                bar_count = cached[0].get(day, 0) if cached else 0
                funding_missing = day not in funding_days.get(symbol, set())
                month_rows.append(dict(
                    month=month, symbol=symbol, date=day,
                    window='warmup' if day < start else 'settlement' if day > end else 'membership',
                    daily_missing=day not in daily_days.get(symbol, set()),
                    funding_no_events=funding_missing,
                    funding_missing_mark=day in bad_marks.get(symbol, set()),
                    five_min_missing_partition=cached is None, five_min_missing_bars=288 - bar_count,
                    five_min_bad_grid=bool(cached and (day in cached[1] or day in cached[2])),
                    five_min_quality_exclusion=day in quality.get(symbol, set())))
        frame = pd.DataFrame(month_rows)
        detail.extend(month_rows)
        summary = dict(month=month, decision_date=decision, effective_start=start,
                       effective_end=min(end, cutoff), cmc_constituents=len(snapshot),
                       mapped_unique=len(unique), cmc100_tradeable=len(accepted),
                       cmc50=len(baseline), added=len(added))
        for label, window in [('holding', frame.loc[frame.window.eq('membership')]), ('all', frame)]:
            summary[f'{label}_symbol_days'] = len(window)
            for flag in ('daily_missing', 'funding_no_events', 'funding_missing_mark',
                         'five_min_missing_partition', 'five_min_missing_bars', 'five_min_bad_grid',
                         'five_min_quality_exclusion'):
                summary[f'{label}_{flag}_days'] = int(window[flag].gt(0).sum())
            summary[f'{label}_missing_5m_bars'] = int(window.five_min_missing_bars.sum())
        monthly.append(summary)
    monthly = pd.DataFrame(monthly)
    detail = pd.DataFrame(detail)
    flags = detail.columns[4:]
    assert monthly.added.eq(monthly.cmc100_tradeable - monthly.cmc50).all()
    assert detail.five_min_missing_bars.between(0, 288).all()
    monthly.to_csv(output / 'coverage_monthly.csv', index=False)
    detail.loc[detail[flags].gt(0).any(axis=1)].to_csv(output / 'coverage_gaps.csv', index=False)
    pd.DataFrame(eligibility).to_csv(output / 'eligibility_monthly.csv', index=False)
    print(f'Coverage cutoff: {cutoff.date()}; audited symbol-days: {len(detail)}')
    print(monthly[['month', 'cmc100_tradeable', 'added', 'holding_symbol_days',
                   'holding_daily_missing_days', 'holding_funding_no_events_days',
                   'holding_five_min_missing_bars_days']].to_string(index=False))


if __name__ == '__main__':
    main()
