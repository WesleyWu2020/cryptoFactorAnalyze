"""Build dated candidate and verified mappings from read-only inputs."""
from pathlib import Path
import json

import pandas as pd

OUT = Path('outputs/cmc100_dual_venue_mapping')
END = pd.Timestamp('2026-12-18')
DAY = pd.Timedelta(days=1)
ALIASES = {
    'PUMPUSDT': ['PUMPFUNUSDT'],
    'NEIROUSDT': ['1000NEIROCTOUSDT', 'NEIROETHUSDT'],
    'MATICUSDT': ['POLUSDT'],
    'FTMUSDT': ['SUSDT'],
    'EOSUSDT': ['AUSDT'],
    'MKRUSDT': ['SKYUSDT'],
    'AGIXUSDT': ['FETUSDT'],
    'OMUSDT': ['MANTRAUSDT'],
}
COLLISIONS = {'PUMPUSDT', 'LITUSDT', 'NEIROUSDT'}


def as_time(value):
    return pd.to_datetime(int(value), unit='ms') if value and int(value) else pd.NaT


def main():
    with pd.HDFStore('data/crypto_quant.h5', 'r') as store:
        base = store['universe_monthly']
        registry = store['futures_contracts'].set_index(['cmc_id', 'binance_symbol'])
        daily = store['klines_daily']
    flat = daily.volume.eq(0) & daily[['open','high','low']].eq(daily.close, axis=0).all(axis=1)
    daily = daily.loc[~flat & daily.close.gt(0)]
    prices = {s: g.set_index('date').close for s, g in daily.groupby('symbol')}
    delists = {x['symbol']:pd.Timestamp(x['effective_date']) for x in json.loads(Path('data/crypto_quant/delistings.json').read_text())['records']}
    original = set(zip(base.decision_date, base.cmc_id))
    periods = pd.read_csv('outputs/cmc100_expansion/universe_monthly_cmc100.csv', parse_dates=['decision_date','effective_date','effective_end_date'])
    old_roster = pd.read_csv('data/bybit_cmc50/meta/symbols.csv').set_index('binance_symbol')
    contracts = {}
    for path in sorted(OUT.glob('cmc100_bybit_*.json')):
        page = json.loads(path.read_text())
        assert page['retCode'] == 0
        for info in page['result']['list']:
            if (info['contractType'],info['quoteCoin'],info['settleCoin']) != ('LinearPerpetual','USDT','USDT'):
                continue
            contracts.setdefault(info['symbol'], []).append(dict(
                symbol=info['symbol'], base=info['baseCoin'], id=info.get('symbolId'),
                state=info['status'], launch=as_time(info['launchTime']),
                end=as_time(info['deliveryTime']), evidence=path.name,
            ))
    bybit_prices = {}
    for path in Path('data/bybit_cmc50/kline_d').glob('*.parquet'):
        df = pd.read_parquet(path, columns=['ts','close'])
        bybit_prices[path.stem] = df.set_index(pd.to_datetime(df.ts, unit='ms')).close
    rows = []
    for m in periods.itertuples():
        symbol = m.binance_symbol
        reg = registry.loc[(m.cmc_id, symbol)]
        bin_end = delists.get(symbol, reg.valid_to + DAY)
        start = m.effective_date
        stop = m.effective_end_date if pd.notna(m.effective_end_date) else END
        exact = contracts.get(symbol, [])
        extra = list(ALIASES.get(symbol, []))
        extra += [f'{scale}{m.cmc_symbol}USDT' for scale in ('1000','10000','1000000') if f'{scale}{m.cmc_symbol}USDT' in contracts]
        candidates = sorted(set(extra) | ({symbol} if exact else set()))
        bounds = {start,stop}
        for t in [reg.valid_from, bin_end]+[c[k] for c in exact for k in ('launch','end')]:
            if pd.notna(t) and start < t < stop:
                bounds.add(t)
        boundaries = sorted(bounds)
        bin_prices = prices.get(symbol, pd.Series(dtype=float))
        for left, right in (zip(boundaries, boundaries[1:]) if start < stop else [(start, stop)]):
            active = [c for c in exact if pd.notna(c['launch']) and c['launch'] <= left and (pd.isna(c['end']) or c['end'] >= right)]
            contract = active[0] if len(active)==1 else {}
            venue_price = bybit_prices.get(symbol,pd.Series(dtype=float))
            ratio = venue_price.div(bin_prices).dropna()
            ratio = ratio[(ratio.index >= left) & (ratio.index < right)]
            median = ratio.median()
            if left == right:
                status = 'empty_membership_window'
            elif pd.notna(bin_end) and left >= bin_end:
                status = 'binance_outside_contract'
            elif pd.notna(reg.valid_from) and left < reg.valid_from:
                status = 'binance_outside_contract'
            elif len(active)>1:
                status = 'overlapping_bybit_contracts'
            elif symbol in COLLISIONS or (contract and contract['base'] != reg.base_asset):
                status = 'identity_review'
            elif not active:
                status = 'outside_bybit_contract' if exact else 'no_exact_bybit_contract'
            elif pd.notna(median) and not 0.8 <= median <= 1.25:
                status = 'price_scale_review'
            else:
                status = 'matched_price_checked' if len(ratio)>=3 else 'matched_registry'
            matched = status.startswith('matched')
            same_unit = matched and len(ratio)>=3
            rows.append(dict(decision_date=m.decision_date, effective_date=start,
                effective_end_date=stop, segment_start_utc=left, segment_end_utc=right,
                group='CMC50' if (m.decision_date,m.cmc_id) in original else 'CMC100新增',
                cmc_id=m.cmc_id,cmc_symbol=m.cmc_symbol,binance_symbol=symbol,
                binance_base_asset=reg.base_asset,binance_onboard_date=reg.onboard_date,
                binance_end_utc=bin_end,binance_evidence=reg.mapping_source,
                bybit_symbol=symbol if matched else '',bybit_instrument_id=contract.get('id'),
                bybit_launch_utc=contract.get('launch'),bybit_delisting_utc=contract.get('end'),
                bybit_registry_status=contract.get('state'),bybit_evidence=contract.get('evidence'),
                bybit_exact_contract_windows='; '.join(f"{c['id']} {c['launch']} / {c['end']}" for c in exact),
                bybit_candidates='|'.join(candidates),status=status,price_overlap_days=len(ratio),
                median_bybit_binance_price_ratio=median,relative_price_multiplier=1 if same_unit else None,
                contract_quantity_multiplier_status='needs_exchange_spec',
                prior_bybit_roster_available=old_roster.at[symbol,'available'] if symbol in old_roster.index else None,
                bybit_local_first_daily=venue_price.index.min() if len(venue_price) else pd.NaT,
                bybit_local_last_daily=venue_price.index.max() if len(venue_price) else pd.NaT))
    result = pd.DataFrame(rows)
    for _, g in result.groupby(['decision_date','cmc_id']):
        assert g.segment_start_utc.iloc[0] == g.effective_date.iloc[0]
        assert g.segment_end_utc.iloc[-1] == g.effective_end_date.iloc[0]
        assert (g.segment_end_utc.iloc[:-1].to_numpy() == g.segment_start_utc.iloc[1:].to_numpy()).all()
    assert result[['decision_date','cmc_id']].drop_duplicates().shape[0] == len(periods)
    assert result.loc[result.bybit_symbol.ne(''),'bybit_launch_utc'].le(result.loc[result.bybit_symbol.ne(''),'segment_start_utc']).all()
    eligibility = pd.read_csv('outputs/cmc100_expansion/eligibility_monthly.csv')
    eligibility.loc[~eligibility.status.isin(['baseline','added'])].to_csv(
        OUT/'unresolved_index_candidates.csv',index=False)
    result.to_csv(OUT/'symbol_mapping.csv',index=False)
    result.loc[~result.status.eq('matched_price_checked')].to_csv(OUT/'unconfirmed_mapping.csv',index=False)
    pd.DataFrame(c for group in contracts.values() for c in group).to_csv(OUT/'bybit_contract_registry.csv',index=False)
    print(result.groupby(['group','status']).size().to_string())
    print(len(result))

if __name__ == '__main__':
    main()
