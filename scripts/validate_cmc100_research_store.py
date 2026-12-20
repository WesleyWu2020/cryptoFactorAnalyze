"""Run read-only interface checks against the published snapshot."""
import argparse
from pathlib import Path

import pandas as pd

from data.crypto_quant.research_store import ResearchStore

DEFAULT = Path('outputs/cmc100_h5_snapshot/cmc100_binance_bybit_20261218_v1.h5')


def epoch(iso):
    return pd.Timestamp(iso,tz='UTC').value//1_000_000


def raw(s,venue,dataset,symbol):
    c=s.catalog()
    key=c.loc[c.venue.eq(venue)&c.dataset.eq(dataset)&c.symbol.eq(symbol),'h5_key'].item()
    return pd.read_hdf(s.path,key,mode='r')


def compare(result, reference, fields):
    pd.testing.assert_frame_equal(result.data[fields].reset_index(drop=True),
                                  reference[fields].reset_index(drop=True),check_exact=True)


def validate(path):
    before = path.stat()
    s=ResearchStore(path)
    btc=dict(universe='CMC50',venue='binance',frequency='5m',dataset='perp_5m',
             instruments=['BTCUSDT'],fields=['close'],start='2026-10-04',end='2026-10-05')
    btc_full=s.read(**btc)
    btc_cut=s.read(**btc,as_of='2026-10-04T08:05:00+08:00')
    assert len(btc_full.data)==288 and len(btc_cut.data)==1
    assert btc_cut.gaps.empty
    b=raw(s,'binance','perp_5m','BTCUSDT')
    mask=b.event_time_ms.between(epoch('2026-10-04'),epoch('2026-10-05'),inclusive='left')
    compare(btc_full,b[mask],['event_time_ms','available_at_ms','close','source_id'])
    keep=btc_full.data.available_at_ms.le(epoch('2026-10-04 00:05'))
    pd.testing.assert_frame_equal(btc_cut.data,btc_full.data[keep].reset_index(drop=True),check_exact=True)

    inch=dict(universe='CMC100',venue='binance',frequency='5m',instruments=['1INCHUSDT'],
              fields=['oi','top_count_lsr'],start='2024-01-01',end='2024-01-03')
    full=s.read(**inch)
    cut=s.read(**inch,as_of='2024-01-02 01:00')
    assert full.dataset=='metrics_5m' and len(full.data)==288 and len(cut.data)==12
    assert s.read(**(inch|{'universe':'CMC50'})).data.empty
    b=raw(s,'binance','metrics_5m','1INCHUSDT')
    mask=b.event_time_ms.between(epoch('2024-01-02'),epoch('2024-01-03'),inclusive='left')
    compare(full,b[mask],['event_time_ms','available_at_ms','oi','top_count_lsr'])
    pd.testing.assert_frame_equal(cut.data,full.data[full.data.available_at_ms.le(epoch('2024-01-02 01:00'))].reset_index(drop=True),check_exact=True)

    eos=dict(universe='CMC50',venue='bybit',dataset='funding',frequency='events',
             instruments=['EOSUSDT'],fields=['funding_rate'],start='2025-05-19',end='2025-05-25')
    full=s.read(**eos)
    assert len(full.data)==6 and full.data.venue_symbol.eq('EOSUSDT').all()
    assert full.windows.loc[full.windows.venue_symbol.ne(''),'end_ms'].eq(epoch('2025-05-21')).all()
    assert s.read(**(eos|{'start':'2025-05-21'})).data.empty
    b=raw(s,'bybit','funding','EOSUSDT')
    mask=b.event_time_ms.between(epoch('2025-05-19'),epoch('2025-05-21'),inclusive='left')
    compare(full,b[mask],['event_time_ms','available_at_ms','funding_rate','source_id'])
    t=int(full.data.event_time_ms.iloc[0])
    for offset,expected in [(0,0),(1,1)]:
        when=pd.Timestamp(t+offset,unit='ms',tz='UTC')
        clipped=s.read(**eos,as_of=when)
        expected_rows=full.data[full.data.available_at_ms.le(t+offset)].reset_index(drop=True)
        assert len(clipped.data)==expected
        pd.testing.assert_frame_equal(clipped.data,expected_rows,check_exact=True)

    missing=s.read(universe='CMC50',venue='binance',dataset='metrics_5m',fields=['oi'],
        instruments=['BTCUSDT'],start='2024-02-16',end='2024-02-17')
    assert len(missing.data)==163 and missing.gaps.missing_slots.sum()==125
    f=s.read(universe='CMC100',venue='bybit',dataset='oi_1h',fields=['oi'],
        instruments=['FETUSDT'],start='2024-01-02',end='2024-01-03')
    assert f.data.empty and f.gaps.missing_slots.sum()==24
    assert f.gaps.reason.eq('no_eligible_contract').all()
    after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--h5',type=Path,default=DEFAULT)
    args=parser.parse_args()
    validate(args.h5)
    print('PASS BTC 288/1, 1INCH 288/12, EOS 6/0/1, BTC gaps 125, FET gaps 24, H5 stat unchanged')
