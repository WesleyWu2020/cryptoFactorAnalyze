"""Closed-day event selection, post-event response, and invalid-day handling."""
import json

import numpy as np
import pandas as pd
import pytest

from factor_common.data_provider import DataProvider, INTRADAY_EVENT_FIELDS
from test_intraday_daily_paths import write_full_days


def manual(bars):
    q = bars.quote_volume.to_numpy()
    buy = bars.taker_buy_quote_volume.to_numpy()
    close = bars.close.to_numpy()
    hourly_net = (2 * buy - q).reshape(24, 12).sum(axis=1)
    hour = np.argmax(np.abs(hourly_net[:23]))
    pressure = hourly_net[hour] / q.reshape(24, 12).sum(axis=1)[hour]
    end = 12 * hour + 11
    returns = np.log(close / np.r_[bars.open.iloc[0], close[:-1]])
    scale = np.sqrt(np.square(returns[12 * hour:end + 13]).sum())
    return pressure, np.log(close[end + 12] / close[end]) / scale


def test_hand_calculation_and_one_parquet_read_for_both_fields(h5_fixture, tmp_path, monkeypatch):
    root = tmp_path / '5m'
    path = write_full_days(root)
    bars = pd.read_parquet(path).iloc[:288]
    expected = manual(bars)
    original = pd.read_parquet
    reads = []
    def read(*args, **kwargs):
        reads.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', read)
    provider = DataProvider(h5_fixture, intraday_dir=root)
    for field, value in zip(INTRADAY_EVENT_FIELDS, expected):
        frame = provider.get_single_data(field, start='2024-01-03', end='2024-01-04')
        assert frame.loc['2024-01-03', 'AUSDT'] == pytest.approx(value)
        assert frame['BUSDT'].isna().all()
    assert len(reads) == 1


def test_last_hour_is_not_an_event_and_ties_choose_earliest(h5_fixture, tmp_path):
    root = tmp_path / '5m'
    path = write_full_days(root, days=('2024-01-03',))
    bars = pd.read_parquet(path)
    bars['quote_volume'] = 100.
    bars['volume'] = bars.quote_volume / bars.close
    bars['taker_buy_quote_volume'] = 50.
    bars.loc[:11, 'taker_buy_quote_volume'] = 75.
    bars.loc[24:35, 'taker_buy_quote_volume'] = 25.
    bars.loc[276:, 'taker_buy_quote_volume'] = 100.
    bars.to_parquet(path, index=False)
    p, r = [DataProvider(h5_fixture, intraday_dir=root).get_single_data(f,
        start='2024-01-03', end='2024-01-03').iloc[0, 0] for f in INTRADAY_EVENT_FIELDS]
    assert p == .5
    assert r == pytest.approx(manual(bars)[1])


@pytest.mark.parametrize('fault', ['missing', 'unfinished', 'nonfinite', 'taker', 'vwap', 'neutral', 'idle'])
def test_unsupported_or_invalid_day_is_not_filled_zero(h5_fixture, tmp_path, fault):
    root = tmp_path / '5m'
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    if fault == 'missing': bars = bars.drop(index=0)
    elif fault == 'unfinished': bars.loc[0, 'close_time'] += pd.Timedelta(seconds=1)
    elif fault == 'nonfinite': bars.loc[0, 'close'] = np.nan
    elif fault == 'taker': bars.loc[0, 'taker_buy_quote_volume'] = bars.loc[0, 'quote_volume'] * 2
    elif fault == 'vwap': bars.loc[0, 'quote_volume'] *= 2
    elif fault == 'neutral': bars.loc[:287, 'taker_buy_quote_volume'] = bars.loc[:287, 'quote_volume'] / 2
    else:
        bars.loc[:287, ['open', 'high', 'low', 'close']] = 100.
        bars.loc[:287, ['volume', 'quote_volume', 'trade_count', 'taker_buy_quote_volume']] = 0.
    bars.to_parquet(path, index=False)
    provider = DataProvider(h5_fixture, intraday_dir=root)
    for field in INTRADAY_EVENT_FIELDS:
        frame = provider.get_single_data(field, start='2024-01-03', end='2024-01-04')
        assert pd.isna(frame.loc['2024-01-03', 'AUSDT'])
        assert pd.notna(frame.loc['2024-01-04', 'AUSDT'])


def test_full_vs_cutoff_and_future_day_perturbation(h5_fixture, tmp_path):
    root = tmp_path / '5m'
    path = write_full_days(root)
    full = DataProvider(h5_fixture, intraday_dir=root)
    cut = DataProvider(h5_fixture, intraday_dir=root, as_of='2024-01-03')
    saved = {}
    for field in INTRADAY_EVENT_FIELDS:
        a = full.get_single_data(field, start='2024-01-03', end='2024-01-04')
        b = cut.get_single_data(field, start='2024-01-03', end='2024-01-04')
        pd.testing.assert_frame_equal(a.loc[b.index, b.columns], b)
        saved[field] = b
    bars = pd.read_parquet(path)
    bars.loc[288:, 'taker_buy_quote_volume'] = 0.
    bars.to_parquet(path, index=False)
    for field in INTRADAY_EVENT_FIELDS:
        changed = DataProvider(h5_fixture, intraday_dir=root).get_single_data(field,
            start='2024-01-03', end='2024-01-04')
        pd.testing.assert_frame_equal(changed.loc[saved[field].index, saved[field].columns], saved[field])
    (root / 'quality_exclusions.json').write_text(json.dumps([{'symbol': 'AUSDT', 'date': '2024-01-03'}]))
    assert full.get_single_data(INTRADAY_EVENT_FIELDS[0], start='2024-01-03', end='2024-01-04').iloc[0].isna().all()


def test_bounded_stage_loader_records_v4_and_preserves_missing_values(h5_fixture, tmp_path):
    from Genetic_Algorithm.config import Stage
    from Genetic_Algorithm.data import load_stage
    from factor_common.data_provider import INTRADAY_EVENT_VERSION
    # Stage loader resolves the canonical sibling minute directory.
    root = h5_fixture.parent / 'crypto_quant_5m'
    write_full_days(root)
    stage = Stage('walk_forward_train', '2024-01-03', '2024-01-04')
    data = load_stage(h5_fixture, stage, 0, INTRADAY_EVENT_FIELDS, bounded_intraday=True)
    assert data.audit['intraday_daily']['aggregation_version'] == INTRADAY_EVENT_VERSION
    for field in INTRADAY_EVENT_FIELDS:
        assert data.features[field]['AUSDT'].notna().all()
        assert data.features[field]['BUSDT'].isna().all()
