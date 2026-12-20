"""Live writes cannot alter private research input copies."""
import json
from pathlib import Path

import pandas as pd
import pytest

from Genetic_Algorithm import source_snapshot as ss, walk_forward as wf
from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.config import SearchConfig, Stage
from factor_common.storage import snapshot_source_stats


def config(**kwargs):
    return SearchConfig(chronological_search=True, fitness_mode='all_costs_sharpe',
                        hold_days=3, stability_mode='continuous_leave_best_out', **kwargs)


def fake_sources(monkeypatch, tmp_path):
    source = tmp_path / 'live/crypto_quant.h5'
    minute = source.parent / 'crypto_quant_5m/klines/A'
    minute.mkdir(parents=True)
    source.write_bytes(b'daily')
    (minute / '2024-01.parquet').write_bytes(b'minute')
    (minute / '2026-01.parquet').write_bytes(b'future')
    def snapshot(path, cfg, folds):
        path = Path(path)
        root = path.parent / 'crypto_quant_5m'
        return snapshot_source_stats([path, root, root/'klines', root/'klines/A',
                                      root/'klines/A/2024-01.parquet'])
    monkeypatch.setattr(wf, '_chronological_source_snapshot', snapshot)
    return source


def test_live_updates_leave_snapshot_and_guard_unchanged(monkeypatch, tmp_path):
    source = fake_sources(monkeypatch, tmp_path)
    target = ss.create_snapshot(source, tmp_path/'inputs', config(), '2025-04-01', '2025-06-30')
    m = read_verified_manifest(target.parent/'snapshot.json')
    assert target.stat().st_ino != source.stat().st_ino
    assert target.stat().st_mode & 0o222 == 0
    assert not (target.parent/'crypto_quant_5m/klines/A/2026-01.parquet').exists()
    source.write_bytes(b'live update')
    (source.parent/'crypto_quant_5m/klines/A/2024-01.parquet').write_bytes(b'minute update')
    assert target.read_bytes() == b'daily'
    assert (target.parent/'crypto_quant_5m/klines/A/2024-01.parquet').read_bytes() == b'minute'
    assert m['snapshot_stats'] == wf._chronological_source_snapshot(target, config(), None)
    with pytest.raises(FileExistsError):
        ss.create_snapshot(source, target.parent, config(), '2025-04-01', '2025-06-30')


@pytest.mark.parametrize('change', ['during_copy', 'after_copy'])
def test_snapshot_rejects_source_mutation(monkeypatch, tmp_path, change):
    source = fake_sources(monkeypatch, tmp_path)
    original = ss.shutil.copy2
    def copy(path, target):
        original(path, target)
        if Path(path) == source:
            if change == 'during_copy':
                source.write_bytes(b'changed during copy')
            else:
                future = source.parent/'crypto_quant_5m/klines/A/new.parquet'
                future.write_bytes(b'new source')
    monkeypatch.setattr(ss.shutil, 'copy2', copy)
    with pytest.raises(ValueError, match='source.*changed'):
        ss.create_snapshot(source, tmp_path/'inputs', config(), '2025-04-01', '2025-06-30')
    assert not (tmp_path/'inputs/snapshot.json').exists()
    assert (tmp_path/'inputs/failure.json').exists()


def test_future_quarters_rejected_before_any_copy(tmp_path):
    with pytest.raises(ValueError, match='before 2026'):
        ss.create_snapshot('unused', tmp_path/'inputs', config(), '2026-01-01', '2026-03-31')
    assert not (tmp_path/'inputs').exists()


def test_training_only_inventory_ends_at_scoring_boundary(monkeypatch, tmp_path):
    from Genetic_Algorithm.config import load_config
    source=fake_sources(monkeypatch,tmp_path)
    original=wf._chronological_source_snapshot;ends=[]
    def bounded(path,cfg,folds):
        ends.append(folds[-1][2].end)
        assert all(a==b==c for a,b,c in folds)
        return original(path,cfg,folds)
    monkeypatch.setattr(wf,'_chronological_source_snapshot',bounded)
    cfg=load_config('Genetic_Algorithm/configs/cold_start_discovery_3d_library.json')
    target=ss.create_snapshot(source,tmp_path/'inputs',cfg,'2025-10-01','2025-12-31',training_only=True)
    manifest=read_verified_manifest(target.parent/'snapshot.json')
    assert ends and all(end==pd.Timestamp('2025-06-30') for end in ends)
    assert manifest['training_only'] and manifest['last_loaded_stage_end'].startswith('2025-06-30')
    assert not (target.parent/'crypto_quant_5m/klines/A/2026-01.parquet').exists()


def test_runner_rejects_snapshot_changed_before_commitment(monkeypatch, tmp_path):
    source = fake_sources(monkeypatch, tmp_path)
    cfg = config()
    target = ss.create_snapshot(source, tmp_path/'inputs', cfg, '2025-04-01', '2025-06-30')
    target.chmod(0o644)
    target.write_bytes(b'corrupt private copy')
    with pytest.raises(ValueError, match='private input snapshot changed'):
        wf.run_walk_forward(target, tmp_path/'run', cfg,
                            first_test_start='2025-04-01', last_test_end='2025-06-30')
    assert not (tmp_path/'run/experiment.json').exists()


def test_real_snapshot_preserves_bounded_inputs_and_cutoff(gp_h5, tmp_path):
    from Genetic_Algorithm.data import load_stage
    from factor_common.data_provider import DataProvider
    root = gp_h5.parent/'crypto_quant_5m/klines/S00USDT'
    root.mkdir(parents=True)
    dates = pd.date_range('2024-01-01', periods=3*288, freq='5min').as_unit('ns')
    panel = pd.DataFrame({'date': dates, 'close_time': dates + pd.Timedelta(minutes=5, milliseconds=-1),
                         'open': 100., 'high': 101., 'low': 99., 'close': 100.,
                         'volume': 10., 'quote_volume': 1000., 'trade_count': 10,
                         'taker_buy_quote_volume': 500.})
    panel.to_parquet(root/'2024-01.parquet', index=False)
    (root/'2026-01.parquet').write_bytes(b'not read')
    cfg = config(intraday_daily_features=True)
    target = ss.create_snapshot(gp_h5, tmp_path/'inputs', cfg, '2025-04-01', '2025-06-30')
    assert DataProvider(target, as_of='2024-01-03').intraday_dir == target.parent/'crypto_quant_5m'
    assert not (target.parent/'crypto_quant_5m/klines/S00USDT/2026-01.parquet').exists()
    stage = Stage('walk_forward_validation', '2024-01-01', '2024-01-03')
    fields = ['close', 'realized_vol_5m_daily']
    args = dict(include_accounting=True, bounded_intraday=True)
    original = load_stage(gp_h5, stage, 0, fields, **args)
    copied = load_stage(target, stage, 0, fields, **args)
    assert original.fingerprint == copied.fingerprint
    assert original.audit['accounting_fingerprint'] == copied.audit['accounting_fingerprint']
    cut = load_stage(target, Stage('walk_forward_validation', '2024-01-01', '2024-01-02'), 0, fields, **args)
    for field in fields:
        pd.testing.assert_frame_equal(copied.features[field].loc[:cut.stage.end], cut.features[field])
    assert copied.features['realized_vol_5m_daily']['S00USDT'].notna().all()
