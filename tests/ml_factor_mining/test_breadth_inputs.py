from dataclasses import replace
import numpy as np
import pandas as pd

from ML_factor_mining.breadth_inputs import RecoveredProvider, compute_values, build_features, verified_cache
from factor_common.loader import load_factor
from tests.ml_factor_mining.test_comparison import panel_fixture


def raw_fixture(panel):
    dates = pd.date_range('2023-07-05', panel.opens.index[-1], name='date')
    index = pd.MultiIndex.from_product([dates, panel.opens.columns], names=['date', 'symbol'])
    rng = np.random.default_rng(17)
    table = pd.DataFrame(index=index).reset_index()
    table['volume'] = rng.uniform(1, 100, len(table))
    table['quote_volume'] = table.volume * rng.uniform(1, 10, len(table))
    return table


def known_quality(panel):
    quality = panel.quality.copy()
    quality['has_complete_kline'] = True
    quality['has_placeholder_kline'] = False
    events = pd.DataFrame({'funding_time': pd.to_datetime([], utc=True), 'instrument': [], 'funding_rate': []})
    return replace(panel, quality=quality, events=events)


def test_recovered_context_does_not_backfill_unknown_early_or_missing_membership():
    panel = known_quality(panel_fixture())
    panel.quality['has_complete_kline'] = panel.quality.has_complete_kline.astype(object)
    panel.quality.loc[('2024-02-01', 'C0'), 'has_complete_kline'] = None
    raw = raw_fixture(panel)
    provider = RecoveredProvider(raw, panel, '2024-06-01')
    assert not provider.members.loc[:'2023-12-31'].any().any()
    assert not provider.members.loc['2024-02-01', 'C0']
    assert provider.raw.date.max() <= pd.Timestamp('2024-06-01')
    assert provider.quality.index.get_level_values('date').max() <= pd.Timestamp('2024-06-01')


def test_placeholder_member_is_retained_but_funding_outside_pool_is_missing():
    panel = known_quality(panel_fixture())
    panel.quality['has_complete_kline'] = panel.quality.has_complete_kline.astype(object)
    panel.quality.loc[('2024-02-01', 'C0'), 'has_complete_kline'] = False
    panel.quality.loc[('2024-02-01', 'C0'), 'has_placeholder_kline'] = True
    panel.quality.loc[('2024-02-01', 'C1'), 'has_complete_kline'] = None
    events = pd.DataFrame({'funding_time': pd.to_datetime(['2024-02-01T08:00:00Z'] * 2),
                          'instrument': ['C0', 'C1'], 'funding_rate': [.001, .002]})
    provider = RecoveredProvider(raw_fixture(panel), replace(panel, events=events))
    assert provider.get_universe(start='2024-02-01', end='2024-02-01').loc['2024-02-01', 'C0']
    assert not provider.quality.loc[('2024-02-01', 'C0'), 'has_complete_kline']
    assert np.isclose(provider.funding.loc['2024-02-01', 'C0'], .001)
    assert pd.isna(provider.funding.loc['2024-02-01', 'C1'])


def test_real_extra_formula_and_rank_preprocessing_ignore_future_raw_mutations():
    panel = known_quality(panel_fixture())
    raw = raw_fixture(panel)
    spec = load_factor('factor_analyse/factor_mining/APB_Factor.py')
    cutoff = pd.Timestamp('2024-08-01')
    full = compute_values([spec], raw, panel, {})
    replay = compute_values([spec], raw, panel, {}, cutoff)
    pd.testing.assert_frame_equal(full[spec.factor_id].loc[:cutoff], replay[spec.factor_id], check_freq=False)
    changed = raw.copy()
    changed.loc[changed.date.gt(cutoff), 'quote_volume'] *= 10000
    mutated = compute_values([spec], changed, panel, {})
    pd.testing.assert_frame_equal(full[spec.factor_id].loc[:cutoff], mutated[spec.factor_id].loc[:cutoff])
    full_features = build_features(panel, full)
    replay_features = build_features(panel.slice('2024-01-01', cutoff), replay)
    pd.testing.assert_frame_equal(full_features.loc[:cutoff], replay_features)


def test_cache_with_wrong_source_or_unverified_cutoff_is_rejected(tmp_path):
    import json
    spec = load_factor('factor_analyse/factor_mining/APB_Factor.py')
    metadata = {'factor_id': spec.factor_id, 'metadata': {'source_sha256': 'wrong'}}
    (tmp_path / 'a.meta.json').write_text(json.dumps(metadata))
    assert verified_cache(spec, tmp_path, tmp_path) == (None, None)
    metadata['metadata']['source_sha256'] = spec.source_sha256
    # Matching source alone is insufficient without settings and replay evidence.
    (tmp_path / 'a.meta.json').write_text(json.dumps(metadata))
    assert verified_cache(spec, tmp_path, tmp_path) == (None, None)


def test_quarter_replay_checks_active_forecast_dates_and_detects_changed_target():
    import pytest
    from ML_factor_mining.breadth_comparison import compare_quarter_targets
    from ML_factor_mining.comparison import execution_fold
    fold = execution_fold({'effective_date': '2025-04-01', 'train_start': '2024-01-01', 'test_end': '2025-06-30'})
    full = pd.DataFrame(1., index=pd.date_range('2024-12-31', '2025-06-30', name='date'), columns=['C0'])
    replay = pd.DataFrame(0., index=pd.date_range('2024-01-01', '2025-04-15', name='date'), columns=['C0'])
    replay.loc[fold.retrain_at:] = 1.
    assert compare_quarter_targets(full, replay, fold, '2025-04-15')['max_abs_diff'] == 0
    replay.loc['2025-04-01', 'C0'] = .5
    with pytest.raises(AssertionError):
        compare_quarter_targets(full, replay, fold, '2025-04-15')
