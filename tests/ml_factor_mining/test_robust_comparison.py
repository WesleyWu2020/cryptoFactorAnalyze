import numpy as np
import pandas as pd
import pytest

from ML_factor_mining.config import Config, Fold
from ML_factor_mining.dataset import FeatureMap
from ML_factor_mining.models import load_model, save_model
from ML_factor_mining.robust_comparison import (compact_bank, feature_ic, fit_candidate,
    screen_features, stable_choose, temporal_masks, transform, validation_windows)


def synthetic(days=210):
    rng = np.random.default_rng(604)
    index = pd.MultiIndex.from_product([pd.date_range('2024-01-01', periods=days),
            [f'C{i:02d}' for i in range(30)]], names=['date', 'instrument'])
    signal = rng.uniform(-1, 1, len(index))
    frame = pd.DataFrame({'a_signal': signal, 'b_duplicate': signal,
                          'c_inverse': -signal, 'noise': rng.normal(size=len(index)),
                          'constant': 1., 'missing': np.nan}, index=index)
    target = pd.DataFrame({'raw_return': signal + rng.normal(0, .1, len(index)),
                          'target': signal}, index=index)
    target['exit_date'] = index.get_level_values('date') + pd.Timedelta(days=2)
    return frame, target


def test_fit_screen_rejects_duplicates_missing_constants_and_is_cutoff_invariant():
    frame, target = synthetic()
    full, records = screen_features(frame.loc[:'2024-05-01'], target, Config())
    short, short_records = screen_features(frame.loc[:'2024-05-01'], target.loc[:'2024-05-01'], Config())
    assert 'a_signal' in full.factors
    assert not {'b_duplicate', 'c_inverse', 'constant', 'missing'}.intersection(full.factors)
    assert records.set_index('feature').loc['b_duplicate', 'decision'] == 'redundant_daily_rank'
    assert full.factors == short.factors
    pd.testing.assert_frame_equal(records, short_records)
    poisoned = target.copy()
    poisoned.loc['2024-05-02':, 'raw_return'] *= -1e9
    again, _ = screen_features(frame.loc[:'2024-05-01'], poisoned, Config())
    assert full.diagnostics == again.diagnostics
    from ML_factor_mining.artifacts import _json_safe
    import json
    # Rejected features have uncomputed residual metrics, represented as null.
    json.dumps(_json_safe(full.diagnostics), allow_nan=False)


def test_sign_unstable_signal_abstains_instead_of_chasing_validation():
    frame, target = synthetic(days=180)
    dates = target.index.get_level_values('date').unique()
    signs = pd.Series(np.repeat([1., -1., 1.], 60), index=dates)
    target['raw_return'] = frame.a_signal * signs.reindex(target.index.get_level_values('date')).to_numpy()
    features, records = screen_features(frame[['a_signal', 'b_duplicate']], target, Config())
    assert not features.factors
    assert features.diagnostics['abstain']
    assert records.decision.eq('weak_or_unstable_fit_ic').all()


def test_daily_feature_ic_matches_pairwise_spearman_with_missing_and_ties():
    from scipy.stats import spearmanr
    frame, target = synthetic(days=3)
    frame.loc[(slice(None), 'C01'), 'a_signal'] = np.nan
    frame['b_duplicate'] = frame.a_signal.round(1)
    result = feature_ic(frame[['a_signal', 'b_duplicate']], target.raw_return)
    for date, part in frame.groupby(level='date'):
        for column in result:
            good = part[column].notna()
            expected = spearmanr(part.loc[good, column], target.loc[part.index[good], 'raw_return']).statistic
            assert result.loc[date, column] == pytest.approx(expected)


def test_nested_date_splits_group_all_coins_and_purge_label_exits():
    fold = Fold('2025Q1', pd.Timestamp('2024-01-01'), pd.Timestamp('2024-09-30'),
                pd.Timestamp('2024-12-31'), pd.Timestamp('2025-03-30'))
    windows = validation_windows(fold, True)
    assert len(windows) == 3
    assert windows[0].score_start == pd.Timestamp('2024-06-30')
    assert all(a.end_exclusive == b.score_start for a, b in zip(windows[:-1], windows[1:]))
    index = pd.MultiIndex.from_product([pd.date_range('2024-01-01', '2024-12-30'), list('ABC')],
                                      names=['date', 'instrument'])
    for window in windows:
        masks = temporal_masks(index, window, fold.history_start)
        exits = index.get_level_values('date') + pd.Timedelta(days=2)
        assert exits[masks['fit']].max() < window.stop_start
        assert exits[masks['stop']].max() < window.score_start
        assert exits[masks['inner_refit']].max() < window.score_start
        assert exits[masks['score']].max() < window.end_exclusive
        assert not (masks['stop'] & masks['score']).any()
        for mask in masks.values():
            counts = pd.Series(mask, index=index).groupby(level='date').sum()
            assert set(counts.unique()).issubset({0, 3})


def test_stable_selector_prefers_consistency_and_near_tie_simpler_model():
    bank = compact_bank()
    values = {'r01': [1., 1., 1.], 'r10': [.96, .96, .96],
              't07': [1.02, 1.02, 1.02], 't15': [10., -1., -1.]}
    records = [{'candidate_id': name, 'net_sharpe': value, 'mean_rank_ic': value / 100}
               for name, nums in values.items() for value in nums]
    winner, table = stable_choose(records, bank, 'sharpe')
    assert winner == 'r10'  # Near ties prefer stronger Ridge regularization.
    assert not table.set_index('candidate_id').loc['t15', 'stable']
    records.pop()
    with pytest.raises(ValueError, match='all three'):
        stable_choose(records, bank, 'sharpe')


def test_all_unstable_windows_are_preserved_and_flagged():
    records = [{'candidate_id': name, 'net_sharpe': -1., 'mean_rank_ic': -.01}
               for name, _, _ in compact_bank() for _ in range(3)]
    _, table = stable_choose(records, compact_bank(), 'rankic')
    assert len(table) == 4
    assert not table.selection_stable.any()
    assert table.worst.eq(-.01).all()


def test_abstaining_native_model_has_constant_forecast_and_no_missing_drop(tmp_path):
    frame, target = synthetic(days=5)
    features = FeatureMap((), {'abstain': True})
    X = transform(features, frame)
    model = fit_candidate('ridge', {'alpha': .1}, X, target.target, Config())
    save_model(model, tmp_path)
    assert len(model.predict(X)) == len(frame)
    assert np.std(model.predict(X)) < 1e-12
    np.testing.assert_array_equal(model.predict(X), load_model(tmp_path).predict(X))


@pytest.mark.parametrize('candidate', compact_bank())
def test_compact_model_roundtrip(candidate, tmp_path):
    frame, target = synthetic(days=25)
    X = transform(FeatureMap(('a_signal',)), frame)
    _, name, params = candidate
    cfg = Config(max_rounds=20, patience=3)
    model = fit_candidate(name, params, X.iloc[:450], target.target.iloc[:450], cfg,
                           X_val=X.iloc[450:], y_val=target.target.iloc[450:])
    final = fit_candidate(name, params, X, target.target, cfg, rounds=model.rounds)
    save_model(final, tmp_path)
    np.testing.assert_allclose(final.predict(X), load_model(tmp_path).predict(X), atol=1e-12, rtol=0)
    assert np.corrcoef(final.predict(X), target.target)[0, 1] > .7


def test_entire_abstaining_quarter_is_serializable_and_has_zero_targets(monkeypatch, tmp_path):
    from test_comparison import panel_fixture
    from ML_factor_mining import comparison, robust_comparison
    from dataclasses import replace
    panel = panel_fixture()
    quality = pd.DataFrame({'has_complete_kline': True, 'has_placeholder_kline': False,
        'funding_coverage_status': 'not_applicable'}, index=panel.quality.index)
    events = pd.DataFrame({'funding_time': pd.to_datetime([], utc=True), 'instrument': [],
                           'funding_rate': [], 'mark_price': []})
    panel = replace(panel, quality=quality, events=events)
    frame, _ = comparison.feature_panel(panel)
    fold = comparison.execution_fold({'effective_date': '2025-01-01',
        'train_start': '2024-01-01', 'test_end': '2025-03-31'})
    monkeypatch.setattr(robust_comparison, 'screen_features',
        lambda *_: (FeatureMap((), {'abstain': True}), pd.DataFrame()))
    result = robust_comparison.fit_arm(panel, frame, fold, Config(holding_days=1), 'complexity', tmp_path)
    for selector in ('rankic', 'sharpe'):
        assert not result[selector]['receipt']['selected_factors']
        score = result[selector]['predictions'].pivot(index='date', columns='instrument', values='factor')
        target, _, _ = robust_comparison.strategy_targets(panel, score)
        assert target.eq(0).all().all()
        assert result[selector]['window_records'].net_return.eq(0).all()


def test_audit_algorithm_identity_accepts_only_progress_changes(tmp_path):
    from pathlib import Path
    from ML_factor_mining import robust_comparison
    from ML_factor_mining.robust_audit import algorithm_identity
    source = Path(robust_comparison.__file__).read_text()
    original, changed = tmp_path / 'before.py', tmp_path / 'after.py'
    original.write_text(source)
    changed.write_text(source.replace("print(f' {arm}", "print(f'progress {arm}"))
    assert algorithm_identity(original, changed)['status'] == 'verified'
    changed.write_text(source.replace("{'alpha': .01}", "{'alpha': .02}"))
    with pytest.raises(ValueError, match='compact_bank'):
        algorithm_identity(original, changed)
