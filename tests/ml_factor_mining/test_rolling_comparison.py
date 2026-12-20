"""Temporal geometry of the rolling experiment, including panel date groups."""
import pandas as pd
import pytest

from ML_factor_mining.rolling_comparison import history_start, inner_masks, supervised_rows
from ML_factor_mining.robust_comparison import ValidationWindow


def panel_index():
    return pd.MultiIndex.from_product([pd.date_range('2024-01-01', '2026-03-31'), ['A', 'B']],
                                     names=['date', 'instrument'])


@pytest.mark.parametrize('mode,expected', [('rolling', '2025-03-31'), ('expanding', '2024-01-01')])
def test_outer_lookback(mode, expected):
    assert history_start('2026-03-31', mode) == pd.Timestamp(expected)


def test_initial_available_history_is_not_invented():
    assert history_start('2024-05-17', 'rolling') == pd.Timestamp('2024-01-01')


def test_unknown_mode_fails():
    with pytest.raises(ValueError):
        history_start('2026-01-01', 'random')


@pytest.mark.parametrize('horizon', [1, 3, 5])
def test_each_inner_fit_has_own_window_and_mature_labels(horizon):
    index = panel_index()
    window = ValidationWindow(pd.Timestamp('2026-01-31'), pd.Timestamp('2026-03-31'),
                              pd.Timestamp('2025-12-17'), True)
    masks = inner_masks(index, window, horizon, 'rolling')
    dates = index.get_level_values('date')
    exits = dates + pd.Timedelta(days=horizon + 1)
    assert dates[masks['fit']].min() == pd.Timestamp('2024-12-17')
    assert dates[masks['inner_refit']].min() == pd.Timestamp('2025-01-31')
    assert exits[masks['fit']].max() < window.stop_start
    assert exits[masks['stop']].max() < window.score_start
    assert exits[masks['inner_refit']].max() < window.score_start
    assert exits[masks['score']].max() < window.end_exclusive
    # A fixed outer lower bound would incorrectly shorten early inner fits.
    assert dates[masks['fit']].min() < history_start(window.end_exclusive, 'rolling')
    for mask in masks.values():
        counts = pd.Series(mask, index=index).groupby(level='date').sum()
        assert counts.isin([0, 2]).all()


def test_expanding_and_rolling_keep_same_validation_dates():
    index = panel_index()
    window = ValidationWindow(pd.Timestamp('2026-01-31'), pd.Timestamp('2026-03-31'),
                              pd.Timestamp('2025-12-17'), True)
    rolling = inner_masks(index, window, 5, 'rolling')
    expanding = inner_masks(index, window, 5, 'expanding')
    assert (rolling['stop'] == expanding['stop']).all()
    assert (rolling['score'] == expanding['score']).all()
    assert expanding['fit'].sum() > rolling['fit'].sum()


def test_missing_supervision_is_excluded_without_changing_features():
    index = panel_index()[:4]
    labels = pd.DataFrame({'target': [1., float('nan'), 0., 2.]}, index=index)
    rows = supervised_rows(index, labels, {'fit': [True, True, False, False]})
    assert list(rows['fit']) == [index[0]]
