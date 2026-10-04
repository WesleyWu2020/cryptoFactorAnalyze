import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from ML_factor_mining.config import Config
from ML_factor_mining.model_comparison import (daily_rank_metric, daily_zscore,
    model_bank, select_is_families, train_candidate)
from ML_factor_mining.models import load_model, save_model


def test_zscore_cutoff_and_outlier_handling_preserve_missingness():
    index = pd.MultiIndex.from_product([pd.date_range('2024-01-01', periods=3), range(30)],
                                       names=['date', 'instrument'])
    raw = pd.DataFrame({'x': np.tile(np.arange(30.), 3), 'constant': 1.}, index=index)
    raw.iloc[0, 0] = np.nan
    raw.iloc[29, 0] = 1e9
    full = daily_zscore(raw)
    pd.testing.assert_frame_equal(full.loc[:'2024-01-02'], daily_zscore(raw.loc[:'2024-01-02']))
    pd.testing.assert_frame_equal(full.isna(), raw.isna())
    assert full.constant.eq(0).all()
    assert np.isfinite(full.x.dropna()).all()
    assert full.groupby(level='date').x.mean().abs().max() < 1e-12
    assert full.groupby(level='date').x.std(ddof=0).sub(1).abs().max() < 1e-12


def test_rank_stopping_metric_is_equal_date_spearman_with_ties_and_unequal_groups():
    dates = np.repeat(pd.date_range('2024-01-01', periods=3), [20, 25, 30])
    index = pd.MultiIndex.from_arrays([dates, [str(i).zfill(3) for i in range(75)]], names=['date', 'instrument'])
    y = np.arange(75.) % 7
    pred = np.sin(np.arange(75))
    pred[45:] = 0  # constant predictions excluded, just as the IC evaluator.
    metric = daily_rank_metric(index, y)
    name, value, higher = metric(y, pred)
    expected = np.mean([spearmanr(y[:20], pred[:20]).statistic,
                        spearmanr(y[20:45], pred[20:45]).statistic])
    assert name == 'daily_rank_ic' and higher
    assert value == pytest.approx(expected)


def test_family_selection_rejects_future_periods_and_has_stable_ties():
    frame = pd.DataFrame([{'period': '2025', 'selector': s, 'family': f, 'sharpe': 1., 'total_return': .1}
                          for s in ('rankic', 'sharpe') for f in ('slow', 'ridge')])
    assert select_is_families(frame) == {'rankic': 'ridge', 'sharpe': 'ridge'}
    frame.loc[0, 'period'] = '2026'
    with pytest.raises(ValueError, match='only 2025'):
        select_is_families(frame)


@pytest.mark.parametrize('family', ['capacity', 'slow', 'regularized', 'ic_stop', 'ridge', 'zscore'])
def test_training_and_refit_native_roundtrip(family, tmp_path):
    rng = np.random.default_rng(91)
    index = pd.MultiIndex.from_product([pd.date_range('2024-01-01', periods=30),
                                       [f'C{i:02d}' for i in range(30)]], names=['date', 'instrument'])
    X = pd.DataFrame(rng.uniform(-1, 1, (900, 4)), index=index, columns=list('abcd'))
    y = .5 * X.a + rng.normal(0, .2, len(X))
    config = Config(max_rounds=30, patience=5)
    params = model_bank()[family][0][1]
    model, _ = train_candidate(family, params, X.iloc[:600], y.iloc[:600], config,
                               X_val=X.iloc[600:], y_val=y.iloc[600:])
    refit, _ = train_candidate(family, params, X, y, config, rounds=model.rounds)
    save_model(refit, tmp_path)
    loaded = load_model(tmp_path)
    np.testing.assert_allclose(refit.predict(X), loaded.predict(X), atol=1e-12, rtol=0)
    assert np.corrcoef(refit.predict(X), y)[0, 1] > .5


def test_preregistered_bank_is_finite_and_does_not_mutate():
    first = model_bank()
    assert sum(map(len, first.values())) == 19
    first['capacity'][0][1]['num_leaves'] = 999
    assert model_bank()['capacity'][0][1]['num_leaves'] == 63
