import numpy as np
import pandas as pd
import pytest

from ML_factor_mining.config import Config
from ML_factor_mining.dataset import stack_matrix
from ML_factor_mining.targets import build_targets
from ML_factor_mining.robust_comparison import temporal_masks, ValidationWindow
from ML_factor_mining.target_execution_comparison import (calibrate, clip_training_target,
    decision_schedule, execution_path, known_funding, return_units)


@pytest.mark.parametrize('h', [1, 3, 5])
def test_label_entry_exit_and_purge_align_with_holding_horizon(h):
    dates = pd.date_range('2024-01-01', periods=60, name='date')
    opens = pd.DataFrame(np.exp(np.arange(60)[:, None] * np.linspace(.001, .01, 20)),
                         index=dates, columns=[f'C{i}' for i in range(20)])
    labels = build_targets(opens, opens.notna(), Config(holding_days=h, target_type='raw_return'))
    expected = opens.iloc[h+1] / opens.iloc[1] - 1
    np.testing.assert_allclose(labels.loc[dates[0], 'target'], expected, atol=1e-14)
    assert labels.loc[(dates[0], 'C0'), 'entry_date'] == dates[1]
    assert labels.loc[(dates[0], 'C0'), 'exit_date'] == dates[h+1]
    window = ValidationWindow(dates[30], dates[59], dates[15], True)
    masks = temporal_masks(labels.index, window, dates[0], h)
    for name, boundary in [('fit', dates[15]), ('stop', dates[30]), ('inner_refit', dates[30]), ('score', dates[59])]:
        assert labels.loc[labels.index[masks[name]], 'exit_date'].max() < boundary


def test_clipping_bounds_are_fit_only_and_reused_for_refit():
    fit = pd.Series(np.arange(100, dtype=float))
    y, bounds = clip_training_target(fit, 'magnitude')
    augmented = pd.concat([fit, pd.Series([1e9])])
    later, reused = clip_training_target(augmented, 'magnitude', bounds)
    assert reused == bounds
    pd.testing.assert_series_equal(y, later.iloc[:100])
    assert later.iloc[-1] == bounds[1]


def test_calibration_recovers_return_units_and_cancels_market_intercept():
    index = pd.MultiIndex.from_product([pd.date_range('2024-01-01', periods=3), list('ABCD')],
                                      names=['date', 'instrument'])
    predictions = pd.Series(np.tile([-3., -1., 1., 3.], 3), index=index)
    raw = predictions * .01 + np.repeat([.1, -.2, .3], 4)
    fitted = calibrate(predictions, raw)
    assert fitted['slope'] == pytest.approx(.01)
    converted = return_units(predictions.unstack('instrument'), fitted)
    np.testing.assert_allclose(converted.to_numpy(), np.tile([-.03, -.01, .01, .03], (3, 1)))
    assert calibrate(predictions, -raw)['slope'] == 0.


def fixture():
    from test_comparison import panel_fixture
    from dataclasses import replace
    panel = panel_fixture()
    quality = pd.DataFrame({'has_complete_kline': True, 'has_placeholder_kline': False,
        'funding_coverage_status': 'not_applicable'}, index=panel.quality.index)
    events = pd.DataFrame({'funding_time': pd.to_datetime([], utc=True), 'instrument': [],
                           'funding_rate': [], 'mark_price': []})
    return replace(panel, quality=quality, events=events)


def forecasts(panel):
    from ML_factor_mining.comparison import feature_panel
    frame, _ = feature_panel(panel)
    score = frame.iloc[:, 0].unstack('instrument').reindex_like(panel.opens)
    return score, score * .5


def test_funding_estimate_ignores_same_day_and_future_events():
    from dataclasses import replace
    panel = fixture()
    dates = panel.opens.index
    coin = panel.opens.columns[0]
    events = pd.DataFrame({'funding_time': pd.to_datetime(dates[:50], utc=True),
        'instrument': coin, 'funding_rate': .001, 'mark_price': 1.})
    actual = known_funding(replace(panel, events=events))
    poisoned = events.copy()
    poisoned.loc[poisoned.funding_time >= pd.Timestamp(dates[30], tz='UTC'), 'funding_rate'] = 100.
    changed = known_funding(replace(panel, events=poisoned))
    pd.testing.assert_frame_equal(actual.loc[:dates[30]], changed.loc[:dates[30]])
    assert actual.loc[dates[30], coin] == pytest.approx(.001)


def test_gate_cash_is_explicit_zero_and_complete_account():
    from portfolio.walkforward import account_targets
    panel = fixture().slice('2024-12-31', '2025-01-12')
    score, alpha = forecasts(panel)
    target, decisions = execution_path(panel, score, alpha,
        [{'start': '2024-12-31', 'end': '2025-01-10', 'horizon': 1, 'stable': False}], gated=True)
    assert target.loc[:'2025-01-10'].eq(0).all().all()
    assert decisions.reason.eq('historical_gate_cash').all()
    account = account_targets(panel, target, signal_start='2024-12-31', signal_end='2025-01-10')
    for scenario in account['scenarios'].values():
        assert scenario['status'] == 'complete'
        assert scenario['ledger']['return'].eq(0).all()
        assert scenario['ledger'].fee.eq(0).all()


def test_cost_buffer_keeps_positions_without_rebalancing_and_cutoff_prefix_matches():
    panel = fixture().slice('2024-12-31', '2025-01-12')
    score, alpha = forecasts(panel)
    score.loc[:] = score.iloc[0].to_numpy()
    alpha = score * .5
    specs = [{'start': '2024-12-31', 'end': '2025-01-10', 'horizon': 1, 'stable': True}]
    targets, decisions = execution_path(panel, score, alpha, specs, gated=True)
    assert targets.iloc[0].abs().sum() > 0
    assert decisions.reason.iloc[1:].eq('keep_holdings_cost_buffer').all()
    assert targets.loc['2025-01-01':'2025-01-10'].isna().all().all()
    short = panel.slice('2024-12-31', '2025-01-05')
    truncated, _ = execution_path(short, score.loc[:'2025-01-05'], alpha.loc[:'2025-01-05'], specs, gated=True)
    pd.testing.assert_frame_equal(targets.loc[:'2025-01-05'], truncated)


def test_three_day_execution_is_sparse_and_restarts_at_new_quarter():
    panel = fixture().slice('2024-12-31', '2025-01-12')
    score, alpha = forecasts(panel)
    targets, _ = execution_path(panel, score, alpha,
        [{'start': '2024-12-31', 'end': '2025-01-05', 'horizon': 3, 'stable': True},
         {'start': '2025-01-06', 'end': '2025-01-10', 'horizon': 5, 'stable': True}])
    actual = targets.index[targets.notna().any(axis=1)]
    assert actual.tolist() == list(pd.to_datetime(['2024-12-31', '2025-01-03', '2025-01-06']))
    assert decision_schedule(panel.opens.index, '2024-12-31', '2025-01-05', 3).tolist() == actual[:2].tolist()


def test_prediction_cutoff_audit_aligns_absent_instruments_without_filling_values():
    from ML_factor_mining.target_execution_audit import compare_predictions
    dates = pd.date_range('2025-01-01', periods=3, name='date')
    full = pd.DataFrame({'A':[1.,2.,3.], 'B':[3.,2.,1.], 'FUTURE':[np.nan]*3},index=dates)
    full.columns.name = 'instrument'
    short = full.drop(columns='FUTURE')
    assert compare_predictions(full,short,pd.Index(['A','B','FUTURE'],name='instrument')) == 0.
    poisoned = short.copy()
    poisoned.loc[dates[0],'A'] = 100.
    with pytest.raises(AssertionError):
        compare_predictions(full,poisoned,full.columns)


def test_skipping_orders_preserves_quantities_and_avoids_daily_fees():
    from portfolio.walkforward import account_targets
    panel = fixture().slice('2024-12-31','2025-01-12')
    score,alpha = forecasts(panel)
    score.loc[:] = score.iloc[0].to_numpy()
    target,_ = execution_path(panel,score,score*.5,
        [{'start':'2024-12-31','end':'2025-01-10','horizon':1,'stable':True}],gated=True)
    account = account_targets(panel,target,signal_start='2024-12-31',signal_end='2025-01-10')['scenarios']['all_costs']
    assert account['status'] == 'complete'
    assert account['ledger'].fee.loc['2025-01-02':'2025-01-11'].eq(0).all()
    for _,row in account['positions'].loc['2025-01-02':'2025-01-11'].iterrows():
        pd.testing.assert_series_equal(row,account['positions'].loc['2025-01-01'],check_names=False)
    assert account['ledger'].fee.loc['2025-01-01'] > 0
    assert account['ledger'].fee.loc['2025-01-12'] > 0


def test_saved_audit_identity_allows_only_audit_function_changes(tmp_path):
    from pathlib import Path
    from ML_factor_mining import target_execution_comparison
    from ML_factor_mining.target_execution_audit import training_identity
    source = Path(target_execution_comparison.__file__).read_text()
    old,new = tmp_path/'old.py',tmp_path/'new.py'
    old.write_text(source)
    new.write_text(source.replace("'cutoff_targets_max_abs_diff': 0.","'cutoff_targets_max_abs_diff': 0.0"))
    assert training_identity(old,new)['status'] == 'verified'
    new.write_text(source.replace('2 * c + .0015','2 * c + .002'))
    with pytest.raises(ValueError,match='algorithm changed'):
        training_identity(old,new)
