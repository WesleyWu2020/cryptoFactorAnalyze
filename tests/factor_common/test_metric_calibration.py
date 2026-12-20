"""Regression oracles for metric calibration; no real return-label queries."""
import math
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from factor_common.metrics import _coverage, _ic_summary, evaluate_metrics
from factor_common.profiles import resolve_profile


def test_label_coverage_uses_same_factor_support_in_numerator():
    dates = pd.date_range('2024-01-01', periods=2)
    values = pd.DataFrame([[1., np.nan, np.nan], [1., 2., np.nan]], index=dates)
    labels = pd.DataFrame([[.1, .2, .3], [np.nan, .2, .3]], index=dates)
    result = _coverage(values, labels, pd.Series(True, index=dates))
    assert result['mean_label_coverage'] == pytest.approx(.75)
    assert result['n_dates'] == 2


def test_pit_signal_coverage_counts_zero_signal_days_and_excludes_nonmembers():
    dates = pd.date_range('2024-01-01', periods=2)
    values = pd.DataFrame([[1., np.nan, np.nan, 9.], [np.nan]*4], index=dates)
    labels = pd.DataFrame([[.1]*4, [.2]*4], index=dates)
    eligible = pd.DataFrame([[True, True, True, False]]*2, index=dates)
    result = _coverage(values, labels, pd.Series(True, index=dates), eligible=eligible)
    assert result['mean_signal_coverage'] == pytest.approx(1/6)
    assert result['mean_joint_coverage'] == pytest.approx(1/6)
    assert result['mean_label_coverage'] == 1
    assert result['n_eligible_dates'] == 2
    assert result['n_dates'] == 1


def test_unknown_eligibility_does_not_invent_signal_coverage():
    dates = pd.date_range('2024-01-01', periods=1)
    values = pd.DataFrame([[1., np.inf]], index=dates)
    labels = pd.DataFrame([[np.inf, 1.]], index=dates)
    result = _coverage(values, labels, pd.Series(True, index=dates))
    assert result['mean_label_coverage'] == 0
    assert result['mean_signal_coverage'] is None
    assert result['mean_joint_coverage'] is None


def test_pit_denominator_includes_members_omitted_from_external_matrix():
    dates = pd.date_range('2024-01-01', periods=1)
    values = pd.DataFrame({'A': [1.]}, index=dates)
    labels = pd.DataFrame({'A': [.1]}, index=dates)
    eligible = pd.DataFrame({'A': [True], 'B': [True]}, index=dates)
    empty = pd.DataFrame({'return': []}, index=pd.DatetimeIndex([]))
    accounting = {'scenarios': {k: {'status': 'complete', 'ledger': empty}
                               for k in ('gross', 'trading_net', 'all_costs')}}
    result = evaluate_metrics(values, labels, accounting, resolve_profile('perp_1d', {}), eligible=eligible)
    assert result['samples']['full']['coverage']['mean_signal_coverage'] == .5
    assert result['samples']['full']['coverage']['mean_joint_coverage'] == .5


def test_rank_t_and_p_use_rank_series_and_preserve_pearson():
    daily = pd.DataFrame({'date': pd.date_range('2024-01-01', periods=3),
                          'ic': [-.3, -.1, -.2], 'rank_ic': [.1, .3, .2]})
    result = _ic_summary(daily, periods_per_year=365)
    expected = .2 / (.1/math.sqrt(3))
    assert result['t_stat'] == pytest.approx(-expected)
    assert result['rank_t_stat'] == pytest.approx(expected)
    assert result['rank_p_value'] == pytest.approx(2*stats.t.sf(expected, df=2))
    assert result['rank_icir'] == pytest.approx(2)


def test_constant_rank_ic_has_no_rank_significance():
    daily = pd.DataFrame({'date': pd.date_range('2024-01-01', periods=3),
                          'ic': [.1, .2, .3], 'rank_ic': [.2]*3})
    result = _ic_summary(daily, periods_per_year=365)
    assert result['rank_t_stat'] is None
    assert result['rank_p_value'] is None


def test_forced_exit_and_scheduled_trade_charge_each_cost_once():
    from factor_common.backtest import run_backtest
    dates = pd.date_range('2024-01-01', periods=3, name='date')
    values = pd.DataFrame([[2., 1.], [np.nan, np.nan], [np.nan, np.nan]], index=dates, columns=['A', 'B'])
    opens = pd.DataFrame([[100., 100.], [100., 100.], [np.nan, 100.]], index=dates, columns=['A', 'B'])
    events = pd.DataFrame(columns=['funding_time', 'instrument', 'funding_rate', 'mark_price'])
    idx = pd.MultiIndex.from_product([dates, ['A', 'B']], names=['date', 'instrument'])
    quality = pd.DataFrame({'has_placeholder_kline': False, 'funding_coverage_status': 'complete'}, index=idx)
    profile = resolve_profile('perp_1d', {'n_groups': 2, 'rebalance_days': 1,
        'anchor_date': '2024-01-01', 'fee_rate': .0005, 'slippage': .001, 'include_funding': False})
    result = run_backtest(values, opens, events, quality, profile,
                          signal_start=dates[0], signal_end=dates[0])
    ledger = result['scenarios']['trading_net']['ledger']
    prev = ledger.equity.shift().fillna(1)
    np.testing.assert_allclose(ledger.equity, prev+ledger.price_pnl-ledger.fee-ledger.slippage, atol=1e-12)
    assert ledger.equity.iloc[-1] == pytest.approx(.997)


def test_manager_calibration_preserves_execution_and_group_label_contract(tmp_path, h5_fixture):
    from factor_common import FactorManager
    from factor_common.grouping import assign_groups
    from factor_common.labels import make_labels
    manager = FactorManager(h5_path=h5_fixture, base_dir=tmp_path/'cache', reports_dir=tmp_path/'reports',
                            persist_evaluations=True)
    dates = pd.date_range('2024-01-06', '2024-01-08', name='date')
    cols = ['AUSDT', 'BUSDT', 'CUSDT', 'DUSDT', 'EUSDT', 'FUSDT']
    values = pd.DataFrame(np.arange(18).reshape(3, 6)+1., index=dates, columns=cols)
    result = manager.evaluate(values, factor_name='metric_calibration_fixture',
        params={'start': '2024-01-06', 'end': '2024-01-08', 'n_groups': 3,
                'fee_rate': .0005, 'slippage': .001, 'include_funding': False}, plot=True)
    assert result['factor_performance']['metrics_schema_version'] == '2'
    universe = manager.dp.get_universe(start=dates[0], end=dates[-1])
    expected_signal = (values.reindex_like(universe).notna() & universe).sum(axis=1).div(universe.sum(axis=1)).mean()
    cov = result['factor_performance']['samples']['full']['coverage']
    assert cov['mean_signal_coverage'] == pytest.approx(expected_signal)
    assert 0 <= cov['mean_joint_coverage'] <= cov['mean_signal_coverage'] <= 1
    opens = manager.dp.get_single_data('open', start=dates[0], end='2024-01-10').reindex(columns=cols)
    labels = make_labels(opens, 1).loc[dates]
    groups, _ = assign_groups(values, 3)
    for group in range(1, 4):
        pd.testing.assert_series_equal(result['group_returns'][f'group_{group}'],
            labels.where(groups == group).mean(axis=1), check_names=False)
    ledger = result['factor_result']['scenarios']['trading_net']['ledger']
    np.testing.assert_allclose(ledger.fee, ledger.trade_notional*.0005)
    np.testing.assert_allclose(ledger.slippage, ledger.trade_notional*.001)
    np.testing.assert_allclose(ledger['return'], ledger.equity/ledger.equity.shift(1).fillna(1)-1)
    assert result['factor_performance']['scenarios']['trading_net']['full']['total_return'] == pytest.approx(ledger.equity.iloc[-1]-1)
    html = __import__('pathlib').Path(result['paths']['report_path']).read_text()
    assert 'Mean PIT signal coverage' in html
    assert 'RankIC t-stat' in html
    payload = manager.storage.load_evaluation('metric_calibration_fixture', evaluation_id=result['evaluation_id'])
    assert payload['evaluation_inputs']['metrics_schema_version'] == '2'
    before = payload['evaluation_inputs']['metric_eligibility']
    original_get = manager.dp.get_universe
    def changed_universe(*args, **kwargs):
        mask = original_get(*args, **kwargs).copy()
        mask.loc[:, 'AUSDT'] = False
        return mask
    manager.dp.get_universe = changed_universe
    second = manager.evaluate(values, factor_name='metric_calibration_fixture',
        params={'start': '2024-01-06', 'end': '2024-01-08', 'n_groups': 3,
                'fee_rate': .0005, 'slippage': .001, 'include_funding': False}, plot=False)
    assert second['run_id'] == result['run_id']
    assert second['evaluation_id'] != result['evaluation_id']
    payload2 = manager.storage.load_evaluation('metric_calibration_fixture', evaluation_id=second['evaluation_id'])
    assert payload2['evaluation_inputs']['metric_eligibility'] != before
    pd.testing.assert_frame_equal(second['group_returns'], result['group_returns'])
    pd.testing.assert_frame_equal(second['factor_result']['scenarios']['trading_net']['ledger'], ledger)
