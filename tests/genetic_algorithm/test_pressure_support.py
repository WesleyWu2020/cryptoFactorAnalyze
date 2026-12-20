import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.pressure_support import signed_states, support_check, SUPPORT_RULE
from scripts.check_ga_pressure_support import diagnostic_contract


def panels():
    dates = pd.date_range('2024-07-01', '2025-06-26')
    p = pd.DataFrame(.5, index=dates, columns=range(12))
    r = p.copy()
    r.iloc[:, 6:] = -.5
    x = pd.DataFrame(np.tile(np.arange(12), (len(dates), 1)), index=dates)
    return p, r, x, x.copy(), p.notna(), p.notna()


def test_signed_states_preserve_missing_zero_and_extreme_signs():
    p = pd.DataFrame([[1e-300, -1e-300, 0, np.nan, .5, -.5]])
    r = pd.DataFrame([[1e-300, 1e-300, 2, 2, np.inf, -2]])
    states = signed_states(p, r)
    assert states['aligned'].values.tolist() == [[True, False, False, False, False, True]]
    assert states['opposed'].values.tolist() == [[False, True, False, False, False, False]]
    assert states['zero'].values.tolist() == [[False, False, True, False, False, False]]
    assert sum(f.astype(int) for f in states.values()).eq(1).all().all()


def test_support_common_mask_excludes_quality_and_never_imputes():
    p, r, x, m, pit, q = panels()
    summary, daily, _ = support_check(p, r, x, m, pit, q, start=p.index[0], end=p.index[-1])
    assert summary['support_status'] == 'SUFFICIENT_FOR_PLANNED_DIAGNOSIS'
    assert summary['label_queries'] == summary['physical_backtest_calls'] == 0
    r.iloc[0, 0] = np.nan
    r.iloc[0, 1] = 0
    q.iloc[0, 2] = False
    summary, daily, masks = support_check(p, r, x, m, pit, q, start=p.index[0], end=p.index[-1])
    assert daily.iloc[0].missing_pit == daily.iloc[0].zero_pit == 1
    assert not daily.iloc[0].paired_supported
    assert not masks['aligned'].iloc[0, :3].any()
    assert summary['asset_days']['pit'] > summary['asset_days']['common']


def test_ties_and_short_quarter_cannot_pass_support():
    p, r, x, m, pit, q = panels()
    x.iloc[:, :6] = 1
    summary, _, _ = support_check(p, r, x, m, pit, q, start=p.index[0], end=p.index[-1])
    assert summary['support_status'] == 'INCONCLUSIVE'
    p, r, x, m, pit, q = panels()
    summary, _, _ = support_check(p, r, x, m, pit, q, start='2024-09-25', end='2025-06-26')
    assert summary['quarters']['2024Q3']['paired_supported_dates'] == 6
    assert summary['support_status'] == 'INCONCLUSIVE'


def test_cutoff_prefix_exact_including_missing_masks():
    p, r, x, m, pit, q = panels()
    r.iloc[5, 0] = np.nan
    full = signed_states(p, r)
    prefix = signed_states(p.loc[:'2024-09-30'], r.loc[:'2024-09-30'])
    for name in full:
        pd.testing.assert_frame_equal(full[name].loc[:'2024-09-30'], prefix[name])


def test_unknown_membership_and_invalid_pressure_fail():
    p, r, x, m, pit, q = panels()
    q = q.astype(object)
    q.iloc[0, 0] = None
    with pytest.raises(ValueError, match='unknown'):
        support_check(p, r, x, m, pit, q, start=p.index[0], end=p.index[-1])
    p.iloc[0, 0] = 2
    with pytest.raises(ValueError, match='range'):
        support_check(p, r, x, m, pit, pit, start=p.index[0], end=p.index[-1])


def test_frozen_design_is_one_shared_query_three_explicit_comparisons_no_execution():
    contract = diagnostic_contract()
    assert contract['budgets']['authorized_this_task_label_queries'] == 0
    assert contract['budgets']['future_shared_training_label_queries_cap'] == 1
    assert contract['budgets']['registered_statistical_comparisons'] == 3
    assert len(contract['co_required_statistics']) == contract['inference']['family_size'] == 3
    assert contract['label']['last_signal'] == '2025-06-26'
    assert SUPPORT_RULE['min_assets_per_state'] == 5
