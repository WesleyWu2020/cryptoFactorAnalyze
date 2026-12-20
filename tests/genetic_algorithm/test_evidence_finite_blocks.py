"""Final evidence must survive a second, finite-block small-sample check."""
import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.evidence import calibrate_evidence_gate, simultaneous_mean_gate


def test_ten_hypothesis_null_regression_without_relaxing_calibration():
    result = calibrate_evidence_gate(accounts_count=10, require_strong_control=False)
    assert result['familywise_null_detection_rate'] <= result['null_tolerance']
    assert result['null_tolerance'] == pytest.approx(.1153834841531101)
    assert result['settings']['alpha'] == .05
    assert result['finite_block_guard']['enabled']


def test_guard_only_tightens_bootstrap_and_preserves_exact_duplicate_hypotheses():
    rng = np.random.default_rng(11)
    dates = pd.date_range('2025-01-01', periods=88)
    accounts = {str(j): pd.Series(rng.normal(.0002, .004, 88), index=dates) for j in range(4)}
    result = simultaneous_mean_gate(accounts, repeats=199)
    duplicate = simultaneous_mean_gate({**accounts, 'copy': accounts['0'].copy()}, repeats=199)
    assert result['records']['0'] == duplicate['records']['0']
    for record in result['records'].values():
        assert record['adjusted_tail_probability'] >= record['bootstrap_tail_probability']
        assert record['adjusted_tail_probability'] >= record['group_t_adjusted_probability']
        if record['passed']:
            assert record['bootstrap_tail_probability'] <= .05
            assert record['group_t_adjusted_probability'] <= .05
    guard = result['finite_block_guard']
    assert guard['group_count'] == 8 and guard['degrees_of_freedom'] == 7
    assert sum(guard['group_sizes']) == 88
    assert guard['unique_hypotheses'] == 4


def test_constant_block_means_supply_no_guard_evidence():
    dates = pd.date_range('2025-01-01', periods=90)
    # Daily variation cannot justify a finite-block t test with zero between-block variation.
    series = pd.Series(np.tile([0., .004] * 5, 9), index=dates)
    result = simultaneous_mean_gate({'a': series}, repeats=199)
    record = result['records']['a']
    assert record['group_t_degenerate'] and not record['passed']
    assert record['group_t_adjusted_probability'] == 1.


def test_group_guard_uses_frozen_minimum_and_every_calendar_day():
    dates = pd.date_range('2025-01-01', periods=91)
    r = pd.Series(np.random.default_rng(5).normal(.003, .001, 91), index=dates)
    ordinary = simultaneous_mean_gate({'a': r}, repeats=199)
    shifted = simultaneous_mean_gate({'a': r + .002}, minimums={'a': .002}, repeats=199)
    assert shifted['finite_block_guard']['group_sizes'] == [11] + [10] * 8
    assert ordinary['records']['a']['group_t_adjusted_probability'] == pytest.approx(
        shifted['records']['a']['group_t_adjusted_probability'])
    assert ordinary['records']['a']['passed'] and shifted['records']['a']['passed']
