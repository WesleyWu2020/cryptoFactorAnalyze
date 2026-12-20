"""Tests for the Route-A within-group labels and pairwise ranking."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ML_factor_mining.residual_targets import (
    build_pairs, fit_pairwise, forward_returns, group_labels, map_pool_targets,
    pool_order, score_pairwise, within_group_ic,
)


def panel_frame(dates, names, values):
    return pd.DataFrame(values, index=pd.DatetimeIndex(dates, name='date'), columns=names)


def test_forward_returns_enters_next_open_and_exits_after_horizon():
    dates = pd.date_range('2024-01-01', periods=6, name='date')
    opens = panel_frame(dates, ['A'], np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]))
    fwd, entry, exit_ = forward_returns(opens, 3)
    # Signal on 2024-01-01 buys the 01-02 open and sells the 01-05 open.
    assert fwd.loc[dates[0], 'A'] == pytest.approx(5.0 / 2.0 - 1.0)
    assert entry.loc[dates[0]] == dates[1]
    assert exit_.loc[dates[0]] == dates[4]
    # The last three signal dates have no exit price and must not be labelled.
    assert fwd.loc[dates[3]:, 'A'].isna().all()


def test_forward_returns_rejects_nonpositive_prices():
    dates = pd.date_range('2024-01-01', periods=5, name='date')
    opens = panel_frame(dates, ['A'], np.array([[1.0], [0.0], [3.0], [4.0], [5.0]]))
    fwd, _, _ = forward_returns(opens, 1)
    assert fwd.loc[dates[0], 'A'] != fwd.loc[dates[0], 'A']  # NaN, not zero


def test_group_labels_are_within_group_percentiles():
    dates = pd.date_range('2024-01-01', periods=1, name='date')
    names = [f'N{i}' for i in range(10)]
    base = panel_frame(dates, names, np.arange(10, dtype=float).reshape(1, -1))
    # Forward return inversely related to the baseline: the bottom group wins.
    fwd = panel_frame(dates, names, -np.arange(10, dtype=float).reshape(1, -1))
    entry = pd.Series(dates, index=dates)
    exit_ = pd.Series(dates, index=dates)
    labelled = group_labels(base, fwd, entry, exit_, n_groups=5)
    row = labelled.labels.loc[dates[0]].dropna()
    assert len(row) == 10
    # Each quintile is a two-name group, so the within-group spread is +-0.5.
    assert labelled.groups.loc[dates[0], 'N0'] == 1
    assert labelled.groups.loc[dates[0], 'N9'] == 5
    for group_id in range(1, 6):
        members = labelled.groups.loc[dates[0]].eq(group_id)
        assert sorted(row[members].round(6)) == pytest.approx([-0.5, 0.5])


def test_group_labels_skip_missing_forward_returns():
    dates = pd.date_range('2024-01-01', periods=1, name='date')
    names = [f'N{i}' for i in range(6)]
    base = panel_frame(dates, names, np.arange(6, dtype=float).reshape(1, -1))
    values = np.arange(6, dtype=float).reshape(1, -1)
    values[0, 2] = np.nan
    fwd = panel_frame(dates, names, values)
    entry = pd.Series(dates, index=dates)
    exit_ = pd.Series(dates, index=dates)
    labelled = group_labels(base, fwd, entry, exit_, n_groups=3)
    assert np.isnan(labelled.labels.loc[dates[0], 'N2'])
    # N2's group ends up with a single labelled member, so it is dropped too.
    assert labelled.labels.loc[dates[0]].notna().sum() == 4
    assert np.isnan(labelled.labels.loc[dates[0], 'N3'])


def pairs_frame(X, labels, groups):
    return build_pairs(X, labels, groups, min_group_names=3)


def canonical(deltas, targets):
    # A pair may be emitted as (x_better - x_worse, 1) or (x_worse - x_better, 0).
    # Both encode the same constraint, so normalise to "better minus worse".
    sign = 2.0 * targets - 1.0
    rows = np.round(deltas * sign[:, None], 10)
    return sorted(map(tuple, rows.tolist()))


def test_build_pairs_is_invariant_to_instrument_order():
    dates = pd.date_range('2024-01-01', periods=2, name='date')
    names = [f'N{i}' for i in range(8)]
    rng = np.random.default_rng(7)
    index = pd.MultiIndex.from_product([dates, names], names=['date', 'instrument'])
    X = pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=['f1', 'f2'])
    raw = rng.normal(size=(2, 8))
    labels = panel_frame(dates, names, raw)
    base = panel_frame(dates, names, np.arange(8, dtype=float).reshape(1, -1).repeat(2, 0))
    groups, _ = __import__('factor_common.grouping', fromlist=['assign_groups']).assign_groups(base, 2)

    first = pairs_frame(X, labels, groups)
    shuffled = names[::-1]
    X2 = X.reindex(pd.MultiIndex.from_product([dates, shuffled], names=['date', 'instrument']))
    second = pairs_frame(X2, labels[shuffled], groups[shuffled])
    assert canonical(first[0], first[1]) == canonical(second[0], second[1])


def test_build_pairs_drops_near_ties():
    dates = pd.date_range('2024-01-01', periods=1, name='date')
    names = ['A', 'B', 'C']
    index = pd.MultiIndex.from_product([dates, names], names=['date', 'instrument'])
    X = pd.DataFrame([[1.0], [2.0], [3.0]], index=index, columns=['f1'])
    labels = panel_frame(dates, names, [[0.10, 0.11, 0.90]])
    groups = panel_frame(dates, names, [[1.0, 1.0, 1.0]])
    deltas, targets, stats = build_pairs(X, labels, groups, min_group_names=2)
    # Gaps are 0.01, 0.80, 0.79; the median is 0.79, so only the large gaps stay.
    assert len(targets) == 1
    assert stats.pairs.iloc[0] == 1


def test_fit_pairwise_recovers_a_known_direction():
    rng = np.random.default_rng(11)
    deltas, targets = [], []
    for _ in range(4000):
        x = rng.normal(size=3)
        value = 3.0 * x[0] - 2.0 * x[1]
        deltas.append(x)
        targets.append(int(rng.random() < 1.0 / (1.0 + np.exp(-value))))
    model = fit_pairwise(np.asarray(deltas), np.asarray(targets), C=1.0)
    coef = model.coef_.reshape(-1)
    assert coef[0] > 0.6 and coef[1] < -0.4


def test_score_pairwise_is_the_linear_score():
    class Model:
        coef_ = np.array([1.5, -0.5])

    index = pd.MultiIndex.from_product([pd.date_range('2024-01-01', periods=1),
                                        ['A', 'B']], names=['date', 'instrument'])
    X = pd.DataFrame([[2.0, 1.0], [0.0, 0.0]], index=index, columns=['f1', 'f2'])
    score = score_pairwise(Model(), X)
    assert score.loc[('2024-01-01', 'A')] == pytest.approx(2.5)
    assert score.loc[('2024-01-01', 'B')] == pytest.approx(0.0)


def test_within_group_ic_detects_a_perfect_within_group_ranking():
    dates = pd.date_range('2024-01-01', periods=1, name='date')
    names = [f'N{i}' for i in range(10)]
    values = np.arange(10, dtype=float).reshape(1, -1)
    scores = panel_frame(dates, names, values)
    labels = panel_frame(dates, names, values)
    groups = panel_frame(dates, names, np.repeat(np.arange(1, 6), 2).reshape(1, -1).astype(float))
    ic, cells = within_group_ic(scores, labels, groups, min_names=2)
    assert cells == 5
    assert ic == pytest.approx(1.0)


def promotion_fixture():
    dates = pd.date_range('2024-01-01', periods=1, name='date')
    names = [f'N{i:02d}' for i in range(20)]
    base = panel_frame(dates, names, np.arange(20, dtype=float).reshape(1, -1))
    groups = panel_frame(dates, names, np.repeat(np.arange(1, 6), 4).reshape(1, -1).astype(float))
    weights = np.zeros((1, 20))
    weights[0, -4:] = 0.025     # baseline long leg: the top quintile
    weights[0, :4] = -0.025     # baseline short leg: the bottom quintile
    targets = panel_frame(dates, names, weights)
    # Inside-group fastest in the 4th quintile, middle of the 5th.
    increment = panel_frame(dates, names, np.zeros((1, 20)))
    increment.iloc[0, 12:16] = [1.0, 2.0, 3.0, 4.0]
    increment.iloc[0, 16:20] = [-1.0, -0.5, 0.0, 0.5]
    return dates, names, base, groups, targets, increment


def test_map_pool_targets_with_zero_increment_reproduces_the_baseline():
    dates, names, base, groups, targets, _ = promotion_fixture()
    control = map_pool_targets(targets, base, None, groups)
    pd.testing.assert_frame_equal(control, targets, check_exact=True)


def test_map_pool_targets_promotes_a_strong_fourth_quintile_name():
    dates, names, base, groups, targets, increment = promotion_fixture()
    mapped = map_pool_targets(targets, base, increment, groups)
    base_long = set(targets.loc[dates[0]].index[targets.loc[dates[0]] > 0])
    new_long = set(mapped.loc[dates[0]].index[mapped.loc[dates[0]] > 0])
    assert new_long != base_long
    assert 'N15' in new_long          # 4th quintile, best inside its group
    assert 'N18' in new_long          # 5th quintile, best inside its group
    assert 'N16' in base_long and 'N16' not in new_long
    # Exposure shape is untouched: same leg size, same per-name magnitude.
    assert len(new_long) == len(base_long)
    assert mapped.loc[dates[0]].abs().sum() == pytest.approx(targets.loc[dates[0]].abs().sum())


def test_pool_order_never_returns_names_outside_the_pool():
    dates, names, base, groups, targets, increment = promotion_fixture()
    pool = list(names[12:])
    ordered = pool_order(base.loc[dates[0]], increment.loc[dates[0]], groups.loc[dates[0]], pool, +1)
    assert set(ordered) == set(pool)
