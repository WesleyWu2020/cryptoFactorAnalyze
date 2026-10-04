from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ML_factor_mining.comparison import choose, execution_fold, feature_panel, prepare, score_targets
from ML_factor_mining.config import Config
from daily_pipeline.config import load_strategy_config
from factor_common.profiles import resolve_profile
from portfolio.walkforward_data import ResearchPanel


def panel_fixture():
    dates = pd.date_range('2024-01-01', '2025-04-15', name='date')
    columns = [f'C{i}' for i in range(30)]
    rng = np.random.default_rng(7)
    values = {f'F{i}': pd.DataFrame(rng.normal(size=(len(dates), 30)), index=dates, columns=columns)
              for i in range(7)}
    opens = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .01, (len(dates), 30)), axis=0)),
                         index=dates, columns=columns)
    strategy = load_strategy_config('daily_pipeline/configs/portfolio_composite_daily1.json')
    profile = resolve_profile('perp_1d', {'n_groups': 5, 'gross_exposure': .5, 'rebalance_days': 1})
    return ResearchPanel(strategy, profile, values, values, opens, pd.DataFrame({'funding_time': pd.to_datetime([], utc=True)}),
                         pd.DataFrame(index=pd.MultiIndex.from_product([dates, columns], names=['date', 'instrument'])),
                         opens * np.nan, {})


def test_selectors_can_choose_different_candidates_from_identical_records():
    records = [dict(candidate_id='ic', status='valid', mean_rank_ic=.08, net_sharpe=.5),
               dict(candidate_id='sr', status='valid', mean_rank_ic=.03, net_sharpe=2.)]
    assert str(choose(records, 'rankic')[0]) == 'ic'
    assert str(choose(records, 'sharpe')[0]) == 'sr'
    with pytest.raises(ValueError):
        choose(records, 'unknown')


def test_training_purges_labels_and_ignores_future_prices_and_features():
    panel = panel_fixture()
    fold = execution_fold({'effective_date': '2025-04-01', 'train_start': '2024-01-01', 'test_end': '2025-06-30'})
    assert fold.retrain_at == pd.Timestamp('2025-03-31')
    assert fold.validation_start == pd.Timestamp('2024-12-31')
    config = Config(holding_days=1)
    X, targets, rows, _, audit = prepare(panel, fold, config)
    assert targets.loc[rows['fit'], 'exit_date'].max() < fold.validation_start
    assert targets.loc[rows['refit'], 'exit_date'].max() <= pd.Timestamp('2025-03-30')
    changed = replace(panel, values={k: v.copy() for k, v in panel.values.items()},
                      standardized={k: v.copy() for k, v in panel.values.items()}, opens=panel.opens.copy())
    changed.opens.loc['2025-03-31':] *= 100
    for values in changed.values.values():
        values.loc['2025-03-31':] *= -100
    other_X, other_targets, other_rows, _, other_audit = prepare(changed, fold, config)
    pd.testing.assert_frame_equal(X, other_X)
    pd.testing.assert_frame_equal(targets, other_targets)
    assert audit == other_audit
    assert all(rows[k].equals(other_rows[k]) for k in rows)


def test_pool_is_intersection_and_feature_prefix_is_causal():
    panel = panel_fixture()
    cutoff = pd.Timestamp('2024-08-01')
    panel.values['F0'].loc['2024-04-01', 'C0'] = np.nan
    full, common = feature_panel(panel)
    assert not common.loc['2024-04-01', 'C0']
    assert (pd.Timestamp('2024-04-01'), 'C0') not in full.index
    prefix, _ = feature_panel(panel.slice('2024-01-01', cutoff))
    pd.testing.assert_frame_equal(full.loc[:cutoff], prefix)


def test_score_targets_obey_original_risk_budget_and_pool():
    panel = panel_fixture()
    panel.values['F0'].loc[:, 'C0'] = np.nan
    scores = pd.DataFrame(np.tile(np.arange(30), (len(panel.opens), 1)), index=panel.opens.index, columns=panel.opens.columns)
    targets, _, _ = score_targets(panel, scores)
    assert targets.C0.eq(0).all()
    assert targets.abs().sum(axis=1).le(.5 + 1e-12).all()
    assert targets.clip(lower=0).sum(axis=1).le(.25 + 1e-12).all()
    assert targets.clip(upper=0).abs().sum(axis=1).le(.25 + 1e-12).all()
    assert targets.abs().max(axis=1).le(.05 + 1e-12).all()


def test_extended_missing_features_do_not_change_pool_or_training_labels():
    panel = panel_fixture()
    frame, _ = feature_panel(panel)
    extended = frame.copy()
    extended['extra'] = frame.F0 * frame.F1
    extended.loc[extended.index.get_level_values('date') >= '2024-08-01', 'extra'] = np.nan
    fold = execution_fold({'effective_date': '2025-01-01', 'train_start': '2024-01-01', 'test_end': '2025-03-31'})
    config = Config(holding_days=1)
    _, baseline_labels, baseline_rows, _, _ = prepare(panel, fold, config)
    _, labels, rows, mapping, _ = prepare(panel, fold, config, extended)
    assert 'extra' not in mapping.factors  # <90% fit coverage; never use future coverage.
    pd.testing.assert_frame_equal(labels, baseline_labels)
    assert all(rows[k].equals(baseline_rows[k]) for k in rows)
    changed = extended.copy()
    changed.loc[changed.index.get_level_values('date') >= fold.validation_start, 'extra'] = 100
    _, _, _, other_mapping, _ = prepare(panel, fold, config, changed)
    assert mapping.factors == other_mapping.factors


def test_extended_features_are_used_and_seven_input_control_is_exact():
    panel = panel_fixture()
    frame, _ = feature_panel(panel)
    fold = execution_fold({'effective_date': '2025-04-01', 'train_start': '2024-01-01', 'test_end': '2025-06-30'})
    config = Config(holding_days=1)
    normal = prepare(panel, fold, config)
    supplied = prepare(panel, fold, config, frame)
    pd.testing.assert_frame_equal(normal[0], supplied[0])
    assert normal[-1] == supplied[-1]
    frame['extra'] = frame.F0 * frame.F1
    X, _, _, mapping, _ = prepare(panel, fold, config, frame)
    assert 'extra' in mapping.factors
    assert 'extra' in X.columns
