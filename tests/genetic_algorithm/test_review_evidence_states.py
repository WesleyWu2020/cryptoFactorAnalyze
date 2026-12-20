"""Distinguish unavailable evidence from a measured pass."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, STAGES, Stage
from Genetic_Algorithm.cost_fitness import funding_adverse_evidence
from Genetic_Algorithm.data import load_stage
from Genetic_Algorithm.expression import Node
from Genetic_Algorithm.incremental import parameter_stability
from Genetic_Algorithm.selection import select_validation


def test_window_free_parameter_check_is_not_a_measured_pass():
    result = parameter_stability(Node('close'), 1, SimpleNamespace(stage=STAGES['validation']),
                                 SearchConfig(fitness_mode='all_costs_sharpe'))
    assert result['status'] == 'not_applicable'
    assert result['applicable'] is False and result['passed'] is None
    assert result['variants'] == [] and result['positive_fraction'] is None


def test_validation_allows_explicitly_inapplicable_parameters_but_rejects_unverified():
    cfg = SearchConfig(fitness_mode='all_costs_sharpe', validation_parameter_stability=True)
    candidate = {'expression_id': 'candidate', 'training_direction': 1, 'direction': 1, 'complexity': 1}
    base = {'direction': 1, 'day_coverage': 1., 'cell_coverage': 1.,
            'quarter_valid_days': {f'Q{i}': 60 for i in range(1, 5)},
            'all_costs_cumulative_return': .2, 'net_sharpe': 2., 'turnover': .1}
    check = parameter_stability(Node('close'), 1, SimpleNamespace(stage=STAGES['validation']), cfg)
    assert len(select_validation([candidate], {'candidate': {**base, 'parameter_stability': check}}, cfg).accepted) == 1
    missing = {**check, 'status': 'unverified'}
    assert not select_validation([candidate], {'candidate': {**base, 'parameter_stability': missing}}, cfg).accepted


@pytest.mark.parametrize('funded,status,passed,days', [
    ([.01, .02], 'unverified', False, 0),
    ([.009, .02], 'passed', True, 1),
    ([-.5, .02], 'failed', False, 1),
])
def test_funding_requires_an_observed_adverse_date(funded, status, passed, days):
    dual = {'trading_net': {'returns': pd.Series([.01, .02])},
            'all_costs': {'returns': pd.Series(funded)}}
    result = funding_adverse_evidence(dual, SearchConfig())
    assert result['status'] == status and result['passed'] is passed and result['days'] == days
    if not days:
        assert result['funded_return'] is None
        assert result['reasons'] == ['no observed adverse-funding dates']


@pytest.mark.parametrize('hold', [1, 3, 5])
def test_exposure_purges_labels_by_execution_exit(gp_h5, monkeypatch, hold):
    from Genetic_Algorithm import exposure as ex
    stage = Stage('validation', '2025-01-01', '2025-03-31')
    data = load_stage(gp_h5, stage, 0, ['close'], include_accounting=True)
    rng = np.random.default_rng(37)
    style = pd.DataFrame(rng.normal(size=data.opens.shape), index=data.opens.index, columns=data.opens.columns)
    alpha = style + pd.DataFrame(rng.normal(size=style.shape), index=style.index, columns=style.columns)
    # Dense labels isolate the boundary purge from make_labels' own missing tail.
    monkeypatch.setattr(ex, 'make_labels', lambda opens, h: opens * 0 + 1.)
    seen = []
    def capture(values, labels, direction, min_pairs):
        seen.append(labels)
        return {'days': int(labels.notna().any(axis=1).sum()), 'mean': 0.}
    monkeypatch.setattr(ex, '_directed_ic', capture)
    cfg = SearchConfig(fitness_mode='all_costs_sharpe', n_groups=5, hold_days=hold,
                       exposure_residual_mode='diagnostic', min_quarter_days=20)
    result = ex.assess_exposure_residual(alpha, data, cfg, 1, {'style': style})
    expected = stage.end - pd.Timedelta(days=1 + hold)
    assert len(seen) == 2
    assert all(frame.dropna(how='all').index[-1] == expected for frame in seen)
    assert result['last_eligible_signal'] == expected.date().isoformat()
