from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.diagnostic_experiment import comparison_configs, load_design, training_coverage_plan
from Genetic_Algorithm.walk_forward import fold_schedule

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / 'Genetic_Algorithm/configs/coverage_parent_research_20261023.json'


def test_default_configuration_keeps_historical_behavior():
    c = SearchConfig()
    assert not c.complete_state_coverage_preflight
    assert not c.separate_research_parent_pools
    assert c.state_coverage_policy == 'require_complete'


@pytest.mark.parametrize('changes', [
    {'complete_state_coverage_preflight': 1},
    {'separate_research_parent_pools': 1},
    {'state_coverage_policy': 'ignore'},
    {'complete_state_coverage_preflight': False},
    {'research_parent_repair_capacity': True},
    {'research_parent_repair_capacity': 3},
])
def test_bad_or_implicit_research_configuration_is_rejected(changes):
    _, c = load_design(DESIGN)
    with pytest.raises((TypeError, ValueError)):
        replace(c, **changes)


def test_parent_ablation_only_changes_the_breeding_policy():
    design, c = load_design(DESIGN)
    configs = comparison_configs(c, design)
    assert len(configs) == 10
    assert c.state_coverage_policy == 'research_only'
    for seed in design['seeds']:
        a = asdict(configs[f'genetic_s{seed}_b512'])
        b = asdict(configs[f'genetic_s{seed}_b512_legacy_parents'])
        assert {k for k in a if a[k] != b[k]} == {'separate_research_parent_pools'}
        assert a['complete_state_coverage_preflight'] and b['complete_state_coverage_preflight']
    assert all(c.hold_days == 3 and c.return_correlation_limit == .6 for c in configs.values())


def test_coverage_plan_never_loads_promotion_or_candidate_returns(monkeypatch):
    from Genetic_Algorithm import data, cost_fitness
    design, c = load_design(DESIGN)
    calls = []
    def load(h5, stage, warmup, fields, **kwargs):
        calls.append((stage, fields, kwargs))
        assert stage.end < pd.Timestamp('2025-04-01')
        assert fields == ('close', 'quote_volume') and kwargs['include_accounting'] is False
        return SimpleNamespace(stage=stage, opens=pd.DataFrame(index=pd.date_range(stage.start, stage.end)))
    monkeypatch.setattr(data, 'load_stage', load)
    monkeypatch.setattr(cost_fitness, 'training_regime_context', lambda *args: {})
    monkeypatch.setattr(cost_fitness, 'complete_state_coverage', lambda *args, **kwargs: {
        'certification_feasible': False, 'blocking_reasons': ['quarter coverage insufficient']})
    plan = training_coverage_plan('unused', c, fold_schedule(design['first_outer'], design['last_outer']))
    assert len(calls) == 2 and plan['classification'] == 'research_only'
    assert plan['certification_feasible'] is False
    assert plan['candidate_independent'] and not plan['uses_candidate_returns'] and not plan['uses_2026']
