import hashlib
import json
from pathlib import Path

import pytest

from Genetic_Algorithm.search_budget import accounting_budget, backtest_total_limit, BacktestBudgetExhausted
from Genetic_Algorithm.telemetry_training_experiment import load_design


def design(tmp_path):
    base=Path('Genetic_Algorithm/configs/cold_start_discovery_3d_library.json')
    source='Genetic_Algorithm/telemetry_training_experiment.py'
    raw={'kind':'training_telemetry_pilot_v1','base_config':base.name,
         'base_config_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),
         'seed':42001,'search_backtest_budget':128,'total_backtest_limit':512,
         'search_evaluation_budget':1024,'generations':32,
         'record_training_telemetry':True,'stop_after_training':True,
         'engine_hashes':{source:hashlib.sha256(Path(source).read_bytes()).hexdigest()}}
    path=tmp_path/'design.json';path.write_text(json.dumps(raw));return path,raw


def test_pilot_has_one_seed_and_original_cost_grammar_and_state_rules(tmp_path):
    path,raw=design(tmp_path)
    _,base,configs=load_design(path)
    assert list(configs)==['fixed_baselines','random_s42001','genetic_s42001']
    assert all(c.seed==42001 and c.search_backtest_budget==128 for c in configs.values())
    assert all(c.hold_days==3 and c.n_groups==5 for c in configs.values())
    assert base.research_stage_plan.scoring_end=='2025-06-30'
    assert configs['genetic_s42001'].route_aware_parent_budget
    assert configs['genetic_s42001'].pair_discovery_budget_fraction==.2
    assert configs['random_s42001'].pair_discovery_budget_fraction==0


@pytest.mark.parametrize('key,value',[('seed',42002),('record_training_telemetry',False),
    ('stop_after_training',False),('total_backtest_limit',1024),('search_backtest_budget',512),
    ('engine_hashes',{'Genetic_Algorithm/telemetry_training_experiment.py':'0'*64})])
def test_pilot_rejects_unfrozen_changes_before_loading_data(tmp_path,key,value):
    path,raw=design(tmp_path);raw[key]=value;path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):load_design(path)


def test_total_budget_includes_preparation_and_restores_legacy_scope():
    data=object()
    with backtest_total_limit(4), accounting_budget(data,128,separate_preparation=True) as budget:
        budget.preparing=True
        for _ in range(3):budget.charge()
        budget.preparing=False;budget.charge()
        assert budget.used==1 and budget.preparation_used==3
        assert not budget.can_afford(1) and budget.report()['total_remaining']==0
        with pytest.raises(BacktestBudgetExhausted):budget.charge()
    with accounting_budget(data,128,separate_preparation=True) as old:
        assert old.total_limit is None and 'total_limit' not in old.report()


def test_explicit_preparation_limit_is_independent_of_search_budget():
    with backtest_total_limit(7, preparation_limit=2), accounting_budget(
            object(), 5, separate_preparation=True) as budget:
        budget.preparing = True
        budget.charge()
        budget.charge()
        with pytest.raises(BacktestBudgetExhausted):
            budget.charge()
        budget.preparing = False
        for _ in range(5):
            budget.charge()
        assert budget.used == 5 and budget.preparation_used == 2
    with accounting_budget(object(), 5, separate_preparation=True) as budget:
        assert budget.preparation_limit == 4096
