import hashlib
import json
from pathlib import Path

import pytest

from Genetic_Algorithm.export import _ast_payload
from Genetic_Algorithm.daily_intraday.expression import expression_hash
from Genetic_Algorithm.pressure_response import MECHANISM_CARD, research_bank
from Genetic_Algorithm.pressure_response_experiment import load_design, run_experiment


def design(tmp_path):
    base = Path('Genetic_Algorithm/configs/pressure_response_3d_study.json')
    sources = ['Genetic_Algorithm/pressure_response.py', 'Genetic_Algorithm/pressure_response_experiment.py',
               'factor_common/data_provider.py']
    data = {'kind': 'pressure_response_finite_training_v1', 'frozen_at': '2026-11-01T22:40:00+08:00', 'base_config': base.name,
        'base_config_sha256': hashlib.sha256(base.read_bytes()).hexdigest(), 'stop_after_training': True,
        'total_backtest_limit': 256, 'engine_hashes': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
        'mechanism_card': MECHANISM_CARD,
        'candidate_bank': {name: {'expression_id': expression_hash(tree), 'ast': _ast_payload(tree)}
                           for name, tree in research_bank().items()}}
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(data))
    return path, data


def test_five_member_bank_has_no_breeding_or_later_stage_access(tmp_path):
    path, _ = design(tmp_path)
    _, config, arms = load_design(path)
    assert list(arms) == ['pressure_response_fixed']
    assert config.search_strategy == 'baseline' and config.generations == 1
    assert not config.demand_feedback_reserve
    assert config.hold_days == 3 and config.n_groups == 5
    assert config.research_stage_plan.training_stage.end.strftime('%Y-%m-%d') == '2025-06-30'


@pytest.mark.parametrize('change', ['bank', 'direction', 'budget', 'stop', 'source', 'path'])
def test_frozen_changes_rejected_before_market_access(tmp_path, change):
    path, data = design(tmp_path)
    if change == 'bank': data['candidate_bank'].pop('response')
    elif change == 'direction': data['mechanism_card'] = {**data['mechanism_card'], 'expected_raw_direction': -1}
    elif change == 'budget': data['total_backtest_limit'] = 512
    elif change == 'stop': data['stop_after_training'] = False
    elif change == 'source': data['engine_hashes']['factor_common/data_provider.py'] = '0' * 64
    else: data['base_config'] = '../pressure_response_3d_study.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError): load_design(path)


def test_live_workspace_cannot_start_market_study(tmp_path):
    path, _ = design(tmp_path)
    with pytest.raises(ValueError, match='private runtime'):
        run_experiment(tmp_path / 'unread.h5', tmp_path / 'never_created', path)
    assert not (tmp_path / 'never_created').exists()
