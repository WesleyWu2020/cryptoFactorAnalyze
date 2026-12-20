import hashlib
import json
from pathlib import Path
import pytest
from Genetic_Algorithm import tail_ab_experiment as experiment


def fixture_design(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    config = 'Genetic_Algorithm/configs/demand_reserve_3d_library.json'
    target = tmp_path / config
    target.parent.mkdir(parents=True)
    target.write_bytes((repo / config).read_bytes())
    monkeypatch.setattr(experiment, '__file__', str(tmp_path / 'Genetic_Algorithm/tail_ab_experiment.py'))
    d = dict(kind='ga_tail_only_ab_v1', order=['legacy','tail'], seed=42001,
        search_cap_per_arm=128, total_cap_per_arm=512, aggregate_physical_cap=1024,
        generations=32, evaluation_cap=1024, stop_after_training=True,
        common_hashes={config: hashlib.sha256(target.read_bytes()).hexdigest()},
        variant_hashes={'legacy': {}, 'tail': {}})
    path = tmp_path / 'design.json'
    path.write_text(json.dumps(d))
    return d, path


def test_common_config_preserves_required_features(tmp_path, monkeypatch):
    _, path = fixture_design(tmp_path, monkeypatch)
    _, cfg = experiment.load_design(path, 'legacy')
    assert cfg.raw_account_reuse and cfg.demand_feedback_reserve and cfg.route_aware_parent_budget
    assert cfg.hold_days == 3 and cfg.n_groups == 5
    assert cfg.search_backtest_budget == 128 and cfg.search_evaluation_budget == 1024
    assert cfg.research_stage_plan.scoring_end == '2025-06-30'
    assert experiment.load_design(path, 'tail')[1] == cfg


@pytest.mark.parametrize('field,value', [('seed',49),('search_cap_per_arm',129),('total_cap_per_arm',513),
    ('aggregate_physical_cap',1025),('order',['tail','legacy']),('stop_after_training',False)])
def test_frozen_budget_order_and_calendar_controls(tmp_path, monkeypatch, field, value):
    d, path = fixture_design(tmp_path, monkeypatch)
    d[field] = value
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        experiment.load_design(path, 'tail')


def test_common_source_tamper_refused(tmp_path, monkeypatch):
    d, path = fixture_design(tmp_path, monkeypatch)
    d['common_hashes'][next(iter(d['common_hashes']))] = '0'*64
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match='source changed'):
        experiment.load_design(path, 'legacy')
