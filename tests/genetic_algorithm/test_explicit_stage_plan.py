"""Exclusive calendar roles and five-quarter training authorization."""
from dataclasses import FrozenInstanceError, asdict, replace
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import (ExplicitStagePlan, SearchConfig, Stage,
    explicit_research_stage_plan, load_config, require_research_training)
from Genetic_Algorithm import cost_fitness, walk_forward


def plan_dict():
    return dict(calibration_start="2024-04-01", calibration_end="2024-06-30",
        scoring_start="2024-07-01", scoring_end="2025-06-30",
        screening_start="2025-07-01", screening_end="2025-09-30",
        independent_start="2025-10-01", independent_end="2025-12-31")


def configured(**changes):
    return replace(load_config("Genetic_Algorithm/configs/coverage_parent_pools_3d_library.json"),
        research_stage_plan=plan_dict(), **changes)


def test_plan_is_frozen_json_reloadable_and_has_exclusive_roles():
    cfg = configured(bounded_pareto_progress=True)
    plan = explicit_research_stage_plan(cfg)
    assert isinstance(plan, ExplicitStagePlan)
    assert plan.asdict() == plan_dict()
    assert SearchConfig(**json.loads(json.dumps(asdict(cfg)))) == cfg
    with pytest.raises(FrozenInstanceError):
        plan.independent_start = "2025-07-01"
    assert plan.training_stage == Stage("walk_forward_train", "2024-04-01", "2025-06-30")
    assert plan.calibration_stage.end < plan.scoring_stage.start
    assert plan.scoring_stage.end < plan.screening_stage.start
    assert plan.screening_stage.end < plan.independent_stage.start
    assert plan.independent_stage.name == "walk_forward_promotion"
    assert plan.screening_stage.name == "walk_forward_validation"
    assert cfg.training_min_state_days == 45
    assert cfg.temporal_state_min_days == 30 and cfg.temporal_state_min_blocks == 2


@pytest.mark.parametrize("changes, message", [
    ({"calibration_start": "2024-04-02"}, "calibration requires"),
    ({"calibration_end": "2024-09-30"}, "calibration requires"),
    ({"scoring_end": "2025-03-31"}, "scoring requires"),
    ({"screening_start": "2025-04-01", "screening_end": "2025-06-30"}, "non-overlapping"),
    ({"screening_start": "2025-10-01", "screening_end": "2025-12-31"}, "non-overlapping"),
    ({"independent_start": "2026-01-01", "independent_end": "2026-03-31"}, "non-overlapping"),
    ({"calibration_start": "2024-04-01 01:00:00"}, "calendar date"),
    ({"calibration_start": "2024-04-01T00:00:00Z"}, "calendar date"),
    ({"calibration_start": "NaT"}, "calendar date"),
])
def test_bad_calendar_boundaries_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        ExplicitStagePlan(**(plan_dict() | changes))


def test_complete_calendar_may_not_reach_2026():
    shifted = {key: str((pd.Timestamp(value).to_period("Q") + 1).start_time.date()
                       if key.endswith("start") else
                       (pd.Timestamp(value).to_period("Q") + 1).end_time.date())
               for key, value in plan_dict().items()}
    with pytest.raises(ValueError, match="cannot access 2026"):
        ExplicitStagePlan(**shifted)


def test_plan_requires_state_preflight_and_bounded_reward_requires_library():
    with pytest.raises(ValueError, match="research_stage_plan requires"):
        SearchConfig(research_stage_plan=plan_dict())
    with pytest.raises(TypeError, match="bounded_pareto_progress must be boolean"):
        SearchConfig(bounded_pareto_progress=1)
    with pytest.raises(ValueError, match="bounded_pareto_progress requires"):
        SearchConfig(bounded_pareto_progress=True)
    base = load_config("Genetic_Algorithm/configs/coverage_parent_pools_3d_library.json")
    with pytest.raises(ValueError, match="bounded_pareto_progress requires"):
        replace(base, bounded_pareto_progress=True, reference_factor=None)


def test_training_authorization_matches_exact_frozen_calendar():
    cfg = configured()
    plan = cfg.research_stage_plan
    require_research_training(plan.training_stage, cfg)
    for stage in (plan.scoring_stage, plan.screening_stage, plan.independent_stage,
                  Stage("walk_forward_train", "2024-01-01", "2024-12-31"),
                  Stage("walk_forward_train", "2024-04-01", "2025-03-31")):
        with pytest.raises(ValueError, match="frozen explicit stage plan"):
            require_research_training(stage, cfg)
    with pytest.raises(ValueError, match="four complete"):
        require_research_training(plan.training_stage, replace(cfg, research_stage_plan=None))
    require_research_training(Stage("walk_forward_train", "2024-04-01", "2025-03-31"),
                              replace(cfg, research_stage_plan=None))


def test_fold_helper_has_one_final_quarter_and_legacy_runner_fails_before_io(tmp_path):
    cfg = configured()
    p = cfg.research_stage_plan
    folds = walk_forward.configured_research_folds(cfg, "2025-10-01", "2025-12-31")
    assert folds == [(p.training_stage, p.screening_stage, p.independent_stage)]
    assert walk_forward.chronological_training_stages(p.training_stage, cfg) == (
        p.training_stage, p.independent_stage)
    with pytest.raises(ValueError, match="outer boundaries"):
        walk_forward.configured_research_folds(cfg, "2025-07-01", "2025-12-31")
    with pytest.raises(ValueError, match="training stage does not match"):
        walk_forward.chronological_training_stages(p.scoring_stage, cfg)
    with pytest.raises(ValueError, match="dedicated screening/joint-evidence"):
        walk_forward.run_chronological_walk_forward("missing.h5", tmp_path / "not_created", cfg,
            first_test_start="2025-10-01", last_test_end="2025-12-31")
    assert not (tmp_path / "not_created").exists()
    old = replace(cfg, research_stage_plan=None)
    assert walk_forward.configured_research_folds(old, "2025-07-01", "2025-12-31") == (
        walk_forward.fold_schedule("2025-07-01", "2025-12-31"))


def test_five_quarter_score_calibrates_first_quarter_and_only_scores_remaining_four(monkeypatch):
    cfg = configured()
    p = cfg.research_stage_plan
    dates = pd.date_range(p.training_stage.start, p.training_stage.end)
    values = pd.DataFrame(np.tile(np.arange(30, dtype=float), (len(dates), 1)), index=dates)
    data = SimpleNamespace(stage=p.training_stage, opens=values + 100,
        quality_eligible=values.notna(), audit={}, baseline_evidence={})
    monkeypatch.setattr(cost_fitness, "_daily_ic", lambda *args: pd.DataFrame({
        "date": dates, "rank_ic": np.where(dates < "2024-07-01", 1., -1.), "n_pairs": 30}))
    calls = []
    def evaluate(values, data, config, direction, start, end, **kwargs):
        calls.append((direction, start, end))
        raise ValueError("stopped after observing scoring boundaries")
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", evaluate)
    _, passed, reasons, direction, diagnostics = cost_fitness.score_all_costs(
        values, values, data, cfg, 1)
    assert not passed and "stopped after observing scoring boundaries" in reasons
    assert direction == 1 and diagnostics["calibration_quarter"] == "2024Q2"
    assert calls == [(1, p.scoring_stage.start, p.scoring_stage.end)]
    assert diagnostics["research_stage_plan"] == p.asdict()
    with pytest.raises(ValueError, match="four complete"):
        cost_fitness.score_all_costs(values, values, data, replace(cfg, research_stage_plan=None), 1)
    data.opens = data.opens.loc[data.opens.index.to_period("Q") != pd.Period("2024Q4")]
    with pytest.raises(ValueError, match="five complete"):
        cost_fitness.score_all_costs(values, values, data, cfg, 1)


def test_state_thresholds_stay_frozen_in_calibration_quarter():
    cfg = configured()
    dates = pd.date_range("2023-10-01", "2025-06-30")
    rng = np.random.default_rng(50)
    close = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, .01, (len(dates), 24)), axis=0)), index=dates)
    volume = pd.DataFrame(rng.lognormal(10, .8, close.shape), index=dates)
    data = SimpleNamespace(stage=cfg.research_stage_plan.training_stage,
        eligible=close.notna(), features={"close": close, "quote_volume": volume})
    before = cost_fitness.training_regime_context(data, cfg)
    changed_close, changed_volume = close.copy(), volume.copy()
    changed_close.loc["2024-07-01":] *= np.linspace(1, 30, len(changed_close.loc["2024-07-01":]))[:, None]
    changed_volume.loc["2024-07-01":] *= 100
    data.features = {"close": changed_close, "quote_volume": changed_volume}
    after = cost_fitness.training_regime_context(data, cfg)
    assert before["thresholds"] == after["thresholds"]
    assert before["calibration"] == {"start": "2024-04-01", "end": "2024-06-30"}
    for name in before["states"]:
        pd.testing.assert_series_equal(before["states"][name].loc[:"2024-06-30"],
                                       after["states"][name].loc[:"2024-06-30"])
