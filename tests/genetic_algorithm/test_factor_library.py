"""Library admission, per-generation diversity and checked-only promotion."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, STAGES, load_config
from Genetic_Algorithm.cost_fitness import _training_reference_score, training_parameter_stability
from Genetic_Algorithm.evolution import Candidate, search
from Genetic_Algorithm.expression import Node, expression_hash
from Genetic_Algorithm.research import select_quality_diverse
from Genetic_Algorithm.selection import select_validation


def config(**overrides):
    options = dict(fitness_mode="all_costs_sharpe", n_groups=5,
                   training_reference_objective="similarity_only",
                   stability_mode="continuous_leave_best_out", layered_elites=True,
                   quality_diversity_elites=True, training_parameter_stability=True)
    options.update(overrides)
    return SearchConfig(**options)


def ledgers():
    index = pd.date_range("2024-04-01", periods=180)
    rng = np.random.default_rng(33)
    x = rng.normal(size=(180, 3))
    q, _ = np.linalg.qr(x - x.mean(axis=0))
    values = {"a": q[:, 0], "clone": q[:, 0],
              "b": .7 * q[:, 0] + np.sqrt(.51) * q[:, 1],
              "c": q[:, 2], "negative": -q[:, 0]}
    return {key: (pd.Series(value * .01 + .001, index=index),
                  pd.DataFrame({key: 1.}, index=index)) for key, value in values.items()}


def candidate(identifier, quality, *, eligible=True):
    return Candidate(Node("return_1d"), identifier, (quality, 1., -1), eligible=eligible, direction=1)


def test_library_config_requires_checked_continuous_elites():
    for override in [dict(layered_elites=False), dict(training_parameter_stability=False),
                     dict(stability_mode="legacy_quarters"),
                     dict(training_reference_objective="similarity_penalty")]:
        with pytest.raises(ValueError):
            config(**override)
    assert load_config("Genetic_Algorithm/configs/daily_5groups_factor_library.json").quality_diversity_elites


def test_similarity_only_never_penalizes_quality_or_demands_portfolio_improvement():
    c = config(reference_factor="064185107a8f267e")
    objective = (2., 1., -1)
    comparisons = [{"too_similar": False, "return_correlation": .4, "position_overlap": .3}]
    assert _training_reference_score(objective, comparisons, None, c, 1) == (objective, ())
    result = dict(direction=1, day_coverage=1., cell_coverage=1.,
                  quarter_valid_days={q: 90 for q in ("Q1", "Q2", "Q3", "Q4")},
                  all_costs_cumulative_return=.2, net_sharpe=1.7,
                  reference_similarity={"passed": True},
                  incremental={"passed": False, "reasons": ["portfolio Sharpe decreased"]})
    assert len(select_validation([candidate("a", 2.)], {"a": result}, c)) == 1
    result["reference_similarity"] = {"passed": False, "reasons": ["duplicate"]}
    assert not select_validation([candidate("a", 2.)], {"a": result}, c)


def test_similarity_only_evidence_does_not_construct_portfolio(monkeypatch):
    from Genetic_Algorithm import incremental
    data = ledgers()
    monkeypatch.setattr(incremental, "reference_evidence", lambda *a, **k: [
        dict(reference_id="reference", returns=data["a"][0], positions=data["a"][1])])
    monkeypatch.setattr(incremental, "net_summary", lambda *a: pytest.fail("portfolio evaluation"))
    result = incremental.similarity_evidence(*data["negative"], None, config())
    assert result["passed"] and result["mode"] == "similarity_only"
    assert not incremental.similarity_evidence(*data["clone"], None, config())["passed"]


def test_quality_diversity_keeps_stronger_representative_and_complementary_factor():
    items = [candidate("clone", 2.8), candidate("a", 3.), candidate("b", 2.9),
             candidate("c", 2.), candidate("noise", 50., eligible=False)]
    selected, evidence = select_quality_diverse(items, 2, ledgers(), {}, config())
    assert [c.expression_id for c in selected] == ["a", "c"]
    assert evidence["clone"]["reference_id"] == "a"
    assert evidence["c"]["novelty"] > evidence["b"]["novelty"]
    repeated, _ = select_quality_diverse(reversed(items), 2, ledgers(), {}, config())
    assert repeated == selected


def test_library_duplicates_are_rejected_but_negative_returns_are_retained():
    data = ledgers()
    picked, records = select_quality_diverse(
        [candidate("clone", 10.), candidate("negative", 2.)], 2, data,
        {"library_a": data["a"]}, config(),
    )
    assert [c.expression_id for c in picked] == ["negative"]
    assert records["clone"]["rejected"] == "library duplicate"
    assert records["negative"]["novelty"] == 1.


def test_continuous_parameter_checks_exclude_calibration_quarter(monkeypatch):
    from Genetic_Algorithm import evaluator, cost_fitness
    dates = pd.date_range("2024-01-01", "2024-12-31")
    data = SimpleNamespace(stage=STAGES["train"], features={}, eligible=None,
                           opens=pd.DataFrame(index=dates))
    monkeypatch.setattr(evaluator, "evaluate_tree", lambda *a, **k: data.opens)
    calls = []
    def evaluate(values, data, cfg, direction, start, end):
        assert direction == -1 and start == pd.Timestamp("2024-04-01")
        assert end == pd.Timestamp("2024-12-31")
        calls.append(start)
        return {"total_return": .2, "sharpe": 2.}, pd.Series(.001, index=dates[dates >= start])
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", evaluate)
    result = training_parameter_stability(Node("rolling_mean", (Node("close"),), window=10),
                                          -1, data, config(), {"total_return": .2, "sharpe": 2.})
    assert len(calls) == 2 and result["positive_fraction"] == 1.
    assert result["penalty_units"] == 0.
    assert result["period_start"] == "2024-04-01"


@pytest.mark.parametrize("neighbor_fraction,expected", [(1., 1), (.5, 0)])
def test_only_checked_robust_candidates_can_become_elites(monkeypatch, neighbor_fraction, expected):
    from Genetic_Algorithm import cost_fitness
    evidence = ledgers()
    data = SimpleNamespace(stage=STAGES["train"], opens=None, fitness_diagnostics={}, selection_evidence={})
    trees = tuple(Node("rolling_mean", (Node(name),), window=10)
                  for name in ("return_1d", "body_relative", "range_relative", "volume_relative_20"))
    names = {expression_hash(t): name for t, name in zip(trees, ["a", "b", "c", "negative"])}
    calls = []
    def evaluate(tree, *args):
        identifier = expression_hash(tree)
        data.selection_evidence[identifier] = evidence[names[identifier]]
        data.fitness_diagnostics[identifier] = {
            "scoring_period": {"total_return": .2, "sharpe": 2.},
            "full_training_period": {"total_return": 99., "sharpe": 99.},
        }
        return {"score": (10., 1., -2), "eligible": True, "direction": -1}
    def stability(tree, direction, data, cfg, baseline):
        assert baseline["sharpe"] == 2. and direction == -1
        calls.append(expression_hash(tree))
        return {"penalty_units": 8., "backtest_count": 2,
                "applicable": True, "positive_fraction": neighbor_fraction}
    monkeypatch.setattr(cost_fitness, "training_parameter_stability", stability)
    result = search(data, config(population=4, generations=1, initial_trees=trees,
                                 evaluate_candidate=evaluate, training_parameter_stability_top_k=1))
    assert len(calls) == 1
    assert len(result.candidates) == expected
    assert all(c.expression_id in calls and c.score[0] == 2. for c in result.candidates)
    assert result.generation_log[0]["pending_parameter_checks"] == 3
    assert result.research_diagnostics["quality_diversity"]["objectives"] == ["stability_adjusted_quality", "return_novelty"]


def test_validation_preserves_training_rank_instead_of_picking_validation_winner():
    items = [candidate("a", 2.), candidate("c", 1.)]
    base = dict(direction=1, day_coverage=1., cell_coverage=1.,
                quarter_valid_days={q: 90 for q in ("Q1", "Q2", "Q3", "Q4")},
                all_costs_cumulative_return=.2)
    result = select_validation(items, {"a": dict(base, net_sharpe=1.1), "c": dict(base, net_sharpe=9.)},
                               config(frozen_limit=1))
    assert [c.expression_id for c in result] == ["a"]


def test_next_generation_replaces_duplicate_with_more_robust_representative(monkeypatch):
    from Genetic_Algorithm import evolution, cost_fitness
    data = SimpleNamespace(stage=STAGES["train"], opens=None, fitness_diagnostics={}, selection_evidence={})
    trees = [Node("rolling_mean", (Node(name),), window=10)
             for name in ("return_1d", "body_relative", "range_relative", "taker_base_ratio")]
    ids = [expression_hash(t) for t in trees]
    base_quality = dict(zip(ids, [10., 1., 9., 2.]))
    penalties = dict(zip(ids, [5., 2., 0., 3.]))
    evidence = ledgers()
    assigned = dict(zip(ids, ["a", "b", "clone", "c"]))
    calls = []
    def evaluate(tree, *args):
        identifier = expression_hash(tree)
        data.selection_evidence[identifier] = evidence[assigned[identifier]]
        data.fitness_diagnostics[identifier] = {"scoring_period": {"total_return": .2, "sharpe": 2.}}
        return {"score": (base_quality[identifier], 1., -2), "direction": 1}
    def stability(tree, *args):
        identifier = expression_hash(tree)
        calls.append(identifier)
        return {"penalty_units": penalties[identifier], "backtest_count": 2,
                "applicable": True, "positive_fraction": 1.}
    monkeypatch.setattr(evolution, "_random_tree", lambda *a, **k: trees[2])
    monkeypatch.setattr(evolution, "_variation", lambda *a, **k: trees[3])
    monkeypatch.setattr(cost_fitness, "training_parameter_stability", stability)
    result = search(data, config(population=2, generations=2, initial_trees=tuple(trees[:2]),
                                 evaluate_candidate=evaluate, training_parameter_stability_top_k=2))
    assert calls == list(dict.fromkeys(calls)) and len(calls) == 4
    assert [c.expression_id for c in result.candidates] == [ids[2]]
    history = result.research_diagnostics["quality_diversity"]["generations"]
    assert history[0]["candidates"][ids[0]]["selected"]
    assert history[1]["candidates"][ids[0]]["reference_id"] == ids[2]
    assert history[1]["candidates"][ids[2]]["selected"]


def test_search_replays_extra_library_on_training_scoring_window(monkeypatch):
    from Genetic_Algorithm import evolution, cost_fitness
    data = SimpleNamespace(stage=STAGES["train"], features={}, eligible=None,
                           opens=pd.DataFrame(index=pd.date_range("2024-01-01", "2024-12-31")),
                           fitness_diagnostics={}, selection_evidence={})
    evidence = ledgers()
    trees = (Node("return_1d"), Node("body_relative"))
    names = {expression_hash(t): name for t, name in zip(trees, ["clone", "negative"])}
    def evaluate(tree, *args):
        identifier = expression_hash(tree)
        data.selection_evidence[identifier] = evidence[names[identifier]]
        data.fitness_diagnostics[identifier] = {"scoring_period": {"total_return": .2, "sharpe": 2.}}
        return {"score": (2., 1., -1), "direction": 1}
    calls = []
    def ledger(values, data, cfg, direction, start, end, **kwargs):
        calls.append((direction, start, end))
        assert kwargs["include_positions"]
        return {}, *evidence["a"]
    monkeypatch.setattr(evolution, "evaluate_tree", lambda *a, **k: data.opens)
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", ledger)
    monkeypatch.setattr(cost_fitness, "training_parameter_stability", lambda *a, **k: {
        "penalty_units": 0., "backtest_count": 0, "applicable": False, "positive_fraction": None})
    library = Candidate(Node("close"), "library", (2., 1., -1), direction=-1)
    result = search(data, config(population=2, generations=1, initial_trees=trees,
                                 evaluate_candidate=evaluate), library_candidates=(library,))
    assert calls == [(-1, pd.Timestamp("2024-04-01"), pd.Timestamp("2024-12-31"))]
    assert [c.expression_id for c in result.candidates] == [expression_hash(trees[1])]
    assert result.research_diagnostics["quality_diversity"]["library_ids"] == ["library"]


@pytest.mark.parametrize("fail_validation", [False, True])
def test_launcher_stops_on_failure_never_tests_holdout_and_preserves_existing_run(tmp_path, fail_validation):
    fake_repo = tmp_path / "repository with spaces"
    executable = fake_repo / ".venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_text(f"#!{sys.executable}\n" + """import json, os, sys
from pathlib import Path
with Path(os.environ['GA_TEST_CALLS']).open('a') as handle:
    handle.write(json.dumps(sys.argv[1:]) + '\\n')
if 'validate' in sys.argv and os.environ['GA_TEST_FAIL'] == 'yes':
    sys.exit(2)
""")
    executable.chmod(0o755)
    run = fake_repo / "new run"
    call_log = tmp_path / "calls.jsonl"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GA_")}
    env.update(GA_REPO=str(fake_repo), GA_H5=str(executable), GA_RUN_DIR=str(run),
               GA_TEST_CALLS=str(call_log), GA_TEST_FAIL="yes" if fail_validation else "no")
    script = Path(__file__).resolve().parents[2] / "scripts/run_ga_factor_library.sh"
    result = subprocess.run(["bash", str(script), "--smoke"], env=env, text=True, capture_output=True)
    calls = [json.loads(line) for line in call_log.read_text().splitlines()]
    stage_calls = [call for call in calls if call[:4] == ["-u", "-B", "-m", "Genetic_Algorithm"]]
    stages = [call[4] for call in stage_calls]
    assert stages == (["search", "validate"] if fail_validation else ["search", "validate", "freeze"])
    for call in stage_calls:
        assert call[call.index("--run-dir") + 1] == str(run / "artifacts")
    search_call = stage_calls[0]
    assert search_call[search_call.index("--progress") + 1] == str(run / "progress.json")
    assert result.returncode == (2 if fail_validation else 0)
    assert (run / "status.txt").read_text().startswith("failed" if fail_validation else "complete")
    repeat = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
    assert repeat.returncode == 2 and "already exists" in repeat.stderr
    assert len(call_log.read_text().splitlines()) == len(calls)


def test_small_real_library_search_validate_freeze(gp_h5, tmp_path):
    from Genetic_Algorithm import cli
    cfg = json.loads(Path("Genetic_Algorithm/configs/daily_5groups_factor_library.json").read_text())
    cfg.update(population=2, generations=1, training_parameter_stability_top_k=1,
               max_depth=1, exposure_residual_mode="off", horizon_diagnostics=False)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    wrapper = tmp_path / "run"
    wrapper.mkdir()
    (wrapper / "run.log").write_text("search started\n")
    progress = wrapper / "progress.json"
    run = wrapper / "artifacts"
    assert cli.main(["search", "--config", str(path), "--h5", str(gp_h5),
                     "--run-dir", str(run), "--progress", str(progress)]) == 0
    assert json.loads(progress.read_text())["completed_generations"] == 1
    assert (wrapper / "run.log").read_text() == "search started\n"
    cost = json.loads((run / "cost_fitness.json").read_text())
    assert cost["config"]["quality_diversity_elites"]
    assert len(cost["candidates"]) == 2
    assert cli.main(["validate", "--run-dir", str(run), "--h5", str(gp_h5)]) == 0
    assert cli.main(["freeze", "--run-dir", str(run)]) == 0
    assert (run / "frozen.json").is_file()
    assert not list(run.glob("*test*"))
