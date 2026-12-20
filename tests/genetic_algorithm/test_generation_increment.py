from pathlib import Path

from scripts import ga_generation_increment as experiment

HERE = Path(__file__).resolve().parents[2] / "reports/portfolio"


def test_shadow_capacity_checks_last_actual_pool():
    rows = experiment.capacity_audit(HERE)
    assert [r["seed"] for r in rows] == [46302, 45101, 45112, 45138, 45162]
    assert [r["expanded_size"] for r in rows] == [6, 6, 8, 8, 7]
    assert all(not r["strict_at_4"] and r["strict_at_8"] and not r["nominee_changed"] for r in rows)


def test_shared_draws_pair_by_generation_and_channel():
    first = experiment.ProposalStreams(46400)
    second = experiment.ProposalStreams(46400)
    for _ in range(5):
        first.rng(1, "random_child_slot").integers(2**30)
    assert first.rng(2, "immigrant").integers(2**30) == second.rng(2, "immigrant").integers(2**30)
    first.rng(2, "immigrant").integers(2**30)
    assert first.rng(2, "random_fill").integers(2**30) == second.rng(2, "random_fill").integers(2**30)


def test_common_call_cutoff_requires_complete_base_and_excludes_initial():
    hits = [{"new_strict": True, "base_complete_at": 33, "source": "genetic_child"},
            {"new_strict": False, "base_complete_at": 3, "source": "initial"}]
    assert not experiment.strict_at(hits, 32)
    assert experiment.strict_at(hits, 33)
    assert not experiment.strict_at(hits[1:], 64)


def test_frozen_future_evaluates_shared_nominee_once(monkeypatch, tmp_path):
    from dataclasses import asdict

    ga = experiment.ga
    tree = ga.old.INITIAL[0]
    candidate = ga.ev.Candidate(tree, ga.expression_hash(tree), (1., 1., -2), True, (), 1)
    save = tmp_path / "T_frozen.json"
    nominees = {"initial": None, "A": candidate, "B": candidate}
    ga.write_artifact(save, ga.old.clean({"nominees": {"initial": None, "A": asdict(candidate),
                                                       "B": asdict(candidate)}}), immutable=True)
    evaluated = []

    def fake_factory(seed, scenario, cfg, counter):
        def evaluate(c, pool):
            assert ga.read_verified_manifest(save)["nominees"]["A"]["expression_id"] == c.expression_id
            evaluated.append(c)
            return {"accepted": True}
        return evaluate, {}

    monkeypatch.setattr(ga, "future_evaluator", fake_factory)
    outcomes = experiment.phase_eval(save, nominees, 46400, "weak", None)
    assert evaluated == [candidate]
    assert outcomes["per_arm"]["initial"] is None
    assert outcomes["per_arm"]["A"] == outcomes["per_arm"]["B"]


def test_initial_elite_selection_uses_engine_research_diagnostics():
    records = [{"generation": 0, "candidates": {"id": {"selected": True}}}]
    result = experiment.ev.SearchResult((), (), 0, research_diagnostics={"quality_diversity": {"generations": records}})
    assert experiment.elite_updates(result) == records
