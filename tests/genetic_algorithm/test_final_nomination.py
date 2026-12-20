from dataclasses import replace

import pandas as pd
import pytest

from Genetic_Algorithm.evolution import Candidate
from Genetic_Algorithm.daily_intraday.expression import Node
from scripts import ga_final_nomination as exp
from scripts import ga_final_nomination_power as stats


def candidate(name, score, direction=1, eligible=True):
    return Candidate(Node(exp.old.STABLE), name, (score, 1., -1), eligible, (), direction)


def quarterly(*values):
    return {quarter: {"valid_days": 45, "mean_rank_ic": value}
            for quarter, value in zip(exp.SCORING_QUARTERS, values)}


def test_nomination_edge_cases_and_fingerprint():
    high, low = candidate("high", 9.), candidate("low", 1.)
    evidence = {"high": quarterly(.90, .01, .02), "low": quarterly(.07, .06, .08)}
    result = exp.nominate([low, high], evidence, "train")
    assert result["nominees"] == {"old": "high", "new": "low"}
    assert len(set(result["input_fingerprints"].values())) == 1
    assert exp.nominate([high, low], evidence, "train") == result
    assert exp.nominate([], {}, "train")["nominees"] == {"old": None, "new": None}
    assert exp.nominate([low], evidence, "train")["nominees"] == {"old": "low", "new": "low"}
    assert exp.nominate([replace(high, eligible=False), low], evidence, "train")["nominees"]["old"] == "low"
    tied = {"high": quarterly(.07, .06, .08), "low": evidence["low"]}
    assert exp.nominate([high, low], tied, "train")["nominees"]["new"] == "high"
    del evidence["low"]["2024Q4"]
    fallback = exp.nominate([low, high], evidence, "train")
    assert fallback["nominees"]["new"] == "high"
    assert fallback["fallback"] == {"low": ["2024Q4"]}
    assert exp.nominate([low], {}, "train")["fallback"] == {"low": list(exp.SCORING_QUARTERS)}


def test_probe_existing_ineligible_and_directed_behavior():
    natural = (candidate("natural", 3.),)
    outcomes = {"natural": natural[0], "alias": candidate("alias", 4.),
                "reject": candidate("reject", 5., eligible=False),
                "inverse": candidate("inverse", 2., direction=-1)}
    evaluated = []

    def evaluate(identifier):
        evaluated.append(identifier)
        return outcomes[identifier], {"source": "fixture"}

    signature = {"natural": "same", "alias": "same", "reject": "no", "inverse": "opposite"}
    pool, audit = exp.add_probes(natural, tuple(outcomes), evaluate,
                                 lambda item: signature[item.expression_id],
                                 lambda items: (items, {}))
    assert [c.expression_id for c in pool] == ["natural", "inverse"]
    assert evaluated == ["alias", "reject", "inverse"]
    assert audit["natural"]["status"] == "existing"
    assert audit["alias"]["representative"] == "natural"
    assert audit["reject"]["status"] == "ineligible"


def test_freeze_then_future_and_cache(tmp_path):
    chosen = candidate("one", 4.)
    pool = exp.nominate([chosen], {"one": quarterly(.1, .1, .1)}, "train")
    path = tmp_path / "T_frozen.json"
    calls = []
    counter = exp.CallCounter(pv_controlled=6, pv_natural=6)

    def future(item, pool_name):
        assert exp.read_verified_manifest(path)["pools"]["natural"]["nominees"]["new"] == "one"
        calls.append(item.expression_id)
        scope = "pv_" + pool_name
        counter.invoke(scope, "P", lambda: None)
        for _ in range(2):
            counter.invoke(scope, "V", lambda: None)
        return {"physical_calls": {"P": 1, "V": 2}}

    with pytest.raises(FileNotFoundError):
        exp.score_frozen(path, {"one": chosen}, future)
    exp.write_artifact(path, {"pools": {"natural": pool, "controlled": pool}}, immutable=True)
    result = exp.score_frozen(path, {"one": chosen}, future)
    assert calls == ["one"]
    assert result["cache_hits"] == 3
    assert result["physical_calls"] == {"P": 1, "V": 2}
    assert sum(counter.calls.values()) == 3
    damaged = {**pool, "input_fingerprints": {"old": "wrong", "new": "wrong"}}
    bad = exp.write_artifact(tmp_path / "bad.json", {"pools": {"natural": damaged}}, immutable=True)
    with pytest.raises(ValueError, match="input fingerprint"):
        exp.score_frozen(bad, {"one": chosen}, future)


def test_budget_charges_attempts_before_call():
    counter = exp.CallCounter(search=1)
    assert counter.invoke("search", "base", lambda: 4) == 4
    with pytest.raises(exp.PhysicalLimit):
        counter.invoke("search", "base", lambda: pytest.fail("called past cap"))
    assert counter.calls == {"search:base": 1}


def test_headline_and_pairing():
    assert exp.opportunity(True, False, True) == {"available": True, "recoverable": True,
                                                  "recovered": True, "lost": False}
    assert exp.opportunity(True, True, False)["lost"]
    assert not exp.opportunity(False, False, False)["recoverable"]
    assert stats.exact_power(60, .25, .05) == pytest.approx((.797, .548), abs=.001)
    assert stats.max_allowed(64, .075) == 1
    assert stats.max_allowed(64, .05) == 0
    assert stats.max_allowed(48, .15) == 2
    assert stats.max_allowed(48, .10) == 1


def test_mature_calendar_and_cutoff():
    stage = exp.pilot.TRAIN
    data = exp.old.world(45998, "weak", stage, exp.old.DEFAULT_STRENGTH)
    cfg = exp.old.config(45998, "A")
    values = exp.values_for(exp.old.TRUTH, data)
    # Retain a deliberately uninformative row to check the missing-cell comparison.
    values.loc["2024-06-01"] = values.loc["2024-06-01"].iloc[0]
    result = exp.daily_rank_ic(values, data, cfg)
    reference = exp.independent_ic(values, data, cfg)
    pd.testing.assert_series_equal(result, reference, atol=1e-12)
    assert result.loc["2024-06-26":"2024-06-30"].notna().tolist() == [True, False, False, False, False]
    assert pd.isna(result.loc["2024-06-01"])
    evidence, _ = exp.quarter_evidence(result, 1)
    assert [evidence[q]["valid_days"] for q in exp.SCORING_QUARTERS] == [86, 88, 88]


def test_real_directed_rank_alias():
    data = exp.old.world(45997, "flash", exp.pilot.TRAIN, exp.old.DEFAULT_STRENGTH)
    raw = candidate("raw", 3.)
    aliased = replace(raw, expression_id="ranked", tree=Node("rank", (raw.tree,)))
    assert exp.behavior_signature(raw, data) == exp.behavior_signature(aliased, data)
    assert exp.behavior_signature(raw, data) != exp.behavior_signature(
        replace(aliased, direction=-1), data)


def test_formal_missing_pair_remains_ineligible():
    design = {"sha256": "fixture", "statistics": {
        "formal": {"weak": [45100, 45179], "flash": [45200, 45247], "null": [45300, 45363]},
        "weak": {"planned": 80, "controlled_min_truth": 60, "controlled_min_both": 40},
        "risk": {"null": {"planned": 64}, "flash": {"planned": 48}},
    }}
    rows = [{"scenario": "weak", "seed": 45100, "status": "incomplete", "physical_calls": {"search:account": 2}}]
    result = exp.summarize(rows, design, development=False)
    assert result["planned"] == 192
    assert result["complete"] == 0 and result["actual_calls"] == 2
    assert result["headline"]["recoverable_rate"] is None
    assert result["risk"]["null"]["natural"]["absolute_upper95"] is None
    assert result["market_study_eligible"] is False


def test_real_future_adapter_loads_after_freeze_and_bills_once(tmp_path, monkeypatch):
    chosen = candidate("one", 4.)
    pool = exp.nominate([chosen], {"one": quarterly(.1, .1, .1)}, "train")
    path = tmp_path / "T_frozen.json"
    generated = []
    executed = []

    def world(seed, scenario, stage, strength):
        assert exp.read_verified_manifest(path)["pools"]["natural"]["nominees"]["old"] == "one"
        generated.append(stage.name)
        return stage

    def physical():
        executed.append("account")

    def promotion(candidate, data, config):
        exp.cf.run_backtest()
        return {"passed": True, "trading_net": {}}

    def metrics(candidate, data, config):
        exp.cf.run_backtest()
        return {}

    def outcomes(candidates, data, config, *, metrics_by_id):
        exp.cf.run_backtest()
        return {"one": {}}

    monkeypatch.setattr(exp.old, "world", world)
    monkeypatch.setattr(exp.cf, "run_backtest", physical)
    monkeypatch.setattr(exp.pilot, "promotion_decision", promotion)
    monkeypatch.setattr(exp.pilot, "metrics_for", metrics)
    monkeypatch.setattr(exp, "build_validation_outcomes", outcomes)
    monkeypatch.setattr(exp, "evaluate_acceptance",
                        lambda *args, **kwargs: type("Acceptance", (), {"accepted": True, "rejection_reasons": {}})())
    counter = exp.CallCounter(pv_natural=6)
    evaluate, _ = exp.future_evaluator(45996, "weak", exp.old.config(45996, "A"), counter)
    assert generated == executed == []
    exp.write_artifact(path, {"pools": {"natural": pool}}, immutable=True)
    output = exp.score_frozen(path, {"one": chosen}, evaluate)
    assert generated == [exp.pilot.PROMOTION.name, exp.pilot.ACCEPTANCE.name]
    assert len(executed) == sum(counter.calls.values()) == 3
    assert output["physical_calls"] == {"P": 1, "V": 2}
    assert output["cache_hits"] == 1
