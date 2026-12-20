import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from Genetic_Algorithm.artifacts import freeze_candidates, read_verified_manifest, write_artifact
from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.expression import Node
from Genetic_Algorithm.replay import guard_unseen_holdout_claim, require_test_access, test_manifest
from Genetic_Algorithm import replay as replay_module
from Genetic_Algorithm import search as search_module
from Genetic_Algorithm.selection import select_validation


def _candidate(identifier="candidate", direction=1):
    return {
        "expression_id": identifier,
        "tree": Node("field", field="close"),
        "direction": direction,
        "complexity": 2,
    }


def _validation(**overrides):
    result = {
        "direction": 1,
        "day_coverage": 0.9,
        "cell_coverage": 0.9,
        "quarter_valid_days": {"Q1": 45, "Q2": 45, "Q3": 45, "Q4": 45},
        "mean_ic": 0.02,
        "quarter_means": {"Q1": 0.01, "Q2": 0.02, "Q3": 0.01, "Q4": -0.01},
        "all_costs_cumulative_return": 0.1,
        "net_sharpe": 1.2,
        "turnover": 0.3,
    }
    result.update(overrides)
    return result


@pytest.mark.parametrize(
    ("update", "reason"),
    [
        ({"all_costs_cumulative_return": -0.01}, "cumulative return"),
        ({"net_sharpe": None}, "Sharpe"),
        ({"net_sharpe": 1.0}, "Sharpe"),
        ({"direction": -1}, "direction"),
    ],
)
def test_validation_selection_rejects_invalid_net_metrics_and_direction(update, reason):
    result = select_validation([_candidate()], {"candidate": _validation(**update)}, SearchConfig())
    assert result.accepted == ()
    assert reason in result.rejection_reasons["candidate"][0]


def test_validation_selection_allows_zero_candidates():
    result = select_validation([], {}, SearchConfig())
    assert result.accepted == ()
    assert result.rejected == ()


def test_cost_validation_uses_net_gates_and_training_diversity_before_cap():
    import pandas as pd
    candidates = [_candidate(name) for name in ("a", "b", "c")]
    results = {name: _validation(mean_ic=-0.1, quarter_means={}, net_sharpe=sharpe)
               for name, sharpe in (("a", 3.0), ("b", 2.0), ("c", 1.5))}
    dates = pd.date_range("2024-01-01", periods=130)
    r = pd.Series([0.01, -0.02] * 65, index=dates)
    p = pd.DataFrame({"A": 1.0, "B": -1.0}, index=dates)
    evidence = {"a": (r, p), "b": (r, p * 10), "c": (-r, -p)}
    config = SearchConfig(fitness_mode="all_costs_sharpe", frozen_limit=2)
    selected = select_validation(candidates, results, config, trading_evidence=evidence)
    assert [c["expression_id"] for c in selected] == ["a", "c"]
    assert "trading similarity" in selected.rejection_reasons["b"][0]
    results["c"]["net_sharpe"] = 1.0
    selected = select_validation(candidates, results, config, trading_evidence=evidence)
    assert [c["expression_id"] for c in selected] == ["a"]
    assert "Sharpe" in selected.rejection_reasons["c"][0]
    assert not select_validation(candidates, results, SearchConfig()).accepted


def test_validation_selection_rejects_missing_fourth_calendar_quarter():
    result = select_validation(
        [_candidate()], {"candidate": _validation(quarter_valid_days={"Q1": 45, "Q2": 45, "Q3": 45})}, SearchConfig()
    )
    assert result.accepted == ()
    assert "Q4" in " ".join(result.rejection_reasons["candidate"])


def test_validation_selection_rejects_candidate_without_frozen_training_direction():
    candidate = _candidate()
    candidate.pop("direction")
    result = select_validation([candidate], {"candidate": _validation()}, SearchConfig())
    assert result.accepted == ()
    assert "training direction" in " ".join(result.rejection_reasons["candidate"])


def test_nonempty_validation_input_can_validly_select_zero_with_duplicate_rejection_evidence():
    candidates = [_candidate("duplicate"), _candidate("duplicate")]
    result = select_validation(candidates, {"duplicate": _validation(net_sharpe=None)}, SearchConfig())
    assert result.accepted == ()
    assert len(result.rejected) == 2
    assert len(result.rejection_reasons["duplicate"]) == 2


def test_validation_selection_honors_configured_coverage_and_quarter_thresholds():
    result = select_validation([_candidate()], {"candidate": _validation(day_coverage=0.81, cell_coverage=0.81,
        quarter_valid_days={"Q1": 50, "Q2": 50, "Q3": 50, "Q4": 50})},
        {"min_day_coverage": 0.9, "min_cell_coverage": 0.9, "min_quarter_days": 60, "frozen_limit": 5})
    assert result.accepted == ()
    assert len(result.rejection_reasons["candidate"]) == 6


def test_malformed_validation_nested_values_are_rejected_not_raised():
    result = select_validation([_candidate()], {"candidate": _validation(quarter_valid_days=None, quarter_means=None)}, SearchConfig())
    assert result.accepted == ()
    assert "quarter" in " ".join(result.rejection_reasons["candidate"])


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("candidates", 0, "ast", "field"), "open"),
        (("config", "seed"), 7),
        (("candidates", 0, "direction"), -1),
        (("runtime_source_hashes", "selection.py"), "changed-source"),
    ],
)
def test_frozen_manifest_mutation_prevents_test_evaluation(tmp_path, path, value):
    frozen = freeze_candidates(
        [_candidate()],
        training_fingerprint="train",
        validation_fingerprint="validation",
        config={"seed": 42},
        profile={"factor_direction": 1},
        runtime_source_hashes={"selection.py": "source"},
        selection_results={"accepted": ["candidate"]},
        path=tmp_path / "frozen_manifest.json",
    )
    payload = json.loads(frozen.read_text(encoding="utf-8"))
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    frozen.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hash verification"):
        test_manifest(
            frozen,
            test_stage=Stage("test", "2026-01-01", "2026-01-10"),
            run_dir=tmp_path,
            training_fingerprint="train",
            validation_fingerprint="validation",
            load_test_data=lambda stage: {"fingerprint": "test", "history_start": stage.start, "end": stage.end},
            evaluate=lambda candidate, stage, data, direction: {"ok": True},
            runtime_source_hashes=lambda: {"selection.py": "source"},
            permitted_history_start="2026-01-01",
        )


def _frozen(tmp_path):
    return freeze_candidates(
        [_candidate("good"), _candidate("bad")], training_fingerprint="train", validation_fingerprint="validation",
        config={"seed": 42}, profile={"factor_direction": 1}, runtime_source_hashes={"runtime": "old"},
        selection_results={"accepted": ["good", "bad"]}, path=tmp_path / "frozen_manifest.json",
    )


def test_freeze_rejects_candidate_set_that_does_not_match_selected_ids(tmp_path):
    with pytest.raises(ValueError, match="selection"):
        freeze_candidates([_candidate("actual")], training_fingerprint="train", validation_fingerprint="validation",
                          config={}, profile={}, runtime_source_hashes={}, selection_results={"accepted": ["other"]},
                          path=tmp_path / "frozen_manifest.json")


def test_freeze_uses_training_direction_and_rejects_conflicting_direction_fields(tmp_path):
    candidate = _candidate()
    candidate["training_direction"] = -1
    candidate["direction"] = 1
    with pytest.raises(ValueError, match="conflicting"):
        freeze_candidates([candidate], training_fingerprint="train", validation_fingerprint="validation",
                          config={}, profile={}, runtime_source_hashes={}, selection_results={"accepted": ["candidate"]},
                          path=tmp_path / "frozen_manifest.json")


def _data(stage):
    return {"fingerprint": "test", "history_start": "2025-12-27", "end": stage.end.isoformat()}


def _test_access_kwargs(run_dir):
    return dict(
        test_stage=Stage("test", "2026-01-01", "2026-01-10"), run_dir=run_dir,
        training_fingerprint="train", validation_fingerprint="validation", load_test_data=_data,
        evaluate=lambda *_: {}, runtime_source_hashes=lambda: {"runtime": "old"},
        permitted_history_start="2025-12-27",
    )


def test_runtime_source_change_blocks_test_evaluation(tmp_path):
    with pytest.raises(ValueError, match="runtime source"):
        test_manifest(_frozen(tmp_path), test_stage=Stage("test", "2026-01-01", "2026-01-10"), run_dir=tmp_path,
                      training_fingerprint="train", validation_fingerprint="validation", load_test_data=_data,
                      evaluate=lambda *args: {}, runtime_source_hashes=lambda: {"runtime": "new"},
                      permitted_history_start="2025-12-27")


def test_test_manifest_enforces_loader_bounds(tmp_path):
    with pytest.raises(ValueError, match="bounded"):
        test_manifest(_frozen(tmp_path), test_stage=Stage("test", "2026-01-01", "2026-01-10"), run_dir=tmp_path,
                      training_fingerprint="train", validation_fingerprint="validation",
                      load_test_data=lambda stage: {"fingerprint": "test", "history_start": "2025-12-26", "end": stage.end},
                      evaluate=lambda *args: {}, runtime_source_hashes=lambda: {"runtime": "old"},
                      permitted_history_start="2025-12-27")


def test_test_manifest_retains_failures_and_rejects_repeat_before_loading(tmp_path):
    manifest = _frozen(tmp_path)
    kwargs = _test_access_kwargs(tmp_path)

    def evaluate(candidate, *_):
        if candidate["expression_id"] == "bad":
            raise RuntimeError("bad")
        return {"ok": True}

    first = test_manifest(manifest, **{**kwargs, "evaluate": evaluate})
    original = first.read_bytes()
    assert [outcome["status"] for outcome in read_verified_manifest(first)["outcomes"]] == ["complete", "failed"]
    with pytest.raises(ValueError, match="already recorded"):
        test_manifest(manifest, **{**kwargs, "load_test_data": lambda _: pytest.fail("repeat loaded data")})
    assert require_test_access(tmp_path, manifest) == first
    assert first.read_bytes() == original
    assert list(first.parent.glob("*.json")) == [first]


def test_test_access_commitment_survives_loader_failure_and_ignores_alternate_ledger(tmp_path):
    manifest = _frozen(tmp_path)
    with pytest.raises(RuntimeError, match="loader failed"):
        test_manifest(manifest, test_stage=Stage("test", "2026-01-01", "2026-01-10"), run_dir=tmp_path / "untrusted",
                      training_fingerprint="train", validation_fingerprint="validation",
                      load_test_data=lambda _: (_ for _ in ()).throw(RuntimeError("loader failed")), evaluate=lambda *_: {},
                      runtime_source_hashes=lambda: {"runtime": "old"}, permitted_history_start="2025-12-27")
    assert require_test_access(tmp_path / "untrusted", manifest).parent == tmp_path


def test_interrupted_access_retains_exclusive_commitment(tmp_path):
    manifest = _frozen(tmp_path)
    kwargs = _test_access_kwargs(tmp_path / "untrusted")

    def interrupt(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        test_manifest(manifest, **{**kwargs, "load_test_data": interrupt})
    commitment = require_test_access(tmp_path, manifest)
    original = commitment.read_bytes()
    with pytest.raises(ValueError, match="already recorded"):
        test_manifest(manifest, **{**kwargs, "load_test_data": lambda _: pytest.fail("interrupted access loaded again")})
    assert list(tmp_path.glob("test_access_commitment_*.json")) == [commitment]
    assert commitment.read_bytes() == original
    assert not (tmp_path / "test_receipts").exists()


def test_concurrent_access_allows_one_loader(tmp_path, monkeypatch):
    manifest = _frozen(tmp_path)
    attempts = Barrier(2, timeout=5)
    loaded = []

    def write(path, *args, **kwargs):
        if path.name.startswith("test_access_commitment_"):
            attempts.wait()
        return write_artifact(path, *args, **kwargs)

    def load(stage):
        loaded.append(stage)
        return _data(stage)

    monkeypatch.setattr(replay_module, "write_artifact", write)
    kwargs = {**_test_access_kwargs(tmp_path), "load_test_data": load}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(test_manifest, manifest, **kwargs) for _ in range(2)]

    winner, = [future for future in futures if future.exception() is None]
    loser, = [future for future in futures if future is not winner]
    with pytest.raises(ValueError, match="already recorded"):
        loser.result()
    assert len(loaded) == 1
    assert len(list(tmp_path.glob("test_access_commitment_*.json"))) == 1
    receipt = require_test_access(tmp_path, manifest)
    assert winner.result() == receipt
    assert list(receipt.parent.glob("*.json")) == [receipt]


def test_distinct_manifests_keep_access_records_in_same_run(tmp_path):
    first_manifest = _frozen(tmp_path)
    second_manifest = freeze_candidates(
        [_candidate()], training_fingerprint="train", validation_fingerprint="validation",
        config={}, profile={}, runtime_source_hashes={"runtime": "old"},
        selection_results={"accepted": ["candidate"]}, path=tmp_path / "second.json",
    )
    legacy_log = tmp_path / "test_access_log.json"
    legacy_log.write_text('{"accesses": []}', encoding="utf-8")
    kwargs = _test_access_kwargs(tmp_path)
    first = test_manifest(first_manifest, **kwargs)
    second = test_manifest(second_manifest, **kwargs)
    assert require_test_access(tmp_path, first_manifest) == first
    assert require_test_access(tmp_path, second_manifest) == second
    assert len(list(tmp_path.glob("test_access_commitment_*.json"))) == 2
    assert set(first.parent.glob("*.json")) == {first, second}
    assert legacy_log.read_text(encoding="utf-8") == '{"accesses": []}'


def test_manifest_symlink_uses_original_access_records(tmp_path):
    manifest = _frozen(tmp_path)
    aliases = tmp_path / "aliases"
    aliases.mkdir()
    alias = aliases / manifest.name
    alias.symlink_to(manifest)
    kwargs = _test_access_kwargs(aliases)

    receipt = test_manifest(manifest, **kwargs)
    with pytest.raises(ValueError, match="already recorded"):
        test_manifest(alias, **{**kwargs, "load_test_data": lambda _: pytest.fail("alias loaded data")})
    assert require_test_access(aliases, alias) == receipt
    assert list(aliases.iterdir()) == [alias]


def test_damaged_commitment_blocks_unseen_claim(tmp_path):
    manifest = _frozen(tmp_path)
    frozen = read_verified_manifest(manifest)
    marker = tmp_path / f"test_access_commitment_{frozen['sha256']}.json"
    marker.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid holdout access commitment"):
        guard_unseen_holdout_claim(tmp_path, manifest)


def test_new_search_cannot_claim_unseen_holdout_after_a_test_receipt(tmp_path):
    manifest = _frozen(tmp_path)
    test_manifest(manifest, test_stage=Stage("test", "2026-01-01", "2026-01-10"), run_dir=tmp_path,
                  training_fingerprint="train", validation_fingerprint="validation", load_test_data=_data,
                  evaluate=lambda *_: {}, runtime_source_hashes=lambda: {"runtime": "old"},
                  permitted_history_start="2025-12-27")
    with pytest.raises(ValueError, match="unseen holdout"):
        search_module.run_search(
            "not-read.h5", tmp_path / "audit.json", stage=Stage("train", "2024-01-01", "2024-01-02"),
            warmup_days=0, fields=(), search_stage=lambda _: pytest.fail("search must not run"),
            artifact_dir=tmp_path / "next", holdout_manifest=manifest, claim_unseen_holdout=True,
        )


@pytest.mark.parametrize("receipt_location", ["root", "nested", "interrupted"])
def test_legacy_access_record_blocks_new_loader(tmp_path, receipt_location):
    manifest = _frozen(tmp_path)
    frozen = read_verified_manifest(manifest)
    commitment = write_artifact(tmp_path / "test_access_commitment_nested.json", {
        "commitment_version": 1,
        "manifest_sha256": frozen["sha256"],
    }, immutable=True)
    commitment_document = read_verified_manifest(commitment)
    record = commitment
    if receipt_location != "interrupted":
        record = (tmp_path / "test_receipt_old.json" if receipt_location == "root"
                  else tmp_path / "test_receipts" / "receipt.json")
        write_artifact(record, {
            "receipt_version": 1,
            "manifest_sha256": frozen["sha256"],
            "access_commitment_sha256": commitment_document["sha256"],
        }, immutable=True)

    assert require_test_access(tmp_path, manifest) == record
    kwargs = _test_access_kwargs(tmp_path)
    with pytest.raises(ValueError, match="already recorded"):
        test_manifest(manifest, **{**kwargs, "load_test_data": lambda _: pytest.fail("legacy access loaded again")})
    assert list(tmp_path.glob("test_access_commitment_*.json")) == [commitment]


def test_nested_receipt_with_unlinked_commitment_is_not_holdout_access(tmp_path):
    manifest = _frozen(tmp_path)
    frozen = read_verified_manifest(manifest)
    write_artifact(tmp_path / "test_receipts" / "receipt.json", {
        "receipt_version": 1,
        "manifest_sha256": frozen["sha256"],
        "access_commitment_sha256": "not-a-real-commitment",
    }, immutable=True)

    with pytest.raises(ValueError, match="no recorded holdout access"):
        require_test_access(tmp_path, manifest)
