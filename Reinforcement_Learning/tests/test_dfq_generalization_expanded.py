import json
from types import SimpleNamespace

import pandas as pd

from Reinforcement_Learning.dfq_generalization import expanded
from Reinforcement_Learning.dfq_generalization.rewards import METHODS
from Reinforcement_Learning.grammar import Node


def _record(node):
    return {"formula": node.formula(), "rpn": node.rpn(), "ast": node.record(), "direction": 1}


def test_expanded_bank_preserves_original_sequence_and_is_immutable(tmp_path, monkeypatch):
    nodes = [Node("TsMean", (Node("funding"), index + 1)) for index in range(expanded.TOTAL_RANDOM)]
    monkeypatch.setattr(expanded.syntax, "sample", lambda *args: (nodes, [], 0, 0.))
    base = tmp_path / "base"
    base.mkdir()
    bank = {name: {"direction": 1, "template": name} for name in expanded.p.MECHANISM}
    bank.update({f"random_{index:02d}": _record(nodes[index - 1]) for index in range(1, 26)})
    (base / "candidate_bank.json").write_text(json.dumps({"bank": bank}))
    monkeypatch.setattr(expanded, "BASE_OUT", base)
    out = tmp_path / "expanded"
    candidates, body = expanded.bank(out)
    assert len(candidates) == 80
    assert body["new_random_candidates"] == 50
    assert body["bank"]["random_25"] == bank["random_25"]
    assert candidates["random_50"].formula() == nodes[49].formula()
    expanded.bank(out)
    body["bank"]["random_26"]["direction"] = -1
    (out / "candidate_bank.json").write_text(json.dumps(body))
    try:
        expanded.bank(out)
    except RuntimeError as error:
        assert "registration changed" in str(error)
    else:
        raise AssertionError("candidate registration mutation was accepted")


def test_merged_training_rows_apply_cross_cohort_dedup_and_replay_audit_rng():
    names = list(expanded.p.MECHANISM) + [f"random_{index:02d}" for index in range(1, 76)]
    old_names, new_names = names[:30], names[30:]
    old_rows, new_rows = {}, {}
    for index, name in enumerate(names):
        row = {"status": "eligible", "train_holdings_sha256": f"target-{index}",
               "single_ic": .01, "pool_ic": .01, "marginal_ic": .01,
               "residual": .1, "fast": float(index)}
        if name == "random_26":
            row["train_holdings_sha256"] = old_rows["random_01"]["train_holdings_sha256"]
        (old_rows if name in old_names else new_rows)[name] = row
    rows, broad, fast, audit = expanded._merge_training_rows(dict.fromkeys(names), old_rows, new_rows, 41)
    assert rows["random_26"]["status"] == "training_holdings_duplicate"
    assert rows["random_26"]["representative"] == "random_01"
    assert len(broad) == 79 and len(fast) == 10 and len(audit) == 5
    assert "random_26" not in broad
    _, other_broad, other_fast, other_audit = expanded._merge_training_rows(
        dict.fromkeys(names), old_rows, new_rows, 41)
    assert (broad, fast, audit) == (other_broad, other_fast, other_audit)


def test_expanded_audit_separates_new_and_existing_cohorts():
    rows = []
    for index, cohort in enumerate(("new", "new", "new", "existing", "existing")):
        scores = {method: float(index) for method in METHODS}
        rows.append({"fold": "2025-07-01", "candidate": f"{cohort}_{index}", "cohort": cohort,
                     "forward_net_bp": float(index - 2), **scores})
    frame = pd.DataFrame(rows)
    new = expanded._audit_scores(frame[frame.cohort == "new"])
    combined = expanded._audit_scores(frame)
    assert new["R2_time_median_ic"]["candidates"] == 3
    assert combined["R2_time_median_ic"]["candidates"] == 5
    assert set(new["R2_time_median_ic"]["top"]) <= {"new_0", "new_1", "new_2"}


def test_training_fold_resumes_only_pending_candidates(tmp_path, monkeypatch):
    out = tmp_path / "expanded"
    out.mkdir()
    (out / "prereg.json").write_text("{}")
    names = list(expanded.p.MECHANISM) + [f"random_{index:02d}" for index in range(1, 76)]
    candidates = {name: Node("Lag", (Node("funding"), index + 1))
                  for index, name in enumerate(names)}
    rows = {name: {"single_ic": .01, "residual": .1,
                   "stability": {"segment_ic": [.01, .02, .03]},
                   "complexity": {"tokens": 3, "warmup_days": 20}}
            for name in names}
    completed_score = {"fold": "2025-01-01", "candidate": "random_75", "cohort": "new",
                       "family_status": "ok", "family_members": 1, "forward_net_bp": None}
    completed_family = {"fold": "2025-01-01", "candidate": "random_75", "cohort": "new",
                        "family_id": "done", "variant_id": "done:parent", "phase": 0,
                        "formula": "done", "parent": True, "net_bp": 2., "days": 1}
    progress = {"train_end": "2024-12-31", "test_start": "2025-01-01",
                "new_broad": ["random_75", "random_74"],
                "broad_all": ["random_75", "random_74"],
                "selected_all": ["random_75", "random_74"],
                "selected": ["random_75", "random_74"], "fast": ["random_75", "random_74"],
                "random_audit": [], "candidate_rows": rows,
                "scores": [completed_score], "family_members": [completed_family],
                "completed": ["random_75"],
                "prereg_sha256": expanded.runner.digest(out / "prereg.json")}
    (out / "new_training_progress_2024-12-31.json").write_text(json.dumps(progress))

    market = SimpleNamespace()
    monkeypatch.setattr(expanded.p, "stage", lambda *args, **kwargs: market)
    monkeypatch.setattr(expanded.ranking, "training_scores",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("scores recomputed")))

    def evaluator(node):
        frame = pd.DataFrame({"weight": [0.]})
        frame.attrs["candidate"] = next(name for name, item in candidates.items() if item is node)
        return frame

    monkeypatch.setattr(expanded.ranking, "candidate_evaluator",
                        lambda stage, bank: evaluator)
    monkeypatch.setattr(expanded, "evaluation_plan", lambda node: (
        {"variant_id": "pending:parent", "family_id": "pending", "node": node,
         "phase": 0, "parent": True},))
    monkeypatch.setattr(expanded, "_regimes", lambda series, stage: [])
    calls = []

    class Account:
        def __init__(self):
            self.raw = None

        def targets(self, raw):
            self.raw = raw
            return raw

        def run(self, targets):
            calls.append(targets.attrs["candidate"])
            return pd.DataFrame({"net_bp": [2.]}, index=pd.DatetimeIndex(["2024-12-31"]))

    monkeypatch.setattr(expanded, "_phase_account", lambda *args: Account())
    body = expanded._training_fold(out, "2024-12-31", "2025-01-01", candidates, 1)
    assert calls == ["random_74"]
    assert [row["candidate"] for row in body["scores"]] == ["random_75", "random_74"]
    assert body["forward_opened"] is False
    assert "completed" not in body and "prereg_sha256" not in body
