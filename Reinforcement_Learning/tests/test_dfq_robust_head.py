import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements import robust_head as rh
from Reinforcement_Learning.dfq_robustness import alpha


def _full_row(full_reward, folds, components=None):
    components = components or {"tokens": 10, "token_limit": 16, "h": 12.0, "s": 0.5,
                                "r": 0.001, "n": 1.0, "v": 0.8, "turnover": 0.002,
                                "coverage": 0.85}
    return {"status": "ok", "full_reward": full_reward, "available_folds": len(folds),
            "direction_changes": 0, "components": components, "folds": folds,
            "train_ic_signed": 0.01, "train_ic_days": 200}


def _fold(name, rank_ic, tail_bp, net_bp, direction=1, turnover=0.002, coverage=0.85):
    return {"name": name, "status": "ok", "rank_ic": rank_ic, "tail_bp": tail_bp,
            "net_bp": net_bp, "direction": direction, "novelty": 0.8,
            "turnover": turnover, "coverage": coverage}


def test_skeleton_abstracts_window_literals_only():
    left = "Add(TsSum(rv_5m, 20), TsMin(funding, 10))"
    right = "Add(TsSum(rv_5m, 5), TsMin(funding, 60))"
    assert rh.skeleton(left) == "Add(TsSum(rv_5m, W), TsMin(funding, W))"
    assert rh.skeleton(left) == rh.skeleton(right)
    assert "rv_5m" in rh.skeleton(left) and "ret1" in rh.skeleton("TsStd(ret1, 10)")
    assert rh.lead_operator(left) == "Add"


def test_fold_metrics_detect_dispersion_and_sign_break():
    stable = _full_row(0.5, [_fold("T2", 0.002, 10.0, 1.2), _fold("T3", 0.0018, 10.5, 1.1)])
    metrics = rh.fold_metrics(stable)
    assert metrics["usable_folds"] == 2
    assert metrics["fold_dispersion"] >= 0
    assert metrics["sign_break"] is False
    assert metrics["positive_net_folds"] == 2

    broken = _full_row(0.5, [_fold("T2", 0.002, 30.0, 1.2), _fold("T3", -0.001, 25.0, -0.4)],
                       {"tokens": 10, "token_limit": 16, "h": 28.0, "s": -0.3,
                        "r": 0.0005, "n": 0.4, "v": 0.8, "turnover": 0.004, "coverage": 0.85})
    metrics = rh.fold_metrics(broken)
    assert metrics["sign_break"] is True
    assert metrics["worst_net_bp"] == -0.4
    assert metrics["positive_net_folds"] == 1
    assert metrics["tail_excess"] > 1.0
    assert metrics["fold_dispersion"] > rh.fold_metrics(stable)["fold_dispersion"]


def test_head_penalty_only_penalises_high_score_tail_fragility():
    metrics = {"fold_dispersion": 0.4, "tail_excess": 0.8, "sign_break": False}
    below = rh.head_penalty(0.2, metrics, tau=0.3)
    assert below["head_excess"] == 0.0 and below["head_penalty"] == 0.0
    assert below["robust_reward"] == 0.2
    above = rh.head_penalty(0.8, metrics, tau=0.3)
    assert above["head_excess"] == 0.5
    assert above["head_penalty"] > 0
    assert above["robust_reward"] < 0.8
    broken = rh.head_penalty(0.8, {**metrics, "sign_break": True}, tau=0.3)
    assert broken["head_penalty"] > above["head_penalty"]
    low = rh.head_penalty(-0.2, metrics, tau=0.3)
    assert low["robust_reward"] == -0.2
    # Larger fragility increases the penalty monotonically.
    mild = rh.head_penalty(0.8, {"fold_dispersion": 0.1, "tail_excess": 0.0, "sign_break": False}, tau=0.3)
    assert above["head_penalty"] > mild["head_penalty"] > 0


def test_robust_record_flattens_full_result():
    item = {"arm": "joint_ppo", "key": "k1", "formula": "Add(TsSum(rv_5m, 20), TsMin(funding, 10))",
            "ast": {"name": "Add"}, "rpn": ["rv_5m", 20, "TsSum", "funding", 10, "TsMin", "Add"],
            "direction": 1, "fast_reward": 0.4, "family": "volatility"}
    full = _full_row(0.5, [_fold("T2", 0.002, 10.0, 1.2), _fold("T3", 0.0018, 10.5, 1.1)])
    record = rh.robust_record(item, full, tau=0.3)
    assert record["robust_reward"] == full["full_reward"] - record["head_penalty"]
    assert record["skeleton"] == "Add(TsSum(rv_5m, W), TsMin(funding, W))"
    assert record["lead"] == "Add"
    assert record["components"]["h"] == 12.0
    assert record["usable_folds"] == 2


def test_overlap_book_matches_alpha_signed_overlap():
    rng = np.random.default_rng(7)
    index = pd.date_range("2024-01-01", periods=20, freq="D")
    columns = [f"c{i}" for i in range(8)]
    frames = {}
    for name in ("a", "b", "c", "d", "e"):
        values = rng.normal(size=(20, 8))
        values[rng.random((20, 8)) < 0.2] = 0.0
        frames[name] = pd.DataFrame(values, index=index, columns=columns)
    frames["c"] = frames["a"].copy()  # exact duplicate target
    frames["d"] = -frames["b"].copy()  # sign-reversed duplicate
    book = rh.OverlapBook(frames)
    for left in ("a", "b", "e"):
        for right in ("a", "b", "c", "d", "e"):
            if left == right:
                continue
            expected = alpha.signed_overlap(frames[left], frames[right])
            actual = book.signed_overlap(left, right)
            assert (expected is None) == (actual is None)
            if expected is not None:
                assert abs(expected - actual) < 1e-12
    assert book.signed_overlap("a", "c") == 1.0
    assert abs(book.signed_overlap("b", "d") - 1.0) < 1e-12
    assert book.overlap_with("a", frames["c"]) == 1.0


def _records():
    return [
        {"arm": "ppo", "key": "k1", "formula": "F(TsSum(x, 5), 10)", "skeleton": "F(TsSum(x, W), W)",
         "family": "volatility", "lead": "F", "rpn": ["x"] * 5, "robust_reward": 0.9, "full_reward": 1.0},
        {"arm": "ppo", "key": "k2", "formula": "F(TsSum(x, 20), 30)", "skeleton": "F(TsSum(x, W), W)",
         "family": "volatility", "lead": "F", "rpn": ["x"] * 5, "robust_reward": 0.8, "full_reward": 0.9},
        {"arm": "ppo", "key": "k3", "formula": "G(a, 5)", "skeleton": "G(a, W)",
         "family": "momentum", "lead": "G", "rpn": ["a"] * 3, "robust_reward": 0.7, "full_reward": 0.8},
        {"arm": "ppo", "key": "k4", "formula": "H(b, 5)", "skeleton": "H(b, W)",
         "family": "momentum", "lead": "H", "rpn": ["b"] * 3, "robust_reward": 0.6, "full_reward": 0.7},
        {"arm": "random", "key": "k5", "formula": "I(c, 5)", "skeleton": "I(c, W)",
         "family": "liquidity", "lead": "I", "rpn": ["c"] * 3, "robust_reward": 0.5, "full_reward": 0.6},
    ]


def test_diversify_skeleton_overlap_and_caps():
    index = pd.date_range("2024-01-01", periods=20, freq="D")
    columns = [f"c{i}" for i in range(8)]
    rng = np.random.default_rng(11)
    frames = {key: pd.DataFrame(rng.normal(size=(20, 8)), index=index, columns=columns)
              for key in ("k1", "k2", "k3", "k4", "k5")}
    frames["k2"] = frames["k1"].copy()  # same holding target but different skeleton
    book = rh.OverlapBook(frames)
    base = pd.DataFrame(rng.normal(size=(20, 8)), index=index, columns=columns)
    config = rh.DiversityConfig(per_arm=3, skeleton_cap=1, family_cap=2, lead_cap=2,
                                overlap_limit=0.70, base_limit=0.70)
    accepted, audit = rh.diversify(_records(), book, base, config=config)
    keys = [row["key"] for row in accepted]
    assert "k1" in keys and "k2" not in keys  # k2 rejected by skeleton or target overlap
    assert keys.index("k1") < keys.index("k3")
    reasons = {(entry["arm"], entry["key"]): entry["reason"] for entry in audit}
    assert reasons[("ppo", "k2")] in ("skeleton", "target_overlap")
    assert reasons[("ppo", "k1")] == "accepted"
    # deterministic regardless of input order
    reordered = list(reversed(_records()))
    accepted2, _ = rh.diversify(reordered, book, base, config=config)
    assert [row["key"] for row in accepted2] == keys


def test_diversify_enforces_family_and_lead_caps():
    index = pd.date_range("2024-01-01", periods=20, freq="D")
    columns = [f"c{i}" for i in range(8)]
    rng = np.random.default_rng(13)
    # Give every candidate an independent low-overlap target so only quotas bind.
    frames = {key: pd.DataFrame(np.eye(20, 8) * (i + 1) + rng.normal(scale=.01, size=(20, 8)),
                                index=index, columns=columns)
              for i, key in enumerate(("k1", "k2", "k3", "k4", "k5"))}
    book = rh.OverlapBook(frames)
    records = _records()
    records[1]["skeleton"] = "X1(x, W)"
    records[2]["skeleton"] = "X2(x, W)"
    records[3]["skeleton"] = "X3(x, W)"
    for row in records:
        row["family"] = "volatility"
        row["lead"] = "F"
    config = rh.DiversityConfig(per_arm=5, skeleton_cap=1, family_cap=1, lead_cap=5,
                                overlap_limit=0.99, base_limit=0.99)
    accepted, audit = rh.diversify(records, book, None, config=config)
    # Family caps are per arm: the random-arm candidate is unaffected by the ppo cap.
    assert [row["key"] for row in accepted] == ["k1", "k5"]
    reasons = {entry["key"]: entry["reason"] for entry in audit}
    assert reasons["k2"] == "family_cap"
    config = rh.DiversityConfig(per_arm=5, skeleton_cap=1, family_cap=5, lead_cap=1,
                                overlap_limit=0.99, base_limit=0.99)
    for row in records:
        row["family"] = {"k1": "f1", "k2": "f2", "k3": "f3", "k4": "f4", "k5": "f5"}[row["key"]]
        row["lead"] = "F"
    accepted, audit = rh.diversify(records, book, None, config=config)
    assert [row["key"] for row in accepted] == ["k1", "k5"]
    assert {entry["key"]: entry["reason"] for entry in audit}["k2"] == "lead_cap"
