"""Block-0 contract tests: baseline estimators, replay plumbing, gate arithmetic.

Every case here is synthetic — no HDF5 read, no backtest — because the quantities
being pinned are algebraic (does the estimator touch only the anchors? is the
shrink path convex? does the gate read the registered keys?). The one check that
needs real data, "the real-label refit reproduces the archived step-0 pool", lives
inside ``permute.run_fold`` as a runtime guard, so it cannot be skipped by
forgetting to run this file.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from Reinforcement_Learning.dfq_v4 import power
from Reinforcement_Learning.dfq_v5 import baseline, permute, prereg, replay, verify


def _member(name: str, weight: float, *, mined: bool = False) -> dict:
    formula = f"f_{name}"
    return {"name": name, "seed_name": name, "formula": formula, "rpn": ["ret1"],
            "ast": {"op": "ret1"}, "weight": weight, "single_train_pearson_ic": 0.01,
            "mined": mined}


def _pool(weights, mined=None):
    members = [_member(name, weights[name]) for name in baseline.ANCHORS]
    for name, weight in (mined or {}).items():
        members.append(_member(name, weight, mined=True))
    return members


OWN = {"lnamihud_20d": 0.0016, "lnto_20d": 0.0310, "vol_20d": 0.0047,
       "ret_20d": -0.0034, "ppreversal": 0.0003}


# --- anchor bookkeeping ----------------------------------------------------

def test_anchor_slots_requires_all_five():
    members = _pool(OWN)
    slots = baseline.anchor_slots(members)
    assert sorted(slots) == sorted(baseline.ANCHORS)
    assert [slots[name] for name in baseline.ANCHORS] == [0, 1, 2, 3, 4]


def test_anchor_slots_rejects_missing_anchor():
    members = [m for m in _pool(OWN) if m["name"] != "vol_20d"]
    with pytest.raises(ValueError, match="missing anchors"):
        baseline.anchor_slots(members)


def test_anchor_slots_rejects_duplicate_anchor():
    members = _pool(OWN) + [_member("vol_20d", 0.01)]
    with pytest.raises(ValueError, match="twice"):
        baseline.anchor_slots(members)


def test_anchor_weights_reads_the_member_list():
    assert baseline.anchor_weights(_pool(OWN)) == pytest.approx(OWN)


# --- estimators ------------------------------------------------------------

def test_delivered_is_the_identity_and_is_a_copy():
    members = _pool(OWN, mined={"alpha7": 0.02})
    out = baseline.estimate(members, mode="delivered")
    assert [m["weight"] for m in out] == [m["weight"] for m in members]
    out[0]["weight"] = 99.0
    assert members[0]["weight"] == pytest.approx(OWN["lnamihud_20d"])


def test_equal_sets_equal_magnitude_with_own_signs():
    members = _pool(OWN)
    out = baseline.anchor_weights(baseline.estimate(members, mode="equal"))
    size = np.mean(np.abs(list(OWN.values())))
    for name in baseline.ANCHORS:
        assert out[name] == pytest.approx(np.sign(OWN[name]) * size)
    assert out["ret_20d"] < 0 < out["lnto_20d"]


def test_equal_keeps_a_zero_weight_at_zero():
    weights = dict(OWN, vol_20d=0.0)
    out = baseline.anchor_weights(baseline.estimate(_pool(weights), mode="equal"))
    assert out["vol_20d"] == 0.0


def test_equal_is_idempotent():
    once = baseline.anchor_weights(baseline.estimate(_pool(OWN), mode="equal"))
    twice = baseline.anchor_weights(baseline.estimate(_pool(once), mode="equal"))
    assert once == pytest.approx(twice)


def test_shrink_is_the_componentwise_midpoint_at_half():
    members = _pool(OWN)
    equal = baseline.anchor_weights(baseline.estimate(members, mode="equal"))
    half = baseline.anchor_weights(baseline.estimate(members, mode="shrink", lam=0.5))
    for name in baseline.ANCHORS:
        assert half[name] == pytest.approx(0.5 * OWN[name] + 0.5 * equal[name])


def test_shrink_endpoints_are_delivered_and_equal():
    members = _pool(OWN)
    zero = baseline.anchor_weights(baseline.estimate(members, mode="shrink", lam=0.0))
    one = baseline.anchor_weights(baseline.estimate(members, mode="shrink", lam=1.0))
    assert zero == pytest.approx(OWN)
    assert one == pytest.approx(baseline.anchor_weights(baseline.estimate(members, mode="equal")))


def test_shrink_never_leaves_the_interval():
    members = _pool(OWN)
    equal = baseline.anchor_weights(baseline.estimate(members, mode="equal"))
    for lam in (0.1, 0.25, 0.9):
        out = baseline.anchor_weights(baseline.estimate(members, mode="shrink", lam=lam))
        for name in baseline.ANCHORS:
            low, high = sorted((OWN[name], equal[name]))
            assert low - 1e-15 <= out[name] <= high + 1e-15


def test_frozen_uses_the_reference_and_insists_on_it():
    members = _pool(OWN, mined={"alpha7": 0.02})
    reference = {name: 0.5 for name in baseline.ANCHORS}
    out = baseline.anchor_weights(baseline.estimate(members, mode="frozen", reference=reference))
    assert out == pytest.approx(reference)
    with pytest.raises(ValueError, match="reference"):
        baseline.estimate(members, mode="frozen")


def test_frozen_rejects_an_incomplete_reference():
    members = _pool(OWN)
    with pytest.raises(ValueError, match="missing anchors"):
        baseline.estimate(members, mode="frozen", reference={"lnamihud_20d": 1.0})


def test_no_mined_member_is_ever_touched():
    members = _pool(OWN, mined={"alpha7": 0.02, "alpha9": -0.011})
    for estimator in baseline.ESTIMATORS:
        mode, lam = replay._parse(estimator)
        out = baseline.estimate(members, mode=mode, lam=lam,
                                reference={name: 0.1 for name in baseline.ANCHORS})
        assert [m["formula"] for m in out] == [m["formula"] for m in members]
        assert out[5]["weight"] == pytest.approx(0.02)
        assert out[6]["weight"] == pytest.approx(-0.011)


def test_estimator_names_round_trip():
    for name in baseline.ESTIMATORS:
        mode, lam = replay._parse(name)
        assert baseline.estimator_name(mode, lam) == name
    with pytest.raises(ValueError):
        baseline.estimator_name("shrink", 1.5)
    with pytest.raises(ValueError):
        baseline.estimator_name("nonsense")


def test_compare_counts_moved_weights():
    out = baseline.compare(OWN, dict(OWN))
    assert out == {"max_abs_diff": 0.0, "mean_abs_diff": 0.0, "relative_max": 0.0,
                   "moved": 0, "n": 5}
    moved = baseline.compare(OWN, dict(OWN, ret_20d=0.5))
    assert moved["moved"] == 1
    assert moved["max_abs_diff"] == pytest.approx(abs(0.5 - OWN["ret_20d"]))


# --- replay plumbing -------------------------------------------------------

def _write_pool(root, fold, arm, seed, step, members):
    path = root / "folds" / f"fold{fold}" / "search" / f"{arm}_{seed}" / f"pool_{step:06d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"members": members}))
    return path


def test_step0_accepts_agreeing_seeds_and_rejects_disagreement(tmp_path):
    members = _pool(OWN)
    for seed in (41, 42):
        _write_pool(tmp_path, 0, "dfq", seed, 0, members)
    assert replay.step0(tmp_path, 0, (41, 42))[0]["weight"] == pytest.approx(OWN["lnamihud_20d"])
    _write_pool(tmp_path, 1, "dfq", 41, 0, members)
    _write_pool(tmp_path, 1, "dfq", 42, 0, _pool(dict(OWN, vol_20d=0.9)))
    with pytest.raises(RuntimeError, match="differs"):
        replay.step0(tmp_path, 1, (41, 42))


def test_step0_missing_pool_is_an_error_not_a_rebuild(tmp_path):
    with pytest.raises(FileNotFoundError):
        replay.step0(tmp_path, 3, (41,))


def test_paired_returns_the_registered_keys():
    index = np.arange("2024-04-01", "2024-06-01", dtype="datetime64[D]")
    rng = np.random.default_rng(7)
    left = np.Series = None  # noqa: F841  (kept out of the assertion path)
    import pandas as pd
    frame = pd.DataFrame({"left": rng.normal(0, 0.001, len(index)),
                          "right": rng.normal(0, 0.001, len(index))}, index=pd.DatetimeIndex(index))
    out = power.paired(frame["left"], frame["right"], [("2024-04-01", "2024-05-31")])
    for key in ("days", "mean_bp", "block_low_bp", "block_high_bp", "block_days",
                "se_bp", "mde"):
        assert key in out
    assert out["block_days"] == 5
    assert {"mde_bp", "z_alpha", "z_power"} <= set(out["mde"])


def test_powered_interval_excludes_zero_when_the_difference_is_large():
    import pandas as pd
    index = pd.date_range("2024-04-01", "2024-05-31", freq="D")
    left = pd.Series(0.004, index=index)
    right = pd.Series(0.0, index=index)
    out = power.paired(left, right, [("2024-04-01", "2024-05-31")])
    assert out["mean_bp"] == pytest.approx(40.0)
    assert out["block_low_bp"] > 0


# --- registration ----------------------------------------------------------

def test_registration_freezes_the_gate():
    reg = prereg.REGISTRATION
    assert reg["gate_S0"]["order"] == list(baseline.GATE_ORDER)
    assert reg["gate_S0"]["condition_a"]["threshold_bp_per_day"] == 5.0
    assert reg["gate_S0"]["condition_b"]["threshold_bp_per_day"] == 0.5
    assert reg["estimators"]["primary"] == "shrink0.50"
    assert reg["negative_control"]["repeats_per_fold"] == 3
    assert reg["inference"]["block_days"] == 5
    assert reg["inference"]["seed"] == 20261209


def test_registration_digest_is_stable():
    from Reinforcement_Learning.dfq_v5 import common
    assert common.combined(prereg.REGISTRATION) == common.combined(prereg.REGISTRATION)
    assert prereg.payload()["digest"] == common.combined(prereg.REGISTRATION)


def test_permutation_seeds_are_distinct_and_registered():
    assert permute.REPEATS == len(permute.SEEDS) == 3
    assert len(set(permute.SEEDS)) == 3
    assert permute.BLOCK_DAYS == 5


# --- verification ----------------------------------------------------------

def test_static_scan_is_clean_on_the_package():
    result = verify.static_scan()
    assert result["clean"], result["findings"]


def test_static_scan_catches_a_planted_pattern(tmp_path):
    planted = tmp_path / "leak.py"
    planted.write_text("def f(x):\n    return x.shift(-1).fillna(0)\n")
    result = verify.static_scan([planted])
    assert not result["clean"]
    assert {f["kind"] for f in result["findings"]} == {"negative_shift"}


def test_summarise_reports_sd_over_draws():
    records = [
        {"fold": 0, "drift": {"perm1_delivered": {"days": 50, "mean_bp": 2.0, "sd_bp": 1.0,
                                                  "weight_diff": {"max_abs_diff": 0.01}}},
         "reproduction": {"max_abs_diff": 0.0}},
        {"fold": 1, "drift": {"perm1_delivered": {"days": 50, "mean_bp": 4.0, "sd_bp": 1.0,
                                                  "weight_diff": {"max_abs_diff": 0.02}}},
         "reproduction": {"max_abs_diff": 0.0}},
    ]
    out = permute.summarise(records, estimators=("delivered",))
    entry = out["estimators"]["delivered"]
    assert entry["draws"] == 2
    assert entry["mean_bp"] == pytest.approx(3.0)
    assert entry["sd_bp"] == pytest.approx(np.std([2.0, 4.0], ddof=1))
    assert entry["weight_max_abs_diff_max"] == pytest.approx(0.02)


# --- gate v2: the paired increment, not the baseline level ------------------

def _records(values_by_fold):
    return [{"fold": fold, "increment": {"dfq1024": {name: {"delta_bp": value, "days": 58}
                                                     for name, value in draws.items()}}}
            for fold, draws in values_by_fold.items()]


def test_increment_drift_pools_within_fold_spread():
    from Reinforcement_Learning.dfq_v5 import gate
    draws = {"real": 0.0, "permA": 1.0, "permB": 2.0, "permC": 3.0}
    out = gate.increment_drift(_records({0: draws, 1: draws}))
    # per fold: mean 1.5, ss = 5.0 ; pooled: 10.0 / (8 - 2) df
    assert out["draws"] == 8
    assert out["df"] == 6
    assert out["mean_bp"] == pytest.approx(1.5)
    assert out["sd_bp"] == pytest.approx(np.sqrt(10.0 / 6.0))


def test_increment_drift_separates_a_stable_fold_from_a_moving_one():
    from Reinforcement_Learning.dfq_v5 import gate
    out = gate.increment_drift(_records({0: {"real": 0.0, "permA": 0.0, "permB": 0.0},
                                         1: {"real": 0.0, "permA": 5.0, "permB": 10.0}}))
    assert out["per_fold"]["fold0"]["sd_bp"] == pytest.approx(0.0)
    assert out["per_fold"]["fold1"]["sd_bp"] == pytest.approx(5.0)


def test_increment_drift_without_the_block_is_empty_not_zero():
    from Reinforcement_Learning.dfq_v5 import gate
    out = gate.increment_drift([{"fold": 0}])
    assert out["draws"] == 0
    assert out["sd_bp"] is None


def _perm_records(sd_values, weight_move=0.05):
    return [{"fold": fold, "increment": {"dfq1024": {name: {"delta_bp": value, "days": 58}
                                                     for name, value in
                                                     dict(zip(("real", "permA", "permB"), draws)).items()}},
             "drift": {f"permA_{est}": {"weight_diff": {"max_abs_diff": weight_move}}
                       for est in baseline.ESTIMATORS}}
            for fold, draws in enumerate(sd_values)]


def test_gate_v2_reports_a_pass_when_the_increment_barely_moves():
    from Reinforcement_Learning.dfq_v5 import gate
    block0 = {"comparisons": {f"dfq1024_{name}-baseline": {"primary_5d": {
        "mean_bp": 0.5, "block_low_bp": -0.5, "block_high_bp": 1.5, "se_bp": 0.6}}
        for name in ("delivered", "shrink0.50", "equal")}}
    out = gate.evaluate(_perm_records([(0.0, 0.1, -0.1)] * 4), block0)
    assert out["S0_v2"] == "passed"
    assert out["increment_drift"]["sd_bp"] <= 1.0


def test_gate_v2_fails_when_the_increment_moves_more_than_the_threshold():
    from Reinforcement_Learning.dfq_v5 import gate
    block0 = {"comparisons": {f"dfq1024_{name}-baseline": {"primary_5d": {
        "mean_bp": 0.5, "block_low_bp": -0.5, "block_high_bp": 1.5, "se_bp": 0.6}}
        for name in ("delivered", "shrink0.50", "equal")}}
    out = gate.evaluate(_perm_records([(0.0, 6.0, -6.0)] * 4), block0)
    assert out["S0_v2"] == "failed"
    assert "cannot carry an accept/reject decision" in out["reading"]


def test_gate_v2_refuses_to_pass_without_power():
    from Reinforcement_Learning.dfq_v5 import gate
    block0 = {"comparisons": {f"dfq1024_{name}-baseline": {"primary_5d": {
        "mean_bp": 0.5, "block_low_bp": -0.5, "block_high_bp": 1.5, "se_bp": 0.6}}
        for name in ("delivered", "shrink0.50", "equal")}}
    out = gate.evaluate(_perm_records([(0.0, 0.0, 0.0)] * 4, weight_move=1e-6), block0)
    assert out["powered"] is False
    assert out["S0_v2"] == "failed"


def test_gate_v2_crowns_no_estimator():
    from Reinforcement_Learning.dfq_v5 import gate
    assert "no_crowning" in gate.GATE_V2["reported_alongside"]
    assert gate.GATE_V2["threshold_bp_per_day"] == 1.0
    assert "paired difference" in gate.GATE_V2["why"] or "difference" in gate.GATE_V2["why"]


def test_baseline_advance_rule_order_and_outcomes():
    """Spread is checked first: an unresolved baseline pauses, it does not "fail"."""
    from Reinforcement_Learning.dfq_v5 import baseline
    assert baseline.ADVANCE_ORDER == ("spread", "positivity", "lower_bound")
    assert baseline.ADVANCE_SPREAD_MAX_BP == 1.0

    def draws(means, lows):
        return {name: {"mean_bp": m, "block_low_bp": lo}
                for name, m, lo in zip(baseline.ADVANCE_ESTIMATORS, means, lows)}

    # All three positive, worst lower bound above zero, spread inside the bound.
    good = baseline.advance_decision(draws([1.0, 1.5, 2.0], [0.1, 0.2, 0.3]))
    assert good["outcome"] == "advance" and good["advanced"] is True

    # Spread over one bp/day pauses even though every lower bound is positive.
    paused = baseline.advance_decision(draws([0.078, 0.867, 1.385], [0.1, 0.2, 0.3]))
    assert paused["outcome"] == "pause" and paused["advanced"] is False
    assert paused["checks"]["spread"]["pass"] is False

    # Spread is within the bound, but a point estimate is not positive: the
    # combination fails outright.
    negative = baseline.advance_decision(draws([-0.1, 0.5, 0.6], [0.1, 0.2, 0.3]))
    assert negative["outcome"] == "failed"
    assert negative["checks"]["positivity"]["pass"] is False

    # Positive point estimates under a lower bound that touches zero: fails.
    straddle = baseline.advance_decision(draws([0.5, 0.6, 0.7], [-0.2, 0.2, 0.3]))
    assert straddle["outcome"] == "failed"
    assert straddle["checks"]["lower_bound"]["pass"] is False

    # Missing estimator: no verdict.
    partial = baseline.advance_decision({"delivered": {"mean_bp": 1.0, "block_low_bp": 0.1}})
    assert partial["outcome"] == "infeasible"


# ---------------------------------------------------------------------------
# Block 1 — the dedup rule as a computed verdict
# ---------------------------------------------------------------------------

def _fake_corpus(*, factors=None, members=None, log=None):
    from types import SimpleNamespace
    factors = factors or {}
    members = members or {}
    log_by_token = {}
    for row in (log or []):
        token = str(row.get("semantic_key") or "").split("|")[0]
        log_by_token.setdefault(token, []).append(row)
    return SimpleNamespace(factor_names=factors, member_formulas=members,
                           log_by_token=log_by_token, log=list(log or []),
                           sizes=lambda: {"factors": len(factors),
                                          "member_formulas": len(members),
                                          "log_rows": len(log or []),
                                          "log_tokens": len(log_by_token)})


def _cand(**kw):
    from Reinforcement_Learning.dfq_v5 import fixed_set
    base = dict(name="brand_new", formula="TsMean(newfield, 20)", mechanism=("fresh_token",),
                inputs=("newfield",), direction=1, control="level alone",
                rejection="RankIC ~ 0")
    base.update(kw)
    return fixed_set.Candidate(**base)


def test_fixed_set_admits_a_candidate_with_no_collision():
    from Reinforcement_Learning.dfq_v5 import fixed_set
    out = fixed_set.audit(_cand(), _fake_corpus())
    assert out["verdict"] == "admit"
    assert out["blocking"] == []


def test_fixed_set_rejects_a_renamed_factor_script():
    from Reinforcement_Learning.dfq_v5 import fixed_set
    out = fixed_set.audit(_cand(name="downside_share_persistence_factor"),
                          _fake_corpus(factors={"downside_share_persistence_factor": "src"}))
    assert out["verdict"] == "reject"
    assert "name_collision" in out["blocking"]


def test_fixed_set_rejects_a_formula_already_scored_in_a_pool():
    from Reinforcement_Learning.dfq_v5 import fixed_set
    out = fixed_set.audit(_cand(formula="TsMean( newfield ,  20)"),
                          _fake_corpus(members={fixed_set._norm("TsMean(newfield, 20)"): "TsMean(newfield, 20)"}))
    assert out["verdict"] == "reject"
    assert "formula_collision" in out["blocking"]


def test_fixed_set_records_a_same_token_rejection_without_blocking_it():
    """A rejected sibling is evidence about a mechanism, not a veto on a construction.

    The old factor, its verdict and its source still have to be visible on the
    candidate's record — a demoted check is not a deleted check.
    """
    from Reinforcement_Learning.dfq_v5 import fixed_set
    log = [{"factor_id": "jump_intensity_factor", "semantic_key": "fresh_token|-|-|premium|rank",
            "decision_class": "STATISTICAL_REJECT", "rankic": 0.0032,
            "evidence_plan_ref": "outputs/plan.json#ep_jump"}]
    out = fixed_set.audit(_cand(), _fake_corpus(log=log))
    assert out["verdict"] == "admit"
    assert "token_closed" not in out["blocking"]
    assert "token_closed" in out["risks"]
    assert out["eligibility"] == "label_free_recheck"
    closed = [c for c in out["checks"] if c["check"] == "token_closed"][0]
    assert closed["hit"] is True
    history = closed["detail"][0]["history"][0]
    assert history["factor_id"] == "jump_intensity_factor"
    assert history["decision_class"] == "STATISTICAL_REJECT"
    assert history["source"] == "outputs/plan.json#ep_jump"


def test_fixed_set_a_token_hit_never_confers_return_eligibility():
    """Admission buys a rebuild, not a label read. The two are separate fields."""
    from Reinforcement_Learning.dfq_v5 import fixed_set
    log = [{"factor_id": "jump_intensity_factor", "semantic_key": "fresh_token|-|-|premium|rank",
            "decision_class": "STATISTICAL_REJECT"}]
    result = fixed_set.audit_all([_cand()], _fake_corpus(log=log))
    decision = fixed_set.decision_block1(result)
    assert decision["K"] == 1
    assert decision["label_free_recheck"] == ["brand_new"]
    assert decision["returns_runnable"] == []


def test_fixed_set_override_is_still_recorded_on_a_demoted_check():
    from Reinforcement_Learning.dfq_v5 import fixed_set
    log = [{"factor_id": "jump_intensity_factor", "semantic_key": "fresh_token|-|-|premium|rank",
            "decision_class": "STATISTICAL_REJECT", "rankic": 0.0032}]
    out = fixed_set.audit(_cand(prior_rejection_override="not jump_intensity: uses intraday only"),
                          _fake_corpus(log=log))
    assert out["verdict"] == "admit"
    closed = [c for c in out["checks"] if c["check"] == "token_closed"][0]
    assert closed["override"] == "not jump_intensity: uses intraday only"
    assert closed["hit"] is True


def test_fixed_set_a_live_token_is_not_blocked_by_a_sibling_rejection():
    """`idio_vol` carries both an accept and five rejects; the accept keeps it open."""
    from Reinforcement_Learning.dfq_v5 import fixed_set
    log = [{"factor_id": "Idio_Vol_Factor", "semantic_key": "fresh_token|-|-|premium|rank",
            "decision_class": "ACCEPTED"},
           {"factor_id": "Idio_Vol_Anchor_Interact_Factor",
            "semantic_key": "fresh_token|-|-|premium|rank", "decision_class": "STATISTICAL_REJECT"}]
    out = fixed_set.audit(_cand(), _fake_corpus(log=log))
    assert out["verdict"] == "admit"
    live = [c for c in out["checks"] if c["check"] == "token_live"][0]
    assert live["detail"][0]["accepted"] == ["Idio_Vol_Factor"]
    assert "token_closed" not in out["blocking"]


def test_fixed_set_blocks_at_the_library_redundancy_threshold():
    """Only the *complete-factor* correlation may reject, at the library's own 0.85."""
    from Reinforcement_Learning.dfq_v5 import fixed_set
    cand = _cand(neighbour="reference_factor")
    hot = fixed_set.audit(cand, _fake_corpus(), factor_measured={"reference_factor": 0.99})
    assert hot["verdict"] == "reject" and "factor_redundancy" in hot["blocking"]
    warm = fixed_set.audit(cand, _fake_corpus(), factor_measured={"reference_factor": 0.84})
    assert warm["verdict"] == "admit"
    assert fixed_set.REDUNDANCY_RHO == 0.85


def test_raw_field_correlation_is_not_a_complete_factor_verdict():
    """A raw-input rho above the threshold must not be reported as factor redundancy.

    Two collinear inputs say nothing about how the factors built from them rank.
    The field check fires as a hint and the factor check stays ``measured: False``,
    which is the difference between "worth a look" and "formally redundant".
    """
    from Reinforcement_Learning.dfq_v5 import fixed_set
    cand = _cand(redundancy_pairs=(("bipower", "rv"),), neighbour="reference_factor")
    out = fixed_set.audit(cand, _fake_corpus(), {"bipower|rv": 0.99})
    assert out["verdict"] == "admit"
    assert out["blocking"] == []
    field = [c for c in out["checks"] if c["check"] == "field_redundancy"][0]
    assert field["hit"] is True and field["blocking"] is False
    assert field["detail"][0]["over"] is True
    factor = [c for c in out["checks"] if c["check"] == "factor_redundancy"][0]
    assert factor["hit"] is False
    assert factor["measured"] is False
    assert "field_redundancy" in out["risks"]
    assert "factor_redundancy" not in out["risks"]


def test_fixed_set_unmeasured_redundancy_does_not_silently_pass_or_block():
    from Reinforcement_Learning.dfq_v5 import fixed_set
    out = fixed_set.audit(_cand(redundancy_pairs=(("a", "b"),)), _fake_corpus(), {})
    red = [c for c in out["checks"] if c["check"] == "field_redundancy"][0]
    assert red["hit"] is False
    assert red["unmeasured"] == [["a", "b"]]


def test_fixed_set_unused_inputs_are_reported_but_do_not_block():
    from Reinforcement_Learning.dfq_v5 import fixed_set
    out = fixed_set.audit(_cand(inputs=("field_nobody_uses",)),
                          _fake_corpus(factors={"some_factor": "unrelated source"}))
    assert out["verdict"] == "admit"
    unused = [c for c in out["checks"] if c["check"] == "inputs_unused"][0]
    assert unused["hit"] is True


_RHO = {"bipower_variation_5m_daily_v5|realized_vol_5m_daily": 0.9897,
        "realized_quarticity_5m_daily_v5|realized_vol_5m_daily": 0.9502}
"""Raw-input cross-sectional rank correlation, 2024-04-01..2024-11-30, no labels.

These are *field* correlations. They are a prefilter, and on their own they are
not allowed to produce a verdict on a factor.
"""


def test_fixed_set_all_eight_probes_admit_when_nothing_blocks():
    """The demoted rule, applied to the real archives, admits every probe.

    Whether they may then be traded is a different question with a different
    answer: ``returns_runnable`` stays empty.
    """
    from Reinforcement_Learning.dfq_v5 import fixed_set
    out = fixed_set.audit_all()
    assert len(out["admitted"]) == 8
    assert out["blocked"] == []
    assert out["K"] == 8


def test_fixed_set_real_archives_record_six_token_hits_and_two_field_hints():
    """Against the real corpus the risks are visible, and none of them blocks."""
    from Reinforcement_Learning.dfq_v5 import fixed_set
    out = fixed_set.audit_all(field_measured=_RHO)
    assert out["corpus"]["factors"] > 100
    assert out["corpus"]["member_formulas"] > 1000
    assert out["corpus"]["log_tokens"] > 50
    assert out["K"] == 8
    assert len(out["admitted"]) == 8
    for row in out["probed"]:
        assert row["verdict"] == "admit", row["candidate"]["name"]
        assert row["blocking"] == []
    reasons = {r["candidate"]["name"]: r["risks"] for r in out["probed"]}
    assert "token_closed" in reasons["funding_carry_level"]
    assert "field_redundancy" in reasons["bipower_continuous_variance_premium"]
    # The field hint must not have been promoted into a complete-factor verdict.
    assert "factor_redundancy" not in reasons["bipower_continuous_variance_premium"]


def test_block1_decision_separates_recheck_from_return_eligibility():
    from Reinforcement_Learning.dfq_v5 import fixed_set
    d = fixed_set.decision_block1(fixed_set.audit_all(field_measured=_RHO))
    assert d["K"] == 8
    assert d["blocking_reasons"] == {}
    assert d["risk_reasons"] == {"token_closed": 6, "field_redundancy": 2}
    assert len(d["label_free_recheck"]) == 8
    assert d["returns_runnable"] == []
    assert d["S1"] == "not evaluable" and d["S3"] == "not evaluable"
    assert d["labels_read"] == 0
    assert "label-free recheck" in d["verdict"] and "return read" in d["verdict"]


# ---------------------------------------------------------------------------
# Block 1 v2 — one candidate rebuilt without labels
# ---------------------------------------------------------------------------

def test_recheck_replacement_charges_a_name_that_exists_on_one_side_only():
    """The alignment fix matters: an unaligned subtraction drops one-sided names."""
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import recheck
    a = pd.Series({"x": 0.5, "y": 0.5})
    b = pd.Series({"x": 0.5, "z": 0.5})
    out = recheck._replacement(a, b)
    assert abs(out["turnover"] - 0.5) < 1e-12
    assert abs(out["name_replacement"] - 1.0) < 1e-12
    assert out["names_a"] == 2 and out["names_b"] == 2


def test_recheck_neutral_gate_keeps_triggered_order_and_ties_the_rest():
    """The primary definition, pinned: triggered names keep the body, the rest share
    one value per day, and a missing body stays missing."""
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import recheck
    body = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0], "d": [4.0]})
    gate = pd.DataFrame({"a": [False], "b": [True], "c": [False], "d": [True]})
    out = recheck.apply_neutral_gate(body, gate)
    assert out.loc[0, "b"] == 2.0 and out.loc[0, "d"] == 4.0
    assert out.loc[0, "a"] == out.loc[0, "c"] == 2.5
    assert out.loc[0, "d"] - out.loc[0, "b"] == 2.0

    holed = pd.DataFrame({"a": [float("nan")], "b": [2.0], "c": [3.0], "d": [4.0]})
    out2 = recheck.apply_neutral_gate(holed, gate)
    assert pd.isna(out2.loc[0, "a"])


def test_recheck_label_free_gate_needs_both_references_and_both_halves():
    from Reinforcement_Learning.dfq_v5 import recheck
    ok = {"hit_fraction": 0.9, "hit_fraction_early": 0.9, "hit_fraction_late": 0.9}
    assert recheck.gate_decision(ok, ok, {"rho": 0.4})["passed"]
    late_flat = {"hit_fraction": 0.7, "hit_fraction_early": 0.9, "hit_fraction_late": 0.1}
    failed = recheck.gate_decision(ok, late_flat, {"rho": 0.4})
    assert not failed["passed"]
    assert "only in one half" in failed["reason"]


def test_recheck_a_high_correlation_fails_even_when_the_book_moves():
    from Reinforcement_Learning.dfq_v5 import recheck
    big = {"hit_fraction": 1.0, "hit_fraction_early": 1.0, "hit_fraction_late": 1.0}
    out = recheck.gate_decision(big, big, {"rho": 0.90})
    assert not out["passed"]
    assert "redundant" in out["reason"]


def test_recheck_a_post_cutoff_listing_is_not_a_lookahead():
    """A column the truncated build never sees is harmless only if it was empty."""
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import recheck
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    full = pd.DataFrame({"a": [1.0, 2.0], "listed_later": [np.nan, np.nan]}, index=dates)
    trunc = pd.DataFrame({"a": [1.0, 2.0]}, index=dates)
    gap = recheck._columns_only_in_full(full, trunc, pd.Timestamp("2024-01-02"))
    assert gap["extra"] == ["listed_later"] and gap["extra_all_empty"]

    leaky = full.copy()
    leaky["listed_later"] = [1.0, 2.0]
    gap2 = recheck._columns_only_in_full(leaky, trunc, pd.Timestamp("2024-01-02"))
    assert not gap2["extra_all_empty"]


def test_recheck_power_budget_asks_for_more_days_than_the_sample_holds():
    from Reinforcement_Learning.dfq_v5 import recheck
    out = recheck.power_budget(None, true_effect=3.0, lower_target=2.0)
    row = out["blocks"]["block_5"]
    assert out["days_available"] > 0
    assert row["mde_bp"] > 2.0
    assert row["q3_days_needed"] > out["days_available"]


def test_recheck_power_budget_keeps_the_two_sample_size_questions_apart():
    """MDE <= target and "lower bound > target" are different formulas.

    Reporting only one of them makes the two day counts look contradictory, so the
    artefact has to carry both with the assumption each one rests on.
    """
    from Reinforcement_Learning.dfq_v5 import recheck
    out = recheck.power_budget(None, true_effect=2.0, lower_target=2.0)

    # At truth == target no finite sample puts the lower bound above the target.
    assert out["blocks"]["block_5"]["q3_days_needed"] is None

    # Shrinking the MDE to the target: a finite, computable number of days.
    mde_plan = out["mde_target"]["mde_2"]
    assert mde_plan["days_needed"] > out["days_available"]
    assert mde_plan["days_short"] == mde_plan["days_needed"] - out["days_available"]

    # Getting the lower bound above the target needs a truth strictly above it, and
    # a looser truth needs fewer days. At truth = target there is deliberately no row.
    plan = out["lower_bound_plan"]
    assert "truth_2" not in plan
    assert plan["truth_2.5"]["days_needed"] > plan["truth_3"]["days_needed"]

    # The two questions must not be confused: a higher truth makes the lower-bound
    # question cheaper, while the MDE question does not depend on the truth at all.
    assert mde_plan["blocks_needed_exact"] != plan["truth_3"]["blocks_needed_exact"]


# ---------------------------------------------------------------------------
# Block 1 round 3 — common-pool regrouping and the matched-persistence control
# ---------------------------------------------------------------------------

def test_matched_common_pool_requires_all_three_signals():
    """A name is common only if it is eligible *and* finite on all three signals."""
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    index = pd.to_datetime(["2024-04-01"])
    cols = ["both", "no_neighbour", "not_eligible"]
    body = pd.DataFrame([[1.0, 2.0, 3.0]], index=index, columns=cols)
    neigh = pd.DataFrame([[1.0, np.nan, 3.0]], index=index, columns=cols)
    eligible = pd.DataFrame([[True, True, False]], index=index, columns=cols)
    panel = {"body": body, "neighbour": neigh, "eligible": eligible}
    mask = matched.common_mask(panel)
    assert list(mask.columns[mask.loc[index[0]]]) == ["both"]


def test_matched_projection_carries_the_frozen_score_without_recomputing():
    """The gate quantile and the neutral median stay the ones frozen on the full pool."""
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    index = pd.to_datetime(["2024-04-01"])
    cols = ["a", "b", "c", "d"]
    body = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=index, columns=cols)
    gate = pd.DataFrame([[False, True, True, False]], index=index, columns=cols)
    gated = body.where(gate, 2.5)          # neutral is the full-pool median
    mask = pd.DataFrame([[True, True, False, True]], index=index, columns=cols)
    panel = {"body": body, "gate": gate, "gated": gated, "ungated": body,
             "neighbour": body, "eligible": pd.DataFrame(True, index=index, columns=cols)}
    out = matched.project(panel, mask)
    # 'c' was triggered but is outside the pool: dropped, not re-neutralised.
    assert np.isnan(out["gated"].loc[index[0], "c"])
    # 'd' keeps the value it had under the frozen neutral fill (2.5), not a new median.
    assert out["gated"].loc[index[0], "d"] == 2.5
    # 'b' keeps its body.
    assert out["gated"].loc[index[0], "b"] == 2.0


def test_matched_order_changes_the_rank_when_support_differs():
    """Grouping before intersecting ranks a name against a different cross-section."""
    from Reinforcement_Learning.dfq_v5 import matched
    demo = matched.order_matters_demo()
    assert demo["differ"] is True
    assert demo["group_then_intersect"]["right_top"]["b"] > 0
    assert "b" not in demo["intersect_then_group"]["right_top"]


def test_matched_tie_order_invariance_survives_a_real_column_reorder():
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    index = pd.date_range("2024-04-01", periods=3, freq="D")
    rng = np.random.default_rng(3)
    values = pd.DataFrame(rng.normal(size=(3, 20)), index=index,
                          columns=[f"s{i}" for i in range(20)])
    # A deliberate tie block: five identical values on every day.
    values.iloc[:, :5] = 0.25
    out = matched.tie_order_invariance(values, list(index))
    assert out["max_abs_diff"] == 0.0


def test_matched_random_path_reproduces_count_and_overlap():
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    index = pd.date_range("2024-04-01", periods=6, freq="D")
    common = np.ones((6, 12), dtype=bool)
    real = np.zeros((6, 12), dtype=bool)
    real[:, :5] = True                       # a fixed block, overlap 5
    common_frame = pd.DataFrame(common, index=index, columns=[f"s{i}" for i in range(12)])
    gate_frame = pd.DataFrame(real, index=index, columns=common_frame.columns)
    panel = {"mask": common_frame, "gate": gate_frame}
    targets = matched.matched_targets(panel, list(index))
    assert list(targets["k"]) == [5] * 6
    assert list(targets["r"]) == [0] + [5] * 5

    rng = np.random.default_rng(11)
    chosen, reason = matched.draw_path(common, targets, rng)
    assert reason is None
    check = matched.verify_path(chosen, targets)
    assert check["count_ok"] and check["overlap_ok"]
    assert chosen.sum(axis=1).tolist() == [5] * 6


def test_matched_infeasible_path_is_discarded_not_repaired():
    """When yesterday's draw cannot supply r_t, the whole path dies."""
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    index = pd.date_range("2024-04-01", periods=2, freq="D")
    # Day 1 common pool is disjoint from day 2: no name can be retained.
    common = np.array([[True] * 6 + [False] * 6, [False] * 6 + [True] * 6])
    targets = {"k": np.array([3, 3]), "r": np.array([0, 2]),
               "adjacent": np.array([False, True])}
    chosen, reason = matched.draw_path(common, targets, np.random.default_rng(1))
    assert chosen is None
    assert "retained names" in reason


def test_matched_decision_needs_the_percentile_the_margin_and_both_halves():
    from Reinforcement_Learning.dfq_v5 import matched
    retained = {"vs_neighbour": {"pass": True}, "vs_ungated": {"pass": True},
                "correlation": {"pass": True}}
    paths = [{"turnover_g5_median": 0.50, "turnover_g5_median_early": 0.50,
              "turnover_g5_median_late": 0.50} for _ in range(200)]
    real = {"turnover_g5_median": 0.60, "turnover_g5_median_early": 0.61,
            "turnover_g5_median_late": 0.59}
    out = matched.matched_decision(real, paths, retained)
    assert out["outcome"] == "evaluated"
    assert out["passed"]
    # Clears the percentile but by less than five points.
    thin = dict(real, turnover_g5_median=0.53)
    out = matched.matched_decision(thin, paths, retained)
    assert out["outcome"] == "evaluated"
    assert not out["passed"]
    assert not out["checks"]["excess_over_matched_median"]["pass"]
    # Large enough, but only in one half.
    lopsided = dict(real, turnover_g5_median_late=0.10)
    out2 = matched.matched_decision(lopsided, paths, retained)
    assert not out2["passed"]
    assert not out2["checks"]["late_above_matched_median"]["pass"]


def test_matched_decision_never_emits_a_verdict_on_an_empty_or_thin_distribution():
    """An empty null is not a null the real value failed to clear.

    The first defect here was silent: with no paths the old code returned
    ``passed=False`` and the verdict "the difference disappears", which is an effect
    claim made from no control at all. With three paths it returned "the difference
    holds". Both are the wrong answer, and the second is the dangerous one.
    """
    from Reinforcement_Learning.dfq_v5 import matched
    retained = {"vs_neighbour": {"pass": True}, "vs_ungated": {"pass": True},
                "correlation": {"pass": True}}
    real = {"turnover_g5_median": 0.672, "turnover_g5_median_early": 0.672,
            "turnover_g5_median_late": 0.616}

    empty = matched.matched_decision(real, [], retained)
    assert empty["outcome"] == "infeasible"
    assert empty["passed"] is None
    assert empty["verdict"] == "无法裁决（空分布）"

    three = [{"turnover_g5_median": 0.5, "turnover_g5_median_early": 0.5,
              "turnover_g5_median_late": 0.5} for _ in range(3)]
    thin = matched.matched_decision(real, three, retained)
    assert thin["outcome"] == "insufficient"
    assert thin["passed"] is None
    assert thin["verdict"] == "证据不足"

    missing = matched.matched_decision(
        {"turnover_g5_median": None, "turnover_g5_median_early": None,
         "turnover_g5_median_late": None}, three, retained)
    assert missing["outcome"] == "infeasible"
    assert missing["verdict"] == "无法裁决（缺主统计量）"

    enough = matched.matched_decision(real, three and three * 67, retained)
    assert enough["outcome"] == "evaluated"
    assert isinstance(enough["passed"], bool)


def test_matched_minimum_paths_is_two_hundred():
    from Reinforcement_Learning.dfq_v5 import matched
    assert matched.MIN_PATHS == 200


def test_matched_block_bootstrap_pools_within_folds():
    """SE comes from the resampled mean, not from sd/sqrt(n) on the daily series."""
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    rng = np.random.default_rng(5)
    series = {fold: pd.Series(rng.normal(0, 10, 60)) for fold in range(2)}
    out = matched.block_bootstrap(series, 5, draws=300)
    assert out["block_days"] == 5
    assert out["days"] == 120
    assert set(out["fold_days"].values()) == {60}
    naive = 10 / (120 ** 0.5)
    assert out["se_bp"] > 0
    # Block sampling must not collapse to the i.i.d. figure.
    assert out["se_bp"] > naive * 0.5


def test_matched_power_reports_the_test_level_at_a_truth_equal_to_the_target():
    from Reinforcement_Learning.dfq_v5 import matched
    plan = matched.power_plan(draws=200)
    row = next(iter(plan["rows"].values()))
    assert abs(row["q3_probability_at_true_equal_target"] - 0.05) < 1e-12
    assert row["q3_effect_for_lower_bound_80"] > row["q3_effect_for_lower_bound_50"]
    assert row["days_for_mde_2"] > 0


def test_matched_power_scales_the_requirement_from_the_sample_in_hand():
    """``n_needed = n_current * (MDE_now / target) ** 2``, not ratio * block length.

    SE falls as 1/sqrt(n), so the bracket is dimensionless and has to be scaled by
    the paired days already in the archives. Scaling it by the block length instead
    understated the answer by ``n_current / block_days`` -- about 46x on the real
    archive (232 paired days, 5-day blocks).
    """
    from Reinforcement_Learning.dfq_v5 import matched
    plan = matched.power_plan(draws=200)
    n = plan["days_available"]
    assert n > 0
    for row in plan["rows"].values():
        expected = n * (row["mde_bp_80"] / 2.0) ** 2
        assert abs(row["days_for_mde_2"] - expected) < 1e-9
        assert abs(row["blocks_for_mde_2"] * row["block_days"] - expected) < 1e-9
        # A real sample requirement, expressed in the units the archive reports.
        assert row["days_for_mde_2"] > 1.0


def test_matched_one_five_day_block_yields_a_degenerate_zero_se():
    """The reason the old futility rule could never fire: one block resamples to itself."""
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    rng = np.random.default_rng(11)
    one_block = {fold: pd.Series(rng.normal(0, 10, 5)) for fold in range(2)}
    out = matched.block_bootstrap(one_block, 5, draws=200)
    assert abs(out["se_bp"]) < 1e-12  # numerically zero: every resample is the same block


def test_matched_futility_holds_instead_of_passing_on_the_first_block():
    """A 5-day block must report 'hold', never 'continue'.

    With the degenerate SE of 0.0 a rule reading "stop if SE > 0.804" passes
    everything; the gate has to distinguish "not measurable yet" from "measured and
    small".
    """
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    rng = np.random.default_rng(12)
    five = {fold: pd.Series(rng.normal(0, 0.5, 5)) for fold in range(2)}
    out = matched.futility_gate(five, block=5, draws=200)
    assert out["outcome"] == "insufficient"
    assert out["decision"] == "hold"
    assert out["se_bp"] is None
    assert out["mde_bp_80"] is None
    assert out["complete_blocks"] == 2


def test_matched_futility_needs_the_registered_block_count():
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    assert matched.FUTILITY_MIN_BLOCKS == 12
    rng = np.random.default_rng(13)
    short = {0: pd.Series(rng.normal(0, 0.5, 55))}
    assert matched.futility_gate(short, block=5, draws=100)["outcome"] == "insufficient"
    enough = {0: pd.Series(rng.normal(0, 0.5, 60))}
    out = matched.futility_gate(enough, block=5, draws=100)
    assert out["outcome"] == "evaluated"
    assert out["complete_blocks"] == 12
    assert out["se_bp"] is not None and out["se_bp"] > 0


def test_matched_futility_stops_when_the_prior_or_the_realised_se_is_too_large():
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    rng = np.random.default_rng(14)
    small = {0: pd.Series(rng.normal(0, 0.5, 60))}
    assert abs(matched.SE_STOP_BP - 0.8043) < 5e-4

    # The prior alone can stop the design before a single day is read.
    prior = matched.futility_gate(small, block=5, sigma_prior_bp=0.9)
    assert prior["outcome"] == "stop_prior"
    assert prior["decision"] == "stop"

    # Quiet enough to continue, noisy enough to stop, same block count.
    assert matched.futility_gate(small, block=5, draws=200)["decision"] == "continue"
    noisy = {0: pd.Series(rng.normal(0, 30, 60))}
    stopped = matched.futility_gate(noisy, block=5, draws=200)
    assert stopped["decision"] == "stop"
    assert stopped["se_bp"] > matched.SE_STOP_BP


def test_matched_fresh_pool_excludes_all_of_yesterday_so_retention_is_exact():
    """A dropped name must not come straight back and inflate the overlap.

    With the fresh pool taken as ``avail - keep``, yesterday's unkept names stay
    eligible and the realised overlap exceeds ``r_t``; the path then claims a
    persistence it does not have. Every draw here has to land on exactly ``r_t``.
    """
    import numpy as np
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    index = pd.date_range("2024-04-01", periods=5, freq="D")
    common = np.ones((5, 20), dtype=bool)
    targets = {"k": np.array([8] * 5), "r": np.array([0, 5, 5, 5, 5]),
               "adjacent": np.array([False] + [True] * 4)}
    for seed in range(40):
        chosen, reason = matched.draw_path(common, targets, np.random.default_rng(seed))
        assert reason is None
        check = matched.verify_path(chosen, targets)
        assert check["overlap_ok"], (seed, check)
        assert chosen.sum(axis=1).tolist() == [8] * 5
        assert int((chosen[1] & chosen[0]).sum()) == 5


def test_matched_block_bootstrap_never_bridges_a_fold_seam():
    """Two disjoint folds with different levels: a seam-crossing block would show up.

    Each fold is constant, so a resample that stays inside one fold has zero
    variance. If a block were allowed to run from one fold into the next, the block
    mean would move and the SE would leave zero.
    """
    import pandas as pd

    from Reinforcement_Learning.dfq_v5 import matched
    series = {0: pd.Series([0.0] * 60), 1: pd.Series([100.0] * 60)}
    out = matched.block_bootstrap(series, 5, draws=500)
    assert out["se_bp"] < 1e-12
    assert out["days"] == 120
    assert out["fold_days"] == {"0": 60, "1": 60}


def test_matched_aligned_keeps_a_calendar_gap_a_gap():
    """A missing UTC date is ``nan`` in the aligned series, not a shortened block."""
    import pandas as pd

    from Reinforcement_Learning.dfq_v4 import power
    index = pd.to_datetime(["2024-04-01", "2024-04-02", "2024-04-04", "2024-04-05"])
    values = power._aligned(pd.Series([1.0, 2.0, 4.0, 5.0], index=index),
                            "2024-04-01", "2024-04-05")
    assert len(values) == 5
    assert values[2] != values[2]  # NaN on 2024-04-03
    assert values[0] == 1.0 and values[-1] == 5.0
