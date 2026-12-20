"""Unit tests for the base-reference audit.

Synthetic only. The pieces that decide the verdict are pinned here: the weight
arithmetic, the permutation null, the per-day R2, and the precedence of the
decision rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_base_audit_2026_12_13 import anatomy, build, common, stats


def test_effective_weights_are_shares_of_gross():
    members = common.base_members()
    weights = common.effective_weights(members)
    total = sum(weights[name]["share_of_gross"] for name in weights)
    assert total == pytest.approx(1.0)
    assert weights["lnto_20d"]["share_of_gross"] > 0.70
    assert weights["ppreversal"]["share_of_gross"] < 0.02
    # the signed shares add to one, which is why the composite is not rescaled
    assert sum(weights[name]["share_of_net"] for name in weights) == pytest.approx(1.0)


def test_leave_one_out_keeps_the_other_members_untouched():
    members = common.base_members()
    kept = common.without(members, "lnto_20d")
    assert len(kept) == len(members) - 1
    assert "lnto_20d" not in {entry["name"] for entry in kept}
    assert [entry["weight"] for entry in kept] == [entry["weight"] for entry in members
                                                   if entry["name"] != "lnto_20d"]
    with pytest.raises(KeyError):
        common.without(members, "not_a_member")


def test_equal_weight_changes_only_the_weights():
    members = common.base_members()
    flat = common.equal_weight(members)
    assert all(entry["weight"] == 1.0 for entry in flat)
    assert [entry["formula"] for entry in flat] == [entry["formula"] for entry in members]


def _panel(periods=12, width=8, seed=4):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-03-01", periods=periods, freq="D")
    columns = [f"C{position:02d}" for position in range(width)]
    eligible = pd.DataFrame(True, index=index, columns=columns)
    # later coins join late, which is what the donor matching has to respect
    for position, column in enumerate(columns):
        if position >= width - 3:
            eligible.loc[index[:(2 + position % 3)], column] = False
    values = rng.normal(size=(periods, width))
    return pd.DataFrame(values, index=index, columns=columns).where(eligible), eligible


def test_the_null_respects_eligibility_so_the_ledger_cannot_halt():
    base, eligible = _panel()
    null = build.null_panel(base, eligible, shift=1)
    mask = eligible.to_numpy(dtype=bool)
    values = null.to_numpy(dtype=float)
    assert null.where(eligible).notna().equals(base.where(eligible).notna())
    assert np.isfinite(values[mask]).all()
    assert np.isnan(values[~mask]).all()


def test_the_null_moves_the_score_away_from_its_own_coin():
    base, eligible = _panel()
    null = build.null_panel(base, eligible, shift=1)
    joint = eligible.to_numpy() & np.isfinite(null.to_numpy())
    same = np.allclose(base.to_numpy()[joint], null.to_numpy()[joint])
    assert not same


def test_the_null_is_deterministic_and_shift_changes_it():
    base, eligible = _panel()
    first = build.null_panel(base, eligible, shift=1)
    second = build.null_panel(base, eligible, shift=1)
    other = build.null_panel(base, eligible, shift=2)
    assert first.equals(second)
    assert not first.equals(other)


def test_daily_r2_is_one_when_the_composite_is_the_member():
    rng = np.random.default_rng(3)
    index = pd.date_range("2024-03-01", periods=5, freq="D")
    columns = [f"C{position}" for position in range(25)]
    values = rng.normal(size=(5, 25))
    frame = pd.DataFrame(values, index=index, columns=columns)
    mask = np.ones((5, 25), dtype=bool)
    r2 = anatomy._daily_r2(frame.to_numpy(), frame.to_numpy(), mask)
    assert np.allclose(r2, 1.0, atol=1e-10)


def _fake(base_half=(6.0, -6.0), se=2.0, null=(0.0, 0.0), null_se=1.0):
    rows = {label: {"mean_bp_per_day": value, "block_se_bp_per_day": se, "days": 300}
            for label, value in (("2024", base_half[0]), ("2025", base_half[1]))}
    payload = {
        "accounts": {"base": {"by_half": rows, "block_se_bp_per_day": se,
                              "mean_bp_per_day": float(np.mean(base_half)),
                              "status": "complete", "max_abs_cash_identity_error": 0.0}},
        "null_mean_bp_per_day": float(np.mean(null)),
        "versus": {"base": {}, "member_lnto_20d": {"null_mean": {
            "mean_bp_per_day": 1.0, "block_se_bp_per_day": 1.0,
            "by_half": rows, "sign_stable": False}}},
    }
    for seed in common.NULL_SEEDS:
        payload["versus"]["base"][f"null_{seed}"] = {
            "mean_bp_per_day": float(np.mean(base_half) - np.mean(null)),
            "block_se_bp_per_day": null_se}
    payload["versus"]["base"]["null_mean"] = {
        "mean_bp_per_day": float(np.mean(base_half) - np.mean(null)),
        "block_se_bp_per_day": null_se, "by_half": rows, "sign_stable": True}
    payload["null_band"] = {"means": {"null_1": float(null[0]), "null_2": float(null[1])},
                            "sd_bp_per_day": 0.01, "range_bp_per_day": 0.0,
                            "turnover": {}, "share_at_or_above_base": 0.0}
    ic = {"arms": {"base": {"mean_rank_ic": -0.0066, "by_half": {"2024": 0.01, "2025": -0.02},
                           "sign_stable": False}}}
    panel = {"dominant_member": "lnto_20d", "dominant_r_squared": 0.9,
             "largest_weight_member": "lnto_20d"}
    return payload, ic, panel


def test_a_resolved_year_flip_is_not_a_reference():
    payload, ic, panel = _fake(base_half=(6.0, -6.0), se=2.0)
    decision = stats.decide(payload, ic, panel)
    assert decision["checks"]["year_sign_flip_resolved"] is True
    assert decision["verdict"] == "BASE_IS_NOT_A_REFERENCE"


def test_a_flat_composite_is_not_a_reference_when_the_bar_is_resolvable():
    payload, ic, panel = _fake(base_half=(0.2, 0.1), se=0.5, null=(0.0, 0.0), null_se=0.4)
    decision = stats.decide(payload, ic, panel)
    assert decision["checks"]["bar_resolvable"] is True
    assert decision["verdict"] == "BASE_IS_NOT_A_REFERENCE"
    assert "does not clear" in decision["reason"]


def test_a_wide_error_is_reported_as_precision_not_as_a_verdict():
    payload, ic, panel = _fake(base_half=(0.4, 0.3), se=3.0, null=(0.0, 0.0), null_se=1.0)
    decision = stats.decide(payload, ic, panel)
    assert decision["checks"]["bar_resolvable"] is False
    assert decision["verdict"] == "PRECISION_INSUFFICIENT"


def test_a_stable_composite_that_beats_the_null_keeps_reference_status():
    payload, ic, panel = _fake(base_half=(3.0, 2.5), se=0.8, null=(0.0, 0.0), null_se=0.5)
    decision = stats.decide(payload, ic, panel)
    assert decision["verdict"] == "BASE_IS_A_REFERENCE"


def test_the_registration_records_the_budget_and_the_replacement():
    assert common.REGISTRATION["budget"]["labels_read"] == 1
    assert common.REGISTRATION["budget"]["accounts"] == 14
    assert common.REGISTRATION["budget"]["candidates"] == 0
    assert "null" in common.REGISTRATION["replacement_if_not_a_reference"]["estimator"]
    assert common.registration_digest() == common.registration_digest()


def test_block_se_shrinks_with_more_blocks():
    rng = np.random.default_rng(11)
    long = pd.Series(rng.normal(size=400), index=pd.date_range("2024-01-01", periods=400))
    short = long.iloc[:100]
    assert build.block_se(long) < build.block_se(short)
