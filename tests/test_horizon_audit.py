"""Tests for the read-only, synthetic DFQ horizon diagnostic."""

import json

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import eval_audit as previous
from Reinforcement_Learning import horizon_audit as audit
from Reinforcement_Learning.dfq_v6_diagnose import rank_ic


@pytest.fixture(scope="module")
def panel():
    if not (previous.OUTPUT / "panel.parquet").is_file():
        pytest.skip("the sealed research panel is not distributed with unit tests")
    return audit.load_panel()


def test_stage_zero_reconciles_account_and_rank_ic(panel):
    result = audit.reconcile(panel)
    net, ic = result["net_h3"], result["rank_ic_h3"]
    assert result["stage_zero_passed"]
    assert net["first_value_difference_date"] is None
    assert net["aligned_max_abs_net_diff"] < 1e-10
    assert net["archived_bp_per_day"] == pytest.approx(-.7570100801)
    assert net["horizon_table_bp_per_day"] == pytest.approx(.5557143364)
    assert net["bridge_residual_bp_per_day"] == pytest.approx(0, abs=1e-10)
    assert ic["same_support_rank_ic"] == pytest.approx(.031576257514)
    assert ic["mapping"]["valid_days"] == ic["residual"]["valid_days"] == 706
    assert ic["mapping"]["coin_days"] > ic["residual"]["coin_days"]


def test_h3_reproduces_all_100_archived_accounts(panel):
    calibration = audit.OUTPUT / "horizon_calibration.json"
    points = []
    if calibration.is_file():
        document = audit.read_json(calibration)
        points = [point for point in document["points"] if point["h"] == 3]
        if points:
            assert document["diagnostics"]["h3_regression"] == audit.verify_h3(points)
    if not points:
        jobs = [(3, r, n) for r in previous.TARGETS for n in range(20)]
        points = audit.parallel_points(panel, jobs, workers=5)
    result = audit.verify_h3(points)
    assert result["accounts"] == 100
    assert result["max_abs_net_bp_per_day_diff"] <= 1e-10


def test_pairing_is_by_frozen_seed_and_coordinate():
    days = pd.date_range("2025-12-01", periods=15)
    columns = list("ABCDEFG")
    support = pd.DataFrame(True, index=days, columns=columns)
    labels = pd.DataFrame(np.arange(105).reshape(15, 7), index=days, columns=columns).astype(float)
    labels.iloc[1, 0] = np.nan
    labels = {h: labels.mask(labels.mod(h + 3).eq(0)) for h in previous.HORIZONS}
    draws = audit.raw_noise(support, .01, 11)
    rng = np.random.default_rng([previous.SEED, 1, 11])
    np.testing.assert_array_equal(draws, rng.standard_normal(support.shape))
    expected = audit.paired_epsilon(support, labels[3], .01, 11)
    for h in previous.HORIZONS:
        score = audit.implant(labels[h], support, expected, .01)
        z = previous.standardize(labels[h].rank(axis=1))
        recovered = ((score - .01 * z) / np.sqrt(1 - .01**2)).where(labels[h].notna())
        pd.testing.assert_frame_equal(recovered, expected.where(labels[h].notna()), atol=1e-13)
    assert not expected.equals(audit.paired_epsilon(support, labels[3], .01, 12))


def test_each_horizon_recovers_implant_rank_ic():
    rng = np.random.default_rng(42)
    labels = {h: pd.DataFrame(rng.standard_normal((650, 100))) for h in previous.HORIZONS}
    support = labels[3].notna()
    for rho in previous.TARGETS:
        achieved = {h: [] for h in previous.HORIZONS}
        for run in range(3):
            epsilon = audit.paired_epsilon(support, labels[3], rho, run)
            for h in previous.HORIZONS:
                score = audit.implant(labels[h], support, epsilon, rho)
                achieved[h].append(rank_ic(score, labels[h]).mean())
        assert all(abs(np.mean(values) - rho) <= .01 for values in achieved.values())


def test_forward_open_endpoints_and_missing_middle():
    dates = pd.date_range("2025-12-06", "2025-12-31")
    opens = pd.DataFrame({"X": np.arange(1., 27.), "Y": np.arange(1., 27.)}, index=dates)
    opens.loc[dates[3], "Y"] = np.nan
    sig = dates[:4]
    got = audit.forward_returns(opens, sig, 3)
    assert got.loc[dates[0], "X"] == 5 / 2 - 1
    assert got.loc[dates[:3], "Y"].isna().all()
    assert got.loc[dates[3], "Y"] == 8 / 5 - 1
    assert np.isnan(audit.forward_returns(opens.drop(dates[3]), dates[:1], 3).iloc[0, 0])
    with pytest.raises(ValueError, match="maturity"):
        audit.forward_returns(opens, dates[-2:], 1)
    with pytest.raises(ValueError, match="maturity"):
        audit.forward_returns(opens, dates[:1], 1, maturity="2026-01-01")


def test_mature_history_is_unchanged_if_later_prices_mutate():
    dates = pd.date_range("2025-11-24", "2026-01-05")
    opens = pd.DataFrame(np.random.default_rng(17).uniform(1, 10, (len(dates), 10)), index=dates)
    cutoff = pd.Timestamp("2025-12-31")
    modified = opens.copy()
    modified.loc[modified.index > cutoff] *= 100
    for h in previous.HORIZONS:
        signals = dates[dates + pd.Timedelta(days=h + 1) <= cutoff]
        expected = audit.forward_returns(opens.loc[:cutoff], signals, h)
        pd.testing.assert_frame_equal(audit.forward_returns(modified, signals, h), expected)


def test_turnover_scales_as_one_over_h_on_equal_weight_rotation():
    from dataclasses import replace

    dates = pd.date_range(previous.START, periods=164)
    assets = list("ABCDEFGHIJ")
    opens = pd.DataFrame(1., index=dates, columns=assets)
    quality = pd.DataFrame(index=pd.MultiIndex.from_product([dates, assets]))
    events = pd.DataFrame(columns=previous.FUNDING_FIELDS)
    profile = previous.resolve_profile("perp_1d", {
        "include_funding": False, "fee_rate": 0., "slippage": 0., "n_groups": 5,
        "group_tie_policy": "symmetric_fractional",
    })
    for h in previous.HORIZONS:
        base = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
        rotated = [9, 7, 8, 6, 5, 4, 3, 1, 2, 0]
        # Rotate one of the two names in each sleeve, keeping the same total gross.
        scores = pd.DataFrame([base if ((d + pd.Timedelta(days=1) - pd.Timestamp(profile.anchor_date)).days
                                        // h) % 2 == 0 else rotated for d in dates], index=dates, columns=assets)
        result = audit.run_account(scores, opens, events, quality, replace(profile, rebalance_days=3),
                                   h, start=dates[0], end=dates[-1])
        ledger = result["scenarios"]["all_costs"]["ledger"]
        # Exclude the boundary entry and liquidation so the interior is whole h-day cycles.
        turnover = ledger.trade_notional.iloc[1:-1]
        turnover = turnover.iloc[:len(turnover) // h * h]
        assert turnover.mean() == pytest.approx(1 / h, rel=.05)


def test_h1_h2_h3_and_discrete_censoring():
    groups = [
        {"achieved_ic": .02, "ci90": [1.9, 3.]},
        {"achieved_ic": .05, "ci90": [2., 4.]},
        {"achieved_ic": .08, "ci90": [2.1, 5.]},
    ]
    grid = audit.threshold(groups)
    assert grid == {"T": .08, "T_low": .05, "T_high": .08, "status": "bracketed"}
    censored = audit.threshold(groups[:-1])
    decision = audit.interpret({1: grid, 2: {**grid, "T": .05}, 3: censored},
                               {1: .03, 2: .06, 3: .04})
    assert decision["h_star"] == 2 and decision["H2"] and not decision["H3"]
    decision = audit.interpret({1: grid, 2: censored}, {1: .05, 2: .04})
    assert decision["h_star"] == 1 and decision["H3"] and not decision["H2"]
    decision = audit.interpret({1: censored, 2: censored}, {1: .01, 2: .04})
    assert decision["h_star"] is None and decision["H3"]


def test_exact_fpr_upper_bounds():
    weak = audit.fpr([0.] * 20)
    assert not weak["can_claim_at_most_5pct"]
    assert weak["ci95"][1] > .05
    ample = audit.fpr([0.] * 120)
    assert ample["can_claim_at_most_5pct"]
    assert ample["ci90"][1] < ample["ci95"][1] < .05
    assert audit.fpr([2., 2.001])["positives"] == 1


def test_output_cannot_write_runs_or_mint_verdict(monkeypatch, tmp_path):
    out = tmp_path / "audits" / "new"
    out.mkdir(parents=True)
    monkeypatch.setattr(audit, "OUTPUT", out)
    with pytest.raises(ValueError):
        audit.write_json("../../runs/new/ledger.json", {})
    for key in ("advanced", "verdict_kind"):
        with pytest.raises(ValueError):
            audit.write_json("decision.json", {"nested": [{key: True}]})
    assert not list(out.iterdir())
    target = tmp_path / "runs"
    target.mkdir()
    monkeypatch.setattr(audit, "OUTPUT", target)
    with pytest.raises(ValueError):
        audit.write_json("decision.json", {})


def test_panel_digest_is_checked_before_read(tmp_path):
    bad = tmp_path / "panel.parquet"
    bad.write_bytes(b"tampered")
    (tmp_path / "panel.json").write_text(json.dumps({"state": "complete", "sha256": "0" * 64}))
    with pytest.raises(ValueError, match="SHA-256"):
        audit.load_panel(tmp_path)
