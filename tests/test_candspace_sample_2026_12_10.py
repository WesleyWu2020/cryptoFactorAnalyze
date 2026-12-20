"""Tests for the forward-sampling round.

The contracts worth pinning are the ones that would silently invalidate the
sample: that the frozen digest still matches the registration on disk, that the
scoring window excludes the 2023 warmup and the unmatured tail, that the ledger
refuses to read returns before the label-free gates pass, that the base really is
one fixed five-member pool, and that a gap in the calendar stays a gap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.candspace_sample_2026_12_10 import common, infer, run


def test_registration_digest_matches_the_frozen_prereg():
    """If the registration changed after the freeze, the round is invalid."""
    path = common.RUNS / "prereg.json"
    if not path.exists():
        pytest.skip("prereg not frozen in this checkout")
    frozen = common.load(path)
    assert frozen["digest"] == common.registration_digest()
    assert frozen["registration"]["candidate_count"] == len(common.CANDIDATE_NAMES)
    assert frozen["registration"]["max_label_looks"] == 1
    assert frozen["registration"]["window"] == list(common.WINDOW)
    assert frozen["registration"]["economic_target_bp_per_day"] == 2.0


def test_score_dates_excludes_the_warmup_prefix_and_the_unmatured_tail():
    """The 2023 history is warmup; the last HORIZON+1 dates have no mature label."""
    index = pd.date_range("2023-07-05", "2025-12-31", freq="D")
    dates = common.score_dates(index)
    assert dates[0] == pd.Timestamp("2024-01-22")
    assert dates[-1] == pd.Timestamp("2025-12-27")
    assert len(dates) == 706
    assert dates.max() <= pd.Timestamp(common.WINDOW[1]) - pd.Timedelta(days=common.HORIZON + 1)


def test_ledger_refuses_to_read_returns_before_the_gates_pass(tmp_path, monkeypatch):
    """No gates file means no label read, regardless of the frozen prereg."""
    monkeypatch.setattr(common, "AUDITS", tmp_path)
    with pytest.raises(RuntimeError, match="gates"):
        run.execute(out=tmp_path / "ledger")


def test_ledger_refuses_a_prereg_that_does_not_match(tmp_path, monkeypatch):
    """A drifted registration is refused even if a gates file exists."""
    monkeypatch.setattr(common, "AUDITS", tmp_path)
    common.dump(tmp_path / "gates.json", {"passed": True})
    monkeypatch.setattr(common, "registration_digest", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="digest"):
        run.execute(out=tmp_path / "ledger")


def test_base_is_one_fixed_five_member_pool():
    members = common.base_members()
    assert len(members) == 5
    assert len({member["name"] for member in members}) == 5
    assert all("weight" in member and np.isfinite(member["weight"]) for member in members)
    # Calling twice must give the same object: nothing is re-fitted here.
    assert common.base_members() == members


def test_base_instability_is_recorded_because_the_archived_weights_disagree():
    report = common.base_instability()
    assert set(report["per_fold"]) == {"fold0", "fold1", "fold2", "fold3"}
    assert len(report["members"]) == 5
    # The archived fold weights do change sign; that is why one base had to be fixed.
    assert report["sign_unstable_members"], report["members"]


def test_single_segment_alignment_keeps_calendar_gaps():
    """A missing day must stay a missing day, not shrink the block."""
    index = pd.date_range("2024-02-01", periods=40, freq="D")
    keep = index.delete([10, 11, 12])
    series = pd.Series(np.linspace(-0.001, 0.001, len(keep)), index=keep)
    aligned = infer._aligned_series(series)
    assert len(aligned) == 40
    assert int(np.isnan(aligned).sum()) == 3
    assert int(np.isfinite(aligned).sum()) == len(keep)


def test_block_draws_stay_inside_the_window():
    """A draw is a mean of five-day blocks, so one spike can reach at most 1/5."""
    values = np.zeros(60)
    values[30] = 1.0
    draws = infer._block_draws(values, block=5, draws=500, rng=np.random.default_rng(0))
    assert len(draws) == 500
    assert draws.min() >= 0.0
    # Only a block that contains the spike can be non-zero, and that block's mean
    # is 1/5. Anything larger would mean a block of a different length was used.
    assert draws.max() <= 0.2 + 1e-12, draws.max()


def test_bootstrap_draws_are_reported_in_basis_points():
    """`draws` feeds a studentised test, so it must share the unit of mean_bp/se_bp.

    Reporting the raw return units here while mean_bp and se_bp are in bp leaves
    the family null equal to -min(t_obs) with no spread, and hands every
    candidate a p-value of 1/(draws+1).
    """
    values = np.zeros(300)
    values[:60] = 0.0012
    out = infer._bootstrap(values, block=5, draws=800, seed=0)
    draws = out["draws"]
    # Bootstrap replicates of the mean sit around the mean, in the same units.
    assert np.mean(draws) == pytest.approx(out["mean_bp"], rel=0.25), (np.mean(draws), out["mean_bp"])
    assert np.std(draws, ddof=1) == pytest.approx(out["se_bp"], rel=1e-9)


def test_family_null_has_spread_and_adjusted_p_is_monotone_in_the_statistic():
    """A degenerate null makes every adjusted p identical; a real one does not."""
    rng = np.random.default_rng(7)
    names = ("strong", "middle", "flat")
    means = {"strong": 12.0, "middle": 3.0, "flat": 0.0}
    primary = {}
    for name in names:
        # Same block structure for every arm (common random numbers), so the
        # only thing separating them is the effect size.
        draws = means[name] + rng.normal(0.0, 2.0, 4000)
        primary[name] = {"mean_bp": means[name], "se_bp": 2.0, "draws": draws}
    family, p_adj, t_obs, usable = infer._family_test(primary, names)
    assert family["max_t_null_sd"] > 0.2, family["max_t_null_sd"]
    assert p_adj["strong"] < p_adj["middle"] < p_adj["flat"], p_adj
    assert p_adj["strong"] <= 0.05
    assert p_adj["flat"] > 0.5
