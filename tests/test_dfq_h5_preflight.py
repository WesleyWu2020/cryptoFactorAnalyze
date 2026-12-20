"""Unit tests for the h=5 label-free preflight.

Everything here is synthetic: no H5 read, no label, no ledger. The point is to
pin down the three pieces that could silently change a verdict — the rebalance
grid arithmetic, the zero-weight identity that is tested *through* the
renormalisation rather than short-circuited, and the covariance contraction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_h5_preflight_2026_12_12 import common, preflight
from factor_common.profiles import resolve_profile


def _profile(horizon: int):
    return resolve_profile("perp_1d", {"rebalance_days": horizon, **common.EXECUTION})


def test_grid_is_anchored_and_single_phased():
    index = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    targets = pd.DataFrame({"A": 1.0, "B": -1.0}, index=index)
    profile = _profile(5)
    dates = common.rebalance_dates(targets, profile)
    offsets = {(date + pd.Timedelta(days=1) - pd.Timestamp("2024-01-01")).days % 5 for date in dates}
    assert offsets == {0}
    assert len(dates) > 60
    # consecutive rebalances are exactly five calendar days apart
    assert set(np.diff(dates.values).astype("timedelta64[D]").astype(int)) == {5}


def test_signal_cutoff_matches_label_maturity_when_aligned():
    index = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    targets = pd.DataFrame({"A": 1.0, "B": -1.0}, index=index)
    profile = _profile(5)
    dates = common.rebalance_dates(targets, profile)
    # the last rebalance must still settle inside the window: t + 1 + h <= maturity
    assert dates[-1] + pd.Timedelta(days=1 + profile.rebalance_days) <= pd.Timestamp(common.WINDOW[1])


def test_h3_has_more_events_than_h5_on_the_same_window():
    index = pd.date_range("2024-01-22", "2025-12-31", freq="D")
    targets = pd.DataFrame({"A": 1.0, "B": -1.0}, index=index)
    three = common.rebalance_dates(targets, _profile(3))
    five = common.rebalance_dates(targets, _profile(5))
    assert len(three) > len(five) > 0
    assert abs(len(five) / len(three) - 3 / 5) < 0.05


def test_blocks_between_counts_complete_blocks_only():
    index = pd.date_range("2024-04-01", "2024-05-31", freq="D")
    assert len(index) == 61
    assert common.blocks_between(index, "2024-04-01", "2024-05-31") == 12
    assert common.blocks_between(index, "2024-04-01", "2024-05-03") == 6
    assert common.blocks_between(index, "2024-04-01", "2024-05-04") == 6


def test_zero_weight_identity_is_exact_through_the_renormalisation():
    from Reinforcement_Learning.pool import normalize
    from factor_common.grouping import group_weights

    rng = np.random.default_rng(20261212)
    index = pd.date_range("2024-01-01", periods=40, freq="D")
    columns = [f"C{position}" for position in range(30)]
    eligible = pd.DataFrame(True, index=index, columns=columns)
    # the live base arrives already population-z-scored with zero fill, so the
    # round trip has to be tested on that, not on raw gaussians
    raw = pd.DataFrame(rng.normal(size=(40, 30)), index=index, columns=columns).where(eligible)
    base = pd.DataFrame(normalize(raw.to_numpy(float), eligible.to_numpy(bool), fill=True),
                        index=index, columns=columns)
    candidate = pd.DataFrame(rng.normal(size=(40, 30)), index=index, columns=columns).where(eligible)

    mixed = preflight.overlay_algebra(base, candidate, eligible, 0.0)
    assert np.nanmax(np.abs(mixed.to_numpy(float) - base.to_numpy(float))) < 1e-12

    left, _ = group_weights(base, 5, "symmetric_fractional")
    right, _ = group_weights(mixed, 5, "symmetric_fractional")
    for key in left:
        assert np.array_equal(left[key].to_numpy(float), right[key].to_numpy(float), equal_nan=True)


def test_zero_fill_makes_the_round_trip_non_idempotent():
    """The identity is only clean when the base carries no filled cells.

    ``normalize(fill=True)`` puts a 0.0 where the panel is missing, and a second
    pass counts those zeros in the cross-sectional mean. An all-zero column is the
    cheapest way to show the mechanism: it is finite after the first pass, so the
    second pass centres around a different mean. This is why the preflight reports
    the algebraic path separately from the shipped short-circuit.
    """
    from Reinforcement_Learning.pool import normalize

    values = np.array([[1.0, 2.0, 3.0, np.nan], [1.0, 2.0, 3.0, 4.0]])
    eligible = np.ones_like(values, dtype=bool)
    once = normalize(values, eligible, fill=True)
    twice = normalize(once, eligible, fill=True)
    assert once[0, 3] == 0.0
    # day 0 has a filled cell, so the second pass moves the centred values
    assert not np.allclose(once[0, :3], twice[0, :3])
    # day 1 has no filled cell, so it round-trips
    assert np.allclose(once[1], twice[1])


def test_positive_overlay_weight_actually_moves_the_score():
    rng = np.random.default_rng(7)
    index = pd.date_range("2024-01-01", periods=30, freq="D")
    columns = [f"C{position}" for position in range(25)]
    eligible = pd.DataFrame(True, index=index, columns=columns)
    base = pd.DataFrame(rng.normal(size=(30, 25)), index=index, columns=columns).where(eligible)
    candidate = pd.DataFrame(rng.normal(size=(30, 25)), index=index, columns=columns).where(eligible)
    moved = preflight.overlay_algebra(base, candidate, eligible, 0.10)
    assert np.nanmax(np.abs(moved.to_numpy(float) - base.to_numpy(float))) > 1e-6


def test_sigma_is_symmetric_and_positive_semidefinite():
    rng = np.random.default_rng(11)
    history = pd.DataFrame(rng.normal(size=(60, 20)), columns=[f"C{position}" for position in range(20)])
    sigma = preflight._sigma(history, list(history.columns))
    assert sigma.shape == (20, 20)
    assert np.allclose(sigma, sigma.T)
    assert np.linalg.eigvalsh(sigma).min() >= -1e-12


def test_registration_digest_is_stable_and_covers_the_horizons():
    assert common.registration_digest() == common.registration_digest()
    assert common.REGISTRATION["horizons"]["main"] == 5
    assert common.REGISTRATION["horizons"]["sensitivity"] == 3
    assert common.REGISTRATION["budget"]["labels_read"] == 0


def test_no_package_file_contains_a_forward_shift():
    from Reinforcement_Learning.candspace_2026_12_10.verify import static_scan
    package = common.ROOT / "Reinforcement_Learning" / "dfq_h5_preflight_2026_12_12"
    report = static_scan(package=package)
    assert report["clean"], report["hits"]


def test_stage_for_refuses_to_load_labels():
    # the contract is enforced in common.stage_for; here we only assert the flag exists
    with pytest.raises(TypeError):
        common.stage_for(5, with_labels=True)  # unexpected keyword
