"""Unit tests for the nine-feature residual screen.

Synthetic only: no 5m read, no H5 read, no label. The three things that could
silently change a verdict are pinned here — the rank-z construction, the
synchronised block bootstrap and the promotion rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_ext_screen_2026_12_12 import common, screen


def _panel(days: int = 60, coins: int = 40, seed: int = 1):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-02-01", periods=days, freq="D")
    columns = [f"C{position}" for position in range(coins)]
    eligible = pd.DataFrame(True, index=index, columns=columns)
    values = pd.DataFrame(rng.normal(size=(days, coins)), index=index, columns=columns)
    return values, eligible


def test_rank_z_is_bounded_and_centred():
    values, eligible = _panel()
    z = screen._rank_z(values, eligible)
    finite = z[np.isfinite(z)]
    assert np.all(np.abs(finite) < 6)
    # each day is a standardised rank, so the daily mean is ~0
    assert np.allclose(np.nanmean(z, axis=1), 0.0, atol=1e-12)


def test_rank_z_is_invariant_to_a_monotone_transform():
    values, eligible = _panel()
    left = screen._rank_z(values, eligible)
    right = screen._rank_z(np.exp(values), eligible)
    assert np.allclose(left, right, equal_nan=True)


def test_spearman_matches_pandas():
    rng = np.random.default_rng(3)
    x = rng.normal(size=60)
    y = rng.normal(size=60)
    ours = screen._spearman_rows(x, y)
    theirs = np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1]
    assert abs(ours - theirs) < 1e-12


def test_spearman_is_sign_flipped_by_a_reversed_series():
    rng = np.random.default_rng(4)
    x = rng.normal(size=80)
    assert abs(screen._spearman_rows(x, x) - 1.0) < 1e-12
    assert abs(screen._spearman_rows(x, -x) + 1.0) < 1e-12


def test_block_bootstrap_recovers_the_block_mean_se():
    """The bootstrap must reproduce the SE of the block means it resamples.

    It is *not* supposed to match the iid ``sd/sqrt(n)``: with 80 blocks the
    empirical block-mean variance itself carries about 16% sampling error, so a
    loose agreement with the iid figure is all that can be asserted.
    """
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(400, 3))
    draws = screen._block_means(matrix, block=5, draws=4000, seed=7)
    se = draws.std(axis=0, ddof=1)

    blocks = matrix.reshape(80, 5, 3).mean(axis=1)
    expected = blocks.std(axis=0, ddof=1) / np.sqrt(80)
    assert np.allclose(se, expected, rtol=0.05)

    naive = matrix.std(axis=0, ddof=1) / np.sqrt(len(matrix))
    assert np.all(np.abs(se / naive - 1.0) < 0.35)


def _fake_ics(level: float, days: int = 240, features: int = 9, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-02-01", periods=days, freq="D")
    residual = {name: level + rng.normal(scale=0.05, size=days) for name in common.FEATURES}
    horizontal = {name: level + rng.normal(scale=0.05, size=days) for name in common.FEATURES}
    coins = {name: np.full(days, 40) for name in common.FEATURES}
    return {"dates": dates, "horizontal": horizontal, "residual": residual,
            "coins": coins, "sample": np.arange(days)}


def test_family_test_penalises_multiple_comparisons():
    stats = screen.statistics(_fake_ics(level=0.0))
    critical = stats["family"]["critical_value_95_max_t"]
    assert critical > 1.645                      # the family threshold exceeds the single-test one
    assert stats["common_days"] == 240
    for row in stats["family"]["critical"].values():
        assert 0.0 <= row["adjusted_p_one_sided"] <= 1.0


def test_only_the_registered_sign_can_be_promoted():
    stats = screen.statistics(_fake_ics(level=0.03))
    coverage = {"features": {name: {"raw_coverage": 0.95} for name in common.FEATURES}}
    promoted = screen.decide(stats, coverage)
    assert promoted["round"] == "PROMOTE"
    assert promoted["promoted"]

    negative = screen.decide(screen.statistics(_fake_ics(level=-0.03)), coverage)
    assert negative["round"] == "NO_PROMOTION"
    assert negative["negative_sign"]
    assert not negative["promoted"]


def test_a_small_point_estimate_is_not_promoted_however_clean():
    stats = screen.statistics(_fake_ics(level=0.004))
    coverage = {"features": {name: {"raw_coverage": 0.95} for name in common.FEATURES}}
    decision = screen.decide(stats, coverage)
    assert decision["round"] == "NO_PROMOTION"
    assert all(row["verdict"] == "NO_EVIDENCE" for row in decision["verdicts"].values())


def test_score_dates_stop_before_the_label_stops_maturing():
    index = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    dates = common.score_dates(index)
    assert dates[-1] + pd.Timedelta(days=1 + common.HORIZON) == pd.Timestamp("2025-12-31")
    assert dates[0] >= pd.Timestamp(common.WINDOW[0])


def test_window_moved_off_the_panel_warmup():
    assert common.WINDOW[0] == "2024-02-01"
    assert common.REGISTRATION["window_change"].startswith("start moved from 2024-01-22")


def test_registration_digest_is_stable_and_carries_one_label_look():
    assert common.registration_digest() == common.registration_digest()
    assert common.REGISTRATION["budget"]["labels_read"] == 1
    assert len(common.REGISTRATION["hypotheses"]) == 9
    assert all(item["direction"] == 1 for item in common.REGISTRATION["hypotheses"])
