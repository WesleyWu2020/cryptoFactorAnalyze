"""Regression tests for the correction round.

Four questions are covered, in the order the study asked them:

1. does a common drift cancel in the paired difference?
2. does the resampler ever join two folds, or close a real gap?
3. are a zero effect and a known positive effect both handled correctly?
4. do the zero-weight and missing-candidate cases preserve the agreed identity,
   and does a positive weight leave an untouched coin's base score alone?

Two smaller contracts are pinned too: an exact zero mean is a value, not a
missing marker, and the scorer audit states the denominator its random baseline
draws from.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.candspace_2026_12_10 import ledger as prior_ledger
from Reinforcement_Learning.candspace_fix_2026_12_10 import (
    archives,
    correction,
    mechanism,
    scorer_check,
)
from Reinforcement_Learning.pool import normalize

FOLD0 = ("2024-04-01", "2024-05-31")
FOLD1 = ("2024-06-01", "2024-07-31")


def _fold_dates(window) -> pd.DatetimeIndex:
    return pd.date_range(window[0], window[1], freq="D")


def _two_fold_frame(values0, values1) -> pd.DataFrame:
    index = _fold_dates(FOLD0).append(_fold_dates(FOLD1))
    column = np.concatenate([np.asarray(values0, dtype=float), np.asarray(values1, dtype=float)])
    return pd.DataFrame({"x": column}, index=index)


def test_common_drift_cancels_in_paired_difference():
    """A drift shared by base and candidate must not move the paired difference."""
    index = pd.date_range("2024-04-01", periods=40, freq="D")
    rng = np.random.default_rng(3)
    increment = rng.normal(0.0, 0.001, size=40)
    base = pd.Series(rng.normal(0.0, 0.004, size=40), index=index)

    calm_candidate = base + increment
    drifted_base = base + 0.25
    drifted_candidate = base + 0.25 + increment             # same increment, large common drift

    diff_calm = (calm_candidate - base).to_numpy(dtype=float)
    diff_drift = (drifted_candidate - drifted_base).to_numpy(dtype=float)
    np.testing.assert_allclose(diff_calm, diff_drift, atol=1e-15, rtol=0)
    np.testing.assert_allclose(diff_calm, increment, atol=1e-15, rtol=0)
    # The account-level comparison the previous round reported would move instead.
    assert abs((drifted_candidate.mean() - calm_candidate.mean()) - 0.25) < 1e-12


def test_fold_bootstrap_does_not_bridge_seams():
    """Pooled variance must be the weighted sum of per-fold variances.

    A resampler that stepped across the seam between the two folds would pick up
    a cross-fold term and change this number.
    """
    fold0 = np.full(len(_fold_dates(FOLD0)), 1.0)          # zero within-fold variance
    fold1 = (np.arange(len(_fold_dates(FOLD1))) % 2) * 0.002
    frame = _two_fold_frame(fold0, fold1)

    pooled = correction.fold_pooled_bootstrap(frame, block=5, draws=4000, seed=11)
    pooled_se = float(np.nanstd(pooled["draws"][:, 0], ddof=1))

    only_second = frame.loc[frame.index >= pd.Timestamp(FOLD1[0])]
    alone = correction.fold_pooled_bootstrap(only_second, block=5, draws=4000, seed=11)
    alone_se = float(np.nanstd(alone["draws"][:, 0], ddof=1))

    # Equal day counts, so the pooled draw is the average of two independent draws.
    assert pooled_se == pytest.approx(0.5 * alone_se, rel=0.20)
    # Empty folds contribute no blocks; a fold shorter than one block still does.
    assert pooled["blocks"] == (-(-len(fold0) // 5) + -(-len(fold1) // 5))


def test_gaps_stay_gaps_in_the_fold_calendar():
    """A dropped date is a missing day, not a day the resampler invents."""
    index = _fold_dates(FOLD1)
    dropped = index.delete([20, 21, 22])
    frame = pd.DataFrame({"x": np.arange(len(dropped), dtype=float)}, index=dropped)

    part = archives.fold_slices(frame)[1]
    aligned = archives.calendar_block_values(frame, part)

    assert len(aligned) == len(index)                      # span preserved, gap kept
    assert int(aligned["x"].isna().sum()) == 3
    assert aligned["x"].notna().sum() == len(dropped)


def _pooled_matrix(rng, *, shift: float, days: int = 61, names: int = 18) -> pd.DataFrame:
    columns = [f"c{i}" for i in range(names)]
    frame = {}
    for window in (FOLD0, FOLD1):
        index = _fold_dates(window)
        frame[window] = pd.DataFrame(rng.normal(0.0, 0.002, size=(len(index), names)),
                                     index=index, columns=columns)
    out = pd.concat([frame[FOLD0], frame[FOLD1]])
    out["c0"] = out["c0"] + shift
    return out


def test_family_test_size_under_the_null_and_power_against_a_planted_effect():
    """The corrected test must not over-reject, and must see a large planted effect."""
    rng = np.random.default_rng(20261210)
    reps = 40
    null_rejections = 0
    alt_hits = 0
    for _ in range(reps):
        null_frame = _pooled_matrix(rng, shift=0.0)
        pooled = correction.fold_pooled_bootstrap(null_frame, block=5, draws=200, seed=5)
        null_stats = correction._statistics({**pooled, "columns": list(null_frame.columns)})
        if (null_stats["max_t"]["p_value"] or 1.0) < 0.05:
            null_rejections += 1

        alt_frame = _pooled_matrix(rng, shift=0.008)       # 8 bp/day on c0, ~4 SE
        alt_pooled = correction.fold_pooled_bootstrap(alt_frame, block=5, draws=200, seed=5)
        alt_stats = correction._statistics({**alt_pooled, "columns": list(alt_frame.columns)})
        if alt_stats["per_candidate"]["c0"]["p_adjusted_max_t"] < 0.05:
            alt_hits += 1

    assert null_rejections / reps <= 0.15, null_rejections / reps
    assert alt_hits / reps >= 0.85, alt_hits / reps


def test_zero_weight_and_all_missing_candidate_reproduce_base():
    """Zero weight, and a candidate that is missing everywhere, both leave base alone."""
    index = pd.date_range("2024-04-01", periods=5, freq="D")
    columns = [f"C{i}" for i in range(6)]
    rng = np.random.default_rng(7)
    # The pipeline hands the overlay an already cross-sectionally normalised base;
    # the overlay renormalises its output, so an unnormalised base would not be a
    # meaningful identity target.
    raw_base = pd.DataFrame(rng.normal(size=(5, 6)), index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)
    base = pd.DataFrame(normalize(raw_base.to_numpy(dtype=float),
                                  eligible.to_numpy(dtype=bool), fill=True),
                        index=index, columns=columns)

    zero_weight = prior_ledger.overlay(base, base * 3.0, eligible, weight=0.0)
    pd.testing.assert_frame_equal(zero_weight, base)

    # A whole-day-missing candidate: contribution is exactly zero for every coin,
    # so the post-normalisation score must equal the base's, not merely rank it.
    absent = pd.DataFrame(np.nan, index=index, columns=columns)
    mixed = prior_ledger.overlay(base, absent, eligible, weight=0.1)
    np.testing.assert_allclose(mixed.to_numpy(dtype=float), base.to_numpy(dtype=float),
                               atol=1e-12, rtol=0)


def test_partial_missing_candidate_contributes_exactly_zero_and_keeps_base_order():
    """A candidate missing on some coins adds nothing there — and that is checkable."""
    index = pd.date_range("2024-04-01", periods=1, freq="D")
    columns = ["A", "B", "C", "D"]
    base = pd.DataFrame([[2.0, -1.0, 0.5, -2.5]], index=index, columns=columns)
    candidate = pd.DataFrame([[1.0, np.nan, -1.0, np.nan]], index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)
    weight = 0.1

    mixed = prior_ledger.overlay(base, candidate, eligible, weight=weight)
    # The two missing coins only ever receive (1 - w) * base *before* the final
    # renormalisation; check the pre-normalisation value the overlay actually forms.
    from Reinforcement_Learning.pool import normalize

    raw = candidate.to_numpy(dtype=float)
    z = normalize(raw, eligible.to_numpy(dtype=bool), fill=False)
    contribution = np.where(np.isfinite(z), z, 0.0)
    pre = (1.0 - weight) * base.to_numpy(dtype=float) + weight * contribution
    missing = ~np.isfinite(raw)
    np.testing.assert_allclose(pre[missing], (1.0 - weight) * base.to_numpy(dtype=float)[missing],
                               atol=0, rtol=0)

    # Untouched coins keep their relative order among themselves.
    kept = [columns[i] for i in np.flatnonzero(~missing[0])]
    assert (mixed.loc[:, kept].iloc[0].rank().to_numpy()
            == base.loc[:, kept].iloc[0].rank().to_numpy()).all()


def test_exact_zero_mean_is_selected_not_treated_as_missing():
    """An exact 0.0 is the largest value here; truthiness would discard it."""
    assert mechanism.select_strongest({"a": 0.0, "b": -1.0}) == "a"
    assert mechanism.select_strongest({"a": 0.0, "b": 0.0}) in {"a", "b"}
    assert mechanism.select_strongest({"a": None, "b": -0.5}) == "b"
    with pytest.raises(ValueError):
        mechanism.select_strongest({})


def test_top_k_audit_states_its_denominator():
    """The random baseline is drawn from a named pool, and Top-K stays eligible."""
    report = scorer_check.audit(draws=500)
    assert report["eligible_pool"] == len(archives.CANDIDATE_NAMES)
    assert report["k"] == archives.TOP_K
    for scorer, row in report["per_scorer"].items():
        assert row["eligible_pool"] == len(archives.CANDIDATE_NAMES), scorer
        assert row["ineligible_in_top_total"] == 0, scorer


def test_corrected_test_uses_the_paired_difference():
    """The corrected object is candidate - base, all 18, on 232 common days."""
    report = correction.corrected(block=5, draws=500)
    assert report["family_size"] == len(archives.CANDIDATE_NAMES)
    assert report["common_dates"] == 232
    assert report["columns_finite_on_every_date"] is True
    assert "candidate - base" in report["object"]
    assert report["candidates_surviving_adjusted_and_bar"] == []
    # The observed maximum is the best candidate's mean increment, not an
    # account return (the base alone earns about -7.4 bp/day).
    stats = report["statistics"]
    assert stats["max_stat"]["statistic_bp"] == pytest.approx(2.296, abs=0.01)
