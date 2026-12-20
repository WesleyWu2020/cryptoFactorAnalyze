"""Tests for the stable, window-independent matched-null acceptance module."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_vol_reversal_2026_12_12 import stats as archived_stats
from Reinforcement_Learning.mining import acceptance


def _panel(periods=30, width=8, seed=7):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=periods, freq="D")
    columns = [f"C{position:02d}" for position in range(width)]
    eligible = pd.DataFrame(True, index=index, columns=columns)
    for position, column in enumerate(columns):
        if position >= width - 3:
            eligible.loc[index[: position % 4], column] = False
    values = rng.normal(size=(periods, width))
    return pd.DataFrame(values, index=index, columns=columns).where(eligible), eligible


def test_stable_null_preserves_axes_eligibility_and_reproducibility():
    panel, eligible = _panel()
    first = acceptance.null_panel(panel, eligible, shift=1)
    again = acceptance.null_panel(panel, eligible, shift=1)
    other = acceptance.null_panel(panel, eligible, shift=2)
    mask = eligible.to_numpy(dtype=bool)
    assert first.equals(again)
    assert not first.equals(other)
    assert np.isfinite(first.to_numpy()[mask]).all()
    assert first.isna().equals(~eligible)
    assert not np.allclose(panel.to_numpy()[mask], first.to_numpy()[mask])


def test_stable_null_rejects_misaligned_axes_and_bad_shift():
    panel, eligible = _panel()
    with pytest.raises(ValueError, match="identical axes"):
        acceptance.null_panel(panel, eligible.iloc[:-1], shift=1)
    with pytest.raises(ValueError, match="positive integer"):
        acceptance.null_panel(panel, eligible, shift=0)


def test_k20_rule_has_an_expressible_95_percent_empirical_clause():
    rule = {"z_min": acceptance.Z_ONE_SIDED_95, "empirical_beat_fraction": 0.95,
            "requires_both_halves": True}
    assert acceptance.required_beats(rule, 20) == 19
    assert acceptance.decide(2.0, 19, True, k=20, rule=rule)["accepted"] is True
    assert acceptance.decide(2.0, 18, True, k=20, rule=rule)["accepted"] is False
    assert acceptance.decide(1.0, 20, True, k=20, rule=rule)["accepted"] is False
    assert acceptance.decide(2.0, 20, False, k=20, rule=rule)["accepted"] is False


def test_stable_block_se_matches_the_archived_estimator_exactly():
    rng = np.random.default_rng(13)
    values = rng.normal(size=140)
    values[17:23] = np.nan
    series = pd.Series(values, index=pd.date_range("2024-01-01", periods=140))
    actual = acceptance.block_se(series, block=5, draws=500, seed=20261213)
    archived_values = series.dropna().to_numpy(dtype=float)
    expected = archived_stats._block_means(archived_values[:, None], 5, 500, 20261213)[:, 0].std(ddof=1)
    assert actual == pytest.approx(expected, rel=0, abs=1e-15)


def test_mean_precision_is_explicitly_not_matched_null_power():
    result = acceptance.mean_precision(2.0, 1.0)
    assert result["mde_bp_per_day"] == pytest.approx(
        acceptance.Z_ONE_SIDED_95 + acceptance.Z_POWER_80)
    assert 0.63 < result["power_at_plus_2"] < 0.64
    unavailable = acceptance.mean_precision(2.0, float("nan"))
    assert unavailable == {"mde_bp_per_day": None, "power_at_plus_2": None}


def test_generic_evaluate_supports_k20_without_touching_labels(monkeypatch):
    panel, eligible = _panel(periods=20, width=6)
    index = panel.index
    arm_returns = pd.Series(0.001, index=index)
    panel.attrs["returns"] = arm_returns
    nulls = {}
    for shift in range(1, 21):
        null = panel.copy()
        null.attrs["returns"] = pd.Series((shift - 11) * 0.00001, index=index)
        nulls[shift] = null

    def fake_account(stage, score_panel, window, **kwargs):
        return score_panel.attrs["returns"]

    monkeypatch.setattr(acceptance, "account", fake_account)
    rule = {"z_min": acceptance.Z_ONE_SIDED_95, "empirical_beat_fraction": 0.95,
            "requires_both_halves": True}
    result = acceptance.evaluate(
        SimpleNamespace(eligible=eligible),
        {"candidate": panel},
        ("2024-01-01", "2024-01-20"),
        profile=object(),
        horizon_days=5,
        k=20,
        nulls={"candidate": nulls},
        rule=rule,
        bootstrap=100,
        seed=41,
    )
    row = result["arms"]["candidate"]
    assert result["labels_read"] == 0
    assert result["nulls_per_arm"] == 20
    assert row["beats_of_k"] == [20, 20]
    assert row["required_beats"] == 19
    assert row["accepted"] is True
    assert row["precision_estimand"].startswith("single-arm mean against zero")
