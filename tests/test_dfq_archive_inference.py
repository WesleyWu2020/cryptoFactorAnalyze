import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import dfq_archive_inference as inference


def test_shared_indices_preserve_dependence_and_calendar_gaps(monkeypatch):
    calendar = pd.date_range("2024-01-01", periods=23)
    dates = calendar.delete([3, 14])
    values = np.random.default_rng(8).normal(size=len(dates))
    frame = pd.DataFrame({"first": values, "duplicate": values, "multiple": 2 * values}, index=dates)
    segments = [(calendar[0], calendar[10]), (calendar[11], calendar[-1])]
    actual = inference._draw_means
    used = []

    def inspect_draws(values, indexes):
        used.append(indexes)
        assert np.isnan(values).sum() == 1
        assert indexes.shape[1] == len(values)
        np.testing.assert_array_equal(np.diff(indexes[:, :5], axis=1), 1)
        return actual(values, indexes)

    monkeypatch.setattr(inference, "_draw_means", inspect_draws)
    result = inference.synchronized_band(frame, segments)
    reordered = inference.synchronized_band(frame.iloc[:, ::-1], segments)
    assert used[0] is used[2] is used[4]
    assert used[1] is used[3] is used[5]
    assert used[0] is not used[1]
    assert result == reordered
    assert result["days"] == 21
    assert [row["weight_days"] for row in result["segments"]] == [10, 11]
    assert [row["calendar_days"] for row in result["segments"]] == [11, 12]
    rows = result["by_control"]
    assert rows["first"] == rows["duplicate"]
    assert rows["multiple"]["simultaneous_low"] == pytest.approx(2 * rows["first"]["simultaneous_low"])


def test_length_adjusted_se_uses_all_days_and_centers_within_segments():
    dates = pd.date_range("2024-01-01", periods=16)
    segments = [(dates[0], dates[6]), (dates[7], dates[-1])]
    values = pd.Series(np.r_[np.arange(7), np.arange(9) + 100.], index=dates).drop(dates[2])
    result = inference.length_adjusted_block_se(values, segments)
    assert result["days"] == 15
    assert result["point"] == pytest.approx(values.mean())
    assert result["block_observed_lengths_by_segment"] == [[4, 2], [5, 4]]
    corrected_var = 0
    for (start, end), counts in zip(segments, [[4, 2], [5, 4]], strict=True):
        section = values.loc[start:end]
        residual = section - section.mean()
        sums = [residual.loc[:start + pd.Timedelta(days=4)].sum(),
                residual.loc[start + pd.Timedelta(days=5):].sum()]
        corrected_var += sum(x ** 2 for x in sums) / (1 - sum(n ** 2 for n in counts) / len(section) ** 2)
    assert result["se"] == pytest.approx(np.sqrt(corrected_var) / len(values))
    shifted = values.copy()
    shifted.loc[dates[7]:] += 1000
    assert inference.length_adjusted_block_se(shifted, segments)["se"] == pytest.approx(result["se"])


def test_degenerate_comparisons_and_folds_are_rejected():
    dates = pd.date_range("2024-01-01", periods=12)
    frame = pd.DataFrame({"constant": 0.1, "other": np.arange(len(dates))}, index=dates)
    with pytest.raises(ValueError, match="Degenerate"):
        inference.synchronized_band(frame, [(dates[0], dates[-1])])
    with pytest.raises(ValueError, match="fewer than two calendar"):
        inference.synchronized_band(frame, [(dates[0], dates[4]), (dates[5], dates[-1])])
    with pytest.raises(ValueError, match="fewer than two observed blocks"):
        inference.length_adjusted_block_se(frame["constant"], [(dates[0], dates[4]), (dates[5], dates[-1])])
