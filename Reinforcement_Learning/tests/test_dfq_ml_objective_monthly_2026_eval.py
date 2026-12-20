"""Unit tests for the forward 2026 Q1-Q3 deployment test of scheme E."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import (
    ml_nested,
    ml_objective_monthly,
    ml_objective_monthly_2026_eval as eval_e,
)


def test_outer_months_are_nine_quarters_of_2026():
    months = eval_e.outer_months_2026()
    assert len(months) == 9
    assert months[0]["test_start"] == pd.Timestamp("2026-01-01")
    assert months[-1]["test_end"] == pd.Timestamp("2026-09-30")
    for row in months:
        assert row["test_start"] >= pd.Timestamp("2026-01-01")
        assert row["test_end"] <= pd.Timestamp("2026-09-30")
        start, end = eval_e.train_bounds(row["test_start"])
        assert start == pd.Timestamp("2024-01-01")
        assert end + pd.Timedelta(days=ml_nested.PURGE_DAYS) <= row["test_start"]
        assert end < row["test_start"]


def test_first_test_month_training_window_ends_in_2025():
    start, end = eval_e.train_bounds(pd.Timestamp("2026-01-01"))
    assert (start, end) == (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-26"))
    assert end < pd.Timestamp("2026-01-01")


def test_only_scheme_e_is_deployed():
    assert eval_e.MODEL_ORDER == ("static_sharpe_selection",)
    assert eval_e.MODEL_NAME in ml_objective_monthly.MODEL_ORDER


def test_protocol_constants_match_the_frozen_scheme_e():
    # The deployment test must replay E exactly: same purge, same grid, same
    # selection rule constants as the 2024-2025 experiment.
    assert eval_e.train_bounds(pd.Timestamp("2026-06-01")) == \
        ml_objective_monthly.train_bounds(pd.Timestamp("2026-06-01"), "static")
    assert ml_nested.SHALLOW_GRID is not None
    assert ml_objective_monthly.TAIL_CUT == 0.6
    assert ml_objective_monthly.MIN_POSITIVE_FOLDS == 2


def test_decay_flags_for_scheme_e():
    before = pd.DataFrame({"model": ["static_sharpe_selection"],
                           "y2025q13_rank_ic": [0.19], "y2025q13_net_bp": [19.5],
                           "y2025q13_sharpe": [2.6]})
    after = pd.DataFrame({"model": ["static_sharpe_selection"],
                          "y2026q13_rank_ic": [0.095], "y2026q13_net_bp": [9.8],
                          "y2026q13_sharpe": [1.3]})
    frame = before.merge(after, on="model")
    for metric in ("rank_ic", "net_bp", "sharpe"):
        frame[f"{metric}_decay_pct"] = 100.0 * (
            1 - frame[f"y2026q13_{metric}"] / frame[f"y2025q13_{metric}"])
        frame[f"{metric}_decay_ge50"] = frame[f"{metric}_decay_pct"] >= 50.0
    assert frame.rank_ic_decay_ge50.item()
    assert not frame.net_bp_decay_ge50.item()  # 9.7/19.5 = 49.7% retention
    assert frame.sharpe_decay_ge50.item()


def test_registration_scope_and_test_window(tmp_path):
    design = eval_e.registration(tmp_path)
    assert design["data"]["role"] == "test"
    assert design["data"]["start"] == "2026-01-01"
    assert design["data"]["end"] == "2026-09-30"
    assert len(design["outer"]["months"]) == 9
    assert design["outer"]["window"].startswith("static: 2024-01-01")
    assert "no 2026 outcome changes the protocol" in design["scope"]
    blob = str(design["protocol"])
    assert "sharpe" in blob and "eight-day embargo" in blob
    assert (tmp_path / "prereg.json").is_file()


def test_inner_folds_protocol_still_embargoed_for_long_windows():
    dates = pd.date_range("2024-01-01", periods=900, freq="D")
    selection, folds = ml_nested.inner_folds(dates)
    assert len(selection) == 450
    assert len(folds) == 3
    for fold in folds:
        assert fold["train"].max() + pd.Timedelta(days=8) <= fold["validation"].min()
        assert len(fold["train"]) >= 60 and len(fold["validation"]) >= 20
