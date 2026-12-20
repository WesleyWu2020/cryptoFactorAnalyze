"""Unit tests for the one-shot E + hivol_quarter 2026-10..11 confirmation."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import e_guard_confirm_2026q4 as confirm


def test_window_and_training_bounds():
    months = confirm.outer_months()
    assert [row["month"] for row in months] == ["2026-10", "2026-11"]
    assert months[0]["test_start"] == pd.Timestamp("2026-10-01")
    assert months[-1]["test_end"] == pd.Timestamp("2026-11-30")
    start, end = confirm.train_bounds(months[0]["test_start"])
    assert (start, end) == (pd.Timestamp("2024-01-01"), pd.Timestamp("2026-09-25"))
    _, end_nov = confirm.train_bounds(months[1]["test_start"])
    assert end_nov == pd.Timestamp("2026-10-26")
    for row in months:
        _, end = confirm.train_bounds(row["test_start"])
        assert end + pd.Timedelta(days=6) <= row["test_start"]


def metrics(net, dd, worst):
    return {"net_bp": net, "max_drawdown_pct": dd, "worst_month_net_bp": worst}


def test_verdict_all_pass():
    base = metrics(10.0, -30.0, -50.0)
    guarded = metrics(9.0, -15.0, -20.0)
    out = confirm.verdict(base, guarded)
    assert out["overall_pass"]
    assert out["checks"]["drawdown_reduction_ge_30pct"]["value"] == pytest.approx(0.5)


def test_verdict_worst_month_failure_blocks_overall():
    base = metrics(10.0, -30.0, -50.0)
    guarded = metrics(9.0, -15.0, -26.0)  # worst month below -25
    out = confirm.verdict(base, guarded)
    assert not out["overall_pass"]
    assert not out["checks"]["worst_month_ge_minus25"]["pass"]
    assert out["checks"]["drawdown_reduction_ge_30pct"]["pass"]


def test_verdict_net_retention_rules_positive_and_negative_baseline():
    base = metrics(10.0, -30.0, -50.0)
    # 7.9 < 80% of 10 -> fail; 8.0 -> pass
    assert not confirm.verdict(base, metrics(7.9, -15.0, -20.0))["overall_pass"]
    assert confirm.verdict(base, metrics(8.0, -15.0, -20.0))["overall_pass"]
    # Negative baseline: guarded must be no worse than baseline itself.
    neg = metrics(-5.0, -30.0, -50.0)
    assert confirm.verdict(neg, metrics(-5.0, -15.0, -20.0))["overall_pass"]
    assert not confirm.verdict(neg, metrics(-5.1, -15.0, -20.0))["overall_pass"]


def test_verdict_drawdown_reduction_threshold():
    base = metrics(10.0, -40.0, -50.0)
    # guard dd -28 -> reduction 30% exactly -> pass; -28.01 -> fail
    assert confirm.verdict(base, metrics(9.0, -28.0, -20.0))["overall_pass"]
    assert not confirm.verdict(base, metrics(9.0, -28.01, -20.0))["overall_pass"]


def test_registration_is_one_shot_and_frozen(tmp_path):
    design = confirm.registration(tmp_path)
    assert design["data"]["start"] == "2026-10-01"
    assert design["data"]["end"] == "2026-11-30"
    assert design["guard"]["level"] == 0.25
    assert design["pass_criteria"]["worst_month_net_bp_min"] == -25.0
    assert "no threshold re-tuning" in design["scope"]
    assert (tmp_path / "prereg.json").is_file()
