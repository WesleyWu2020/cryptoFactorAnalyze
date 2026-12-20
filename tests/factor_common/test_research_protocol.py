import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from factor_common.research.protocol import research_window, is_failures, oos_failures
from factor_common.research.diagnostics import correlation_diagnostics
from factor_common.research.ledger import ResearchLedger, BudgetExhausted
from factor_common.research.evidence import incremental_sequence, block_interval, paired_evidence


@pytest.mark.parametrize("horizon,last", [(1, "2025-12-29"), (3, "2025-12-27"), (5, "2025-12-25")])
def test_research_end_is_last_readable_price(horizon, last):
    window = research_window(horizon)
    assert window["signal_end"] == last
    assert window["as_of"] == window["accounting_end"] == "2025-12-31"
    assert window["label_maturity_end"] == "2025-12-31"
    with pytest.raises(ValueError):
        research_window(2)
    with pytest.raises(ValueError):
        research_window(1, maturity_end="2026-01-01")


def performance():
    return {"metrics_schema_version": "2", "samples": {"full": {
        "ic": {"rank_ic_mean": -.03, "rank_icir": -.2, "rank_t_stat": -3},
        "coverage": {"mean_joint_coverage": .8}}},
        "scenarios": {"trading_net": {"full": {
            "annual_return": .2, "sharpe": 1.2, "max_drawdown": .2, "turnover": .5}}}}


def test_gate_uses_rank_fields_pit_denominator_and_direction():
    p = performance()
    corr = {"status": "complete", "max_abs_mean_rho": .4}
    assert is_failures(p, -1, corr) == []
    assert "rank_ic_direction" in is_failures(p, 1, corr)
    p["samples"]["full"]["ic"]["rank_t_stat"] = None
    p["samples"]["full"]["ic"]["t_stat"] = 12
    assert "rank_t_stat" in is_failures(p, -1, corr)
    assert "correlation" in is_failures(performance(), -1, {"status": "UNAVAILABLE"})
    assert oos_failures(-.03, {"rank_ic_mean": -.02}, {"annual_return": .1}) == []
    assert oos_failures(-.03, {"rank_ic_mean": .02}, {"annual_return": .1}) == ["direction"]


def test_correlation_is_bounded_pit_masked_and_reports_sign_cancellation():
    dates = pd.date_range("2025-01-01", periods=100)
    cols = list("ABCDE")
    values = pd.DataFrame(np.tile(np.arange(5.), (100, 1)), index=dates, columns=cols)
    baseline = values.copy()
    baseline.iloc[40:80] *= -1
    baseline.iloc[80:] = 99
    eligible = pd.DataFrame(True, index=dates, columns=cols)
    result = correlation_diagnostics(values, {"old": baseline}, eligible,
        start=dates[0], end=dates[79], min_dates=60)
    assert result["status"] == "complete"
    assert result["max_abs_mean_rho"] == pytest.approx(0)
    assert result["comparisons"]["old"]["mean_abs_rho"] == pytest.approx(1)
    eligible.loc[:, "E"] = False
    assert correlation_diagnostics(values, {"old": baseline}, eligible,
        start=dates[0], end=dates[79], min_dates=60)["status"] == "UNAVAILABLE"
    assert correlation_diagnostics(values, {}, eligible,
        start=dates[0], end=dates[79])["status"] == "UNAVAILABLE"


def test_budget_reservations_are_atomic_and_crashes_stay_charged(tmp_path):
    path = tmp_path / "ledger.sqlite"
    limits = {"formal_is": 2, "label_looks": 4, "oos": 0}
    ResearchLedger(path).register("shared", "batch", "plan", limits)
    def reserve(number):
        ledger = ResearchLedger(path)
        try:
            return ledger.reserve("shared", "batch", f"q{number}", "same-lineage",
                                  "is", formal_is=1, label_looks=2)
        except BudgetExhausted:
            return None
    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(reserve, range(4)))
    assert sum(x is not None for x in ids) == 2
    ledger = ResearchLedger(path)
    for query in (x for x in ids if x):
        ledger.finish(query, "CRASH", {"error": "synthetic interruption"})
    assert ledger.counts("shared") == {"formal_is": 2, "label_looks": 4, "oos": 0}
    with pytest.raises(ValueError, match="plan"):
        ledger.register("shared", "batch", "changed-plan", limits)
    with pytest.raises(BudgetExhausted):
        ledger.reserve("shared", "batch", "oos", "renamed-lineage", "oos", oos=1)


def test_incremental_fit_only_uses_matured_labels_and_same_scoring_mask():
    dates = pd.date_range("2024-01-01", "2025-12-31")
    rng = np.random.default_rng(21)
    x = pd.DataFrame(rng.normal(size=(len(dates), 8)), index=dates)
    f = pd.DataFrame(rng.normal(size=x.shape), index=dates)
    target = .02 * f + .01 * x
    first, folds = incremental_sequence([x], f, target, horizon=3, validation_start="2025-01-01")
    changed = target.copy()
    changed.loc["2025-06-01":] += 100
    second, _ = incremental_sequence([x], f, changed, horizon=3, validation_start="2025-01-01")
    pd.testing.assert_frame_equal(first.loc[:"2025-05-31"], second.loc[:"2025-05-31"])
    for fold in folds:
        assert pd.Timestamp(fold["max_train_exit"]) < pd.Timestamp(fold["prediction_start"])
    assert len(first) == 365 and (first.n_assets == 8).all()
    assert first.delta_loss.mean() > 0


def test_date_inference_preserves_calendar_gaps_and_support():
    dates = pd.date_range("2025-01-01", periods=90)
    seq = pd.Series(.1, index=dates)
    seq.iloc[1::2] = np.nan
    assert block_interval(seq, repeats=199) == block_interval(seq.dropna(), repeats=199)
    assert paired_evidence(seq, repeats=199, min_dates=60)["status"] == "INCONCLUSIVE"
    assert paired_evidence(pd.Series(.1, index=dates), repeats=199)["status"] == "SUPPORTED"
    assert paired_evidence(pd.Series(np.nan, index=dates), repeats=199)["status"] == "UNAVAILABLE"


def test_shared_oos_ceiling_survives_new_research_names(tmp_path):
    path = tmp_path / "ledger.sqlite"
    limits = {"formal_is": 2, "label_looks": 4, "oos": 1}
    ledger = ResearchLedger(path)
    ledger.register("old-name", "a", "p1", limits)
    q = ledger.reserve("old-name", "a", "q1", "lineage", "oos", oos=1)
    ledger.finish(q, "ACCEPTED", {})
    ledger.register("new-name", "b", "p2", limits)
    with pytest.raises(BudgetExhausted):
        ledger.reserve("new-name", "b", "q2", "lineage", "oos", oos=1)
    ledger.register("higher-limit", "c", "p3", {**limits, "oos": 2})
    with pytest.raises(BudgetExhausted):
        ledger.reserve("higher-limit", "c", "q3", "other-lineage", "oos", oos=1)
