import importlib

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def preflight():
    return importlib.import_module("Reinforcement_Learning.preflight_dfq_real")


def test_real_grid_keeps_expected_days_and_purges_by_exit(preflight):
    grid = preflight.schedule("2025-01-01", "2025-01-11", anchor="2025-01-02")
    assert grid.signal.tolist() == list(pd.to_datetime(["2025-01-01", "2025-01-04", "2025-01-07"]))
    assert grid.exit.iloc[-1] == pd.Timestamp("2025-01-11")


@pytest.mark.parametrize(("pit_count", "valid_count", "constant", "expected"), [
    (50, 39, False, False), (50, 40, False, True),
    (10, 9, False, False), (10, 10, False, True),
    (50, 0, False, False), (50, 50, True, False),
])
def test_real_support_boundaries(preflight, pit_count, valid_count, constant, expected):
    dates = pd.DatetimeIndex(["2025-01-01"], name="date")
    base = pd.DataFrame([np.arange(50, dtype=float)], index=dates)
    pit = base.lt(pit_count)
    candidate = base.where(base.lt(valid_count))
    if constant:
        candidate = candidate * 0
    result = preflight.common_scores(base, candidate, pit, base.notna(), base.notna())
    assert bool(result["days"]["pass"].iloc[0]) is expected


def test_missing_risk_day_reaches_support_mask(preflight):
    dates = pd.date_range("2024-01-01", periods=65, name="date")
    close = pd.DataFrame({"A": 100.0, "B": 200.0}, index=dates)
    close.loc[dates[2], "B"] = np.nan
    history, available = preflight.risk_inputs(close)
    assert history.loc[dates[2:4], "B"].isna().all()
    assert available.loc[dates[61]].to_dict() == {"A": True, "B": False}
    assert available.loc[dates[64]].all()


def test_dry_run_funding_boundary_and_explicit_close(preflight):
    from factor_common.profiles import resolve_profile

    dates = pd.date_range("2025-01-01", periods=5, name="date")
    targets = pd.DataFrame({"A": [.5]}, index=dates[:1])
    grid = preflight.schedule(dates[0], dates[-1], anchor="2025-01-02")
    opens = pd.DataFrame({"A": [100., 100., 110., 90., 120.]}, index=dates)
    quality = pd.DataFrame(
        {"has_complete_kline": True, "has_placeholder_kline": False,
         "funding_coverage_status": "complete"},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "instrument"]),
    )
    events = pd.DataFrame({"instrument": ["A"] * 4, "funding_rate": [.01] * 4,
                           "mark_price": [100.] * 4,
                           "funding_time": pd.to_datetime(["2025-01-02T00:00Z", "2025-01-02T08:00Z",
                                                          "2025-01-05T00:00Z", "2025-01-05T08:00Z"])})
    profile = resolve_profile("perp_1d", {**preflight.EXECUTION, "anchor_date": "2025-01-02"})
    run = preflight.cost_dry_run(targets, grid, opens, events, quality, profile)
    assert run["passed"]
    assert run["positions"].iloc[-1, 0] == 0
    assert run["orders"]["reason"].tolist() == ["rebalance", "terminal_liquidation"]
    assert run["orders"]["order_quantity"].tolist() == [.005, -.005]
    assert len(run["funding"]) == 2
    assert run["cash"]["cost_cashflow"].sum() == pytest.approx(-.01 - 1.1 * .0015)
    assert not {"pnl", "equity", "return", "nav"} & set(run["cash"])


def test_dry_run_delisting_settlement_is_explicit(preflight):
    from factor_common.profiles import resolve_profile

    dates = pd.date_range("2025-01-01", periods=8, name="date")
    grid = preflight.schedule(dates[0], dates[-1], anchor="2025-01-02")
    targets = pd.DataFrame({"A": .5}, index=grid.signal)
    opens = pd.DataFrame({"A": 100.}, index=dates)
    opens.loc[dates[3]:] = np.nan
    settlements = pd.DataFrame({"A": np.nan}, index=dates)
    settlements.loc[dates[2], "A"] = 95.
    quality = pd.DataFrame(
        {"has_complete_kline": True, "has_placeholder_kline": False,
         "funding_coverage_status": "complete"},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "instrument"]),
    )
    events = pd.DataFrame(columns=["instrument", "funding_time", "funding_rate", "mark_price"])
    profile = resolve_profile("perp_1d", {**preflight.EXECUTION, "anchor_date": "2025-01-02"})
    run = preflight.cost_dry_run(targets, grid, opens, events, quality, profile,
                                 settlement_prices=settlements)
    assert run["passed"]
    assert run["orders"]["reason"].tolist() == ["rebalance", "contract_settlement"]
    assert run["orders"]["reference_price"].tolist() == [100., 95.]
    assert run["positions"].loc[dates[2]:, "A"].eq(0.).all()


def test_cutoff_receipt_checks_nan_and_mask(preflight):
    dates = pd.date_range("2025-01-01", periods=5, name="date")
    score = pd.DataFrame({"A": 1., "B": np.nan}, index=dates)
    mask = score.notna()
    record = {"base": score, "candidate": score, "members": {"m": score},
              "targets": {"base": score.fillna(0.)}}
    record.update({key: mask for key in ("pit", "quality", "eligible", "risk_available", "support")})
    grid = preflight.schedule(dates[0], dates[-1], anchor="2025-01-02")
    assert preflight.compare_cutoff(record, record, dates[-1], grid)["passed"]
    changed = {**record, "candidate": score.fillna(1.), "eligible": ~mask}
    check = preflight.compare_cutoff(record, changed, dates[-1], grid)
    assert not check["passed"]
    assert check["values"]["candidate"]["missing_mask_diff"] == 5
    assert check["masks_mismatched"]["eligible"] == 10


def test_synthetic_implants_and_null_calibration():
    from Reinforcement_Learning.dfq_preflight_calibration import calibrate

    report = calibrate()
    estimates = [row["point_bp"] for row in report["implants"]]
    assert np.diff(estimates) == pytest.approx([2., 3.])
    assert .03 < report["null"]["observed_false_positive_share"] < .07
    assert report["implants"][-1]["synthetic_candidate_rank_ic"] > report["implants"][0]["synthetic_candidate_rank_ic"]


def test_risk_and_execution_receipts_encode_utc_timestamps(preflight, tmp_path):
    import json

    output = tmp_path / "receipt.json"
    preflight._dump(output, {"input_end": pd.Timestamp("2025-06-29"),
                             "order_day": np.datetime64("2025-06-30")})
    assert json.loads(output.read_text()) == {
        "input_end": "2025-06-29T00:00:00", "order_day": "2025-06-30T00:00:00",
    }
    with pytest.raises(FileExistsError):
        preflight._dump(output, {})


def test_execution_receipts_detect_unresolved_funding(preflight):
    from factor_common.profiles import resolve_profile

    dates = pd.date_range("2025-01-01", periods=5, name="date")
    grid = preflight.schedule(dates[0], dates[-1], anchor="2025-01-02")
    targets = pd.DataFrame({"A": .5}, index=grid.signal)
    opens = pd.DataFrame({"A": 100.}, index=dates)
    quality = pd.DataFrame(
        {"has_complete_kline": True, "has_placeholder_kline": False,
         "funding_coverage_status": "unknown"},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "instrument"]),
    )
    events = pd.DataFrame({"instrument": ["A"], "funding_rate": [.01],
                           "mark_price": [np.nan], "funding_time": pd.to_datetime(["2025-01-02T08:00Z"])})
    profile = resolve_profile("perp_1d", {**preflight.EXECUTION, "anchor_date": "2025-01-02"})
    run = preflight.cost_dry_run(targets, grid, opens, events, quality, profile)
    assert not run["passed"]
    assert run["checks"]["unresolved_funding_events"] == 1
    assert run["checks"]["coverage"]["days_unresolved"] == 4
    assert np.isnan(run["cash"].loc[dates[1], "cost_cashflow"])
