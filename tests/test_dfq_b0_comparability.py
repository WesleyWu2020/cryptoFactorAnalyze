
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import dfq_b0_comparability as audit


def book(price, fee=0.0):
    rows = []
    equity = 1.0
    for date, cash in zip(pd.date_range("2024-01-25", periods=len(price)), price, strict=True):
        funding, slippage = 0.0001, 2 * fee
        profit = cash + funding - fee - slippage
        rows.append((date, equity + profit, profit / equity, cash, funding, fee, slippage))
        equity += profit
    return pd.DataFrame(rows, columns=["date", "equity", "return", "price_pnl", "funding_cashflow", "fee", "slippage"])


def pair(base, overlay):
    days = pd.DatetimeIndex(base["date"], name="date")
    left = audit.account_components(base, 1.0, days)
    right = audit.account_components(overlay, 1.0, days)
    diff = overlay["return"] - base["return"]
    old = pd.DataFrame({"date": days, "diff": diff})
    new = (right - left).add_prefix("overlay_minus_base_").reset_index()
    return old, new.assign(overlay_minus_base=diff), days


def test_same_ledgers_units_and_component_reconciliation():
    books = {"base": book([0.0, .02, .03], .0002), "overlay": book([.01, .01, .025], .0005)}
    old, paired, days = pair(**books)
    identical, residual = audit.compare(old, paired, books, books, days, 1.0)
    assert (identical["new_minus_old"] == 0).all()
    assert residual == 0
    changed = books | {"overlay": book([.012, .008, .025], .0003)}
    _, new_paired, _ = pair(**changed)
    frame, residual = audit.compare(old, new_paired, books, changed, days, 1.0)
    np.testing.assert_allclose(frame["new_minus_old_bp"], frame["new_minus_old"] * 10000)
    assert frame["new_minus_old_pair_fee_bp"].iloc[0] == pytest.approx(2)
    assert residual <= audit.TOL
    failed = changed["overlay"].copy()
    failed.loc[0, "funding_cashflow"] += .01
    with pytest.raises(audit.AuditError, match="Cash components"):
        audit.compare(old, new_paired, books, books | {"overlay": failed}, days, 1.0)


@pytest.mark.parametrize("mutate", [
    lambda x: x.assign(date=x["date"] + pd.Timedelta(days=1)),
    lambda x: pd.concat([x.iloc[[0]], x.iloc[:-1]], ignore_index=True),
    lambda x: x.iloc[:-1],
    lambda x: x.iloc[::-1],
])
def test_pair_rejects_bad_dates(mutate):
    books = {"base": book([.0, .01, .0]), "overlay": book([.02, .04, .01])}
    old, paired, days = pair(**books)
    with pytest.raises(audit.AuditError, match="date|Dates"):
        audit.compare(mutate(old), paired, books, books, days, 1.0)


@pytest.mark.parametrize("as_index", [False, True], ids=["column", "index"])
@pytest.mark.parametrize(("values", "message"), [
    (["2024-01-25", "2024-01-25", "2024-01-27"], "duplicate date keys"),
    (["2024-01-26", "2024-01-25", "2024-01-27"], "out of order"),
    (["2024-01-25", "2024-01-27"], "expected calendar"),
    (["2024-01-25", None, "2024-01-27"], "null date keys"),
    (["2024-01-26", "2024-01-27", "2024-01-28"], "expected calendar"),
    (["2024-01-25 00:05", "2024-01-26 00:05", "2024-01-27 00:05"], "midnight UTC"),
    (["2024-01-25T08:00+08:00", "2024-01-26T08:00+08:00", "2024-01-27T08:00+08:00"], "must use UTC"),
])
def test_bad_dates_after_parquet_round_trip(tmp_path, as_index, values, message):
    days = pd.date_range("2024-01-25", periods=3, name="date")
    frame = pd.DataFrame({"date": pd.to_datetime(values), "x": 1.0})
    if as_index:
        frame = frame.set_index("date")
    path = tmp_path / "invalid.parquet"
    frame.to_parquet(path)
    with pytest.raises(audit.AuditError, match=message):
        audit.dated(pd.read_parquet(path), days, source=path)


def test_date_representations_must_be_explicit_and_unambiguous():
    days = pd.date_range("2024-01-25", periods=3, name="date")
    expected = pd.DataFrame({"x": 1.0}, index=days)
    utc = days.tz_localize("UTC")
    dual = pd.DataFrame({"date": utc, "x": 1.0}, index=days)
    pd.testing.assert_frame_equal(audit.dated(dual, days), expected)
    pd.testing.assert_frame_equal(audit.dated(expected.set_axis(utc), days), expected)
    pd.testing.assert_frame_equal(audit.dated(dual.assign(date=utc.strftime("%Y-%m-%dT%H:%M:%SZ")), days),
                                  expected)
    with pytest.raises(audit.AuditError, match="conflicting"):
        audit.dated(dual.assign(date=utc + pd.Timedelta(days=1)), days)
    with pytest.raises(audit.AuditError, match="single DatetimeIndex"):
        audit.dated(dual.set_axis(pd.MultiIndex.from_arrays([days, [0, 0, 0]])), days)
    with pytest.raises(audit.AuditError, match="missing date"):
        audit.dated(expected.rename_axis(None), days)
    with pytest.raises(audit.AuditError, match="dates or ISO"):
        audit.dated(dual.assign(date=[1, 2, 3]), days)
    with pytest.raises(audit.AuditError, match="complete ISO date"):
        audit.dated(dual.assign(date=["2024-01"] * len(days)), days)


def test_archive_round_trip_through_settlement(tmp_path):
    books = {
        "base": book([.01, .02, .01], .0002),
        "overlay": book([.02, .03, .01], .0003),
        "replacement_rm": book([.04, .01, .00], .0004),
    }
    books["zero"] = books["base"]
    old, paired, days = pair(books["base"], books["overlay"])
    paired = paired.set_index("date")
    for arm, ledger in books.items():
        paired[f"return_{arm}"] = ledger["return"].to_numpy()
    paired["replacement_rm_minus_base"] = paired["return_replacement_rm"] - paired["return_base"]
    paired.to_parquet(tmp_path / "paired_daily.parquet")
    old.to_csv(tmp_path / "old_pair.csv", index=False)
    old_books = {}
    for arm in ("base", "overlay"):
        csv = tmp_path / f"old_{arm}.csv"
        books[arm].to_csv(csv, index=False)
        old_books[arm] = pd.read_csv(csv, float_precision="round_trip")

    for arm, ledger in books.items():
        directory = tmp_path / arm
        directory.mkdir()
        ledger.set_index("date").to_parquet(directory / "ledger.parquet")
        pd.DataFrame({"EOSUSDT": [.5, 0., 0.]}, index=days).to_parquet(directory / "positions.parquet")
        orders = pd.DataFrame({"date": [days[1], days[1]], "instrument": ["EOSUSDT", "OTHER"],
                               "status": "filled", "price": 4.0, "order_quantity": [.5, -.1],
                               "reason": ["contract_settlement", "scheduled_rebalance"]})
        orders.to_parquet(directory / "orders.parquet")
        funding = pd.DataFrame({"funding_time": days.tz_localize("UTC").repeat(2)
                                + pd.to_timedelta([0, 8] * len(days), unit="h"),
                                "resolved": True, "cashflow": .00005})
        funding.to_parquet(directory / "funding.parquet")
        audit.dump(directory / "diagnostics.json", {"account_status": "complete", "scenario_status": "complete",
                                                   "scenario": {"failed_orders": 0, "filled_orders": 2,
                                                                "final_quantities": {}}})
    profile = {"initial_equity": 1.0, "fee_rate": .0005, "slippage": .001}
    registry = {"records": [{"symbol": "EOSUSDT", "settlement_price": 4.,
                             "last_valid_date": str(days[1].date()),
                             "settlement_price_is_exchange_published": False}]}
    archived = pd.read_parquet(tmp_path / "paired_daily.parquet")
    ledgers, orders, operations = audit.read_b0(tmp_path, days, archived, profile)
    frame, error = audit.compare(pd.read_csv(tmp_path / "old_pair.csv", float_precision="round_trip"),
                                 archived, old_books, ledgers, days, profile["initial_equity"])
    assert frame.index.equals(days)
    assert frame["new_minus_old"].eq(0).all()
    assert error <= audit.TOL
    assert all(row["order_rows"] == 2 and row["funding_rows"] == 6 for row in operations.values())
    event, = audit.settlement_sensitivity(orders, ledgers, profile, registry, days)
    assert event["account_delta_bp_per_plus_1pct"]["base"] == pytest.approx(-200.3 / books["base"]["equity"].iloc[0])
    assert event["pair_delta_bp_per_plus_1pct"]["zero_minus_base"] == 0


def test_missing_old_version_and_targets_stay_unattributed(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    audits = tmp_path / "Reinforcement_Learning/audits"
    for name in ("candspace_sample_2026-12-10", "candspace_2026-12-10/data"):
        (audits / name).mkdir(parents=True)
    audit.dump(audits / "candspace_sample_2026-12-10/gates.json",
               {"coverage": {"candidates": {"ctrl_mom_e1": {}}}})
    audit.dump(audits / "candspace_2026-12-10/data/summary.json",
               {"fingerprints": {"data": {"sha256": audit.OLD_SHA}}})
    support = pd.DataFrame({"scheduled": [True], "pass": [True], "fraction": [.95]})
    result = audit.attribution(
        {"registration": {"accounting": {}, "min_coverage": .6, "weight": .1}, "data_fingerprint": {"bytes": 10}},
        {"min_pit_fraction": .8, "overlay_weight": .1, "original_target_receipt": {}},
        {"hdf_sha256": audit.NEW_SHA, "profile": {}, "strict_execution_prices": True},
        {"base_members": [], "eligible_coin_days": 10}, {"scheduled_days": 1, "passing_support_days": 1},
        support, {}, [], {}, {})
    assert not result["target_level_reconciliation_possible"]
    assert not result["field_vintage_reconciliation_possible"]
    assert not result["causal_attribution_complete"]


def test_no_real_pipeline_calls_and_static_scan(monkeypatch):
    from factor_common import backtest, data_provider
    from Reinforcement_Learning import dfq_real_return_measurement
    from Reinforcement_Learning.dfq_v2 import windows

    def forbidden(*args, **kwargs):
        pytest.fail("Real execution or market data accessed during the offline audit")

    for module, name in ((backtest, "run_backtest"), (backtest, "run_target_backtest"),
                         (data_provider, "DataProvider"), (dfq_real_return_measurement, "execute_batch"),
                         (windows, "Stage"), (pd, "read_hdf"), (pd, "HDFStore")):
        monkeypatch.setattr(module, name, forbidden)
    static = audit.scan_sources()
    assert static["clean"]
    assert static["dynamic_cutoff"] == "NOT_APPLICABLE"
    books = {"base": book([.0, .01]), "overlay": book([.02, .04])}
    old, paired, days = pair(**books)
    audit.compare(old, paired, books, books, days, 1.0)


def test_archive_snapshot_and_manifest_detect_byte_changes(tmp_path):
    directory = tmp_path / "archive"
    directory.mkdir()
    artifact = directory / "evidence.json"
    artifact.write_bytes(b"{}\n")
    manifest = directory / "SHA256SUMS"
    manifest.write_text(f"{audit.sha256(artifact)}  evidence.json\n")
    before = audit.inventory(directory)
    assert audit.verify_manifest(directory, before) == 1
    assert audit.inventory(directory) == before
    artifact.write_bytes(b"{ }\n")
    after = audit.inventory(directory)
    assert after != before
    with pytest.raises(audit.AuditError, match="Manifest differs"):
        audit.verify_manifest(directory, after)


def test_invalid_archive_reports_step_and_paths(tmp_path):
    paths = {key: tmp_path / key for key in ("candspace", "a2", "b0")}
    out = tmp_path / "out"
    for directory in (*paths.values(), out):
        directory.mkdir()
    assert audit.execute(paths, out) == 2
    summary = audit.load(out / "summary.json")
    assert summary["decision"] == "AUDIT_INVALID"
    assert summary["failed_step"] == "verify_input_manifests_and_source_fingerprints"
    assert summary["affected_paths"] == [str(path) for path in paths.values()]
    assert "Manifest seal differs" in summary["error"]
    assert audit.load(out / "input_integrity.json")["unchanged"]


def test_proxy_includes_quantity_sign_and_proportional_costs():
    frame = book([.02])
    date = frame["date"].iloc[0]
    order = pd.DataFrame([{"instrument": "EOSUSDT", "date": date, "status": "filled", "price": 4.0,
                           "reason": "contract_settlement", "order_quantity": .5}])
    record = {"records": [{"symbol": "EOSUSDT", "settlement_price": 4.0, "last_valid_date": "2024-01-25",
                           "settlement_price_is_exchange_published": False}]}
    event, = audit.settlement_sensitivity({"replacement_rm": order}, {"replacement_rm": frame},
                                          {"initial_equity": 1.0, "fee_rate": .0005, "slippage": .001},
                                          record, pd.DatetimeIndex(frame["date"]))
    assert event["account_delta_bp_per_plus_1pct"]["replacement_rm"] == pytest.approx(-200.3)
    assert event["pair_delta_bp_per_plus_1pct"]["replacement_rm_minus_base"] == pytest.approx(-200.3)
    assert event["pair_delta_bp_per_plus_1pct"]["overlay_minus_base"] == 0
