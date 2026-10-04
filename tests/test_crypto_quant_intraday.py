from __future__ import annotations

import io
import hashlib
import zipfile

import numpy as np
import pandas as pd
import pytest

from data.crypto_quant.intraday import (
    ArchiveClient,
    backfill_intraday,
    normalize_archive,
    plan_partitions,
    read_intraday_klines,
    validate_intraday,
    validate_partition,
)


def candles(day="2024-01-01", n=288):
    times = pd.date_range(day, periods=n, freq="5min")
    return pd.DataFrame({
        "date": times, "symbol": "BTCUSDT", "open": 10.0,
        "high": 12.0, "low": 9.0, "close": 11.0, "volume": 2.0,
        "close_time": times + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1),
        "quote_volume": 21.0, "trade_count": 3,
        "taker_buy_base_volume": 1.0, "taker_buy_quote_volume": 10.5,
    })


def daily_from(frame):
    return frame.assign(date=frame.date.dt.normalize()).groupby(["date", "symbol"], as_index=False).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"), trade_count=("trade_count", "sum"),
        taker_buy_base_volume=("taker_buy_base_volume", "sum"),
        taker_buy_quote_volume=("taker_buy_quote_volume", "sum"),
    )


def zip_payload(frame, header=True):
    rows = pd.DataFrame({
        "open_time": frame.date.astype("datetime64[ns]").astype("int64") // 1_000_000,
        "open": frame.open, "high": frame.high, "low": frame.low,
        "close": frame.close, "volume": frame.volume,
        "close_time": frame.close_time.astype("datetime64[ns]").astype("int64") // 1_000_000,
        "quote_volume": frame.quote_volume, "count": frame.trade_count,
        "taker_buy_volume": frame.taker_buy_base_volume,
        "taker_buy_quote_volume": frame.taker_buy_quote_volume, "ignore": 0,
    })
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("BTCUSDT-5m-2024-01.csv", rows.to_csv(index=False, header=header))
    return buf.getvalue()


@pytest.mark.parametrize("header", [True, False])
def test_archive_keeps_five_minute_times_and_taker_fields(header):
    expected = candles(n=3)
    expected["date"] = expected.date.astype("datetime64[ns]")
    expected["close_time"] = expected.close_time.astype("datetime64[ns]")
    actual = normalize_archive(zip_payload(expected, header), "BTCUSDT")
    pd.testing.assert_frame_equal(actual, expected.loc[:, actual.columns])


def test_archive_rejects_conflicting_duplicate_candles():
    frame = candles(n=2)
    duplicate = frame.iloc[[0]].copy()
    duplicate["close"] = 10.5
    with pytest.raises(ValueError, match="duplicate"):
        normalize_archive(zip_payload(pd.concat([frame, duplicate])), "BTCUSDT")


def test_plan_uses_historical_union_and_pre_membership_daily_history():
    universe = pd.DataFrame({"binance_symbol": ["BTCUSDT", "OLDUSDT"], "effective_date": pd.to_datetime(["2024-02-02", "2024-01-02"])})
    daily = pd.concat([daily_from(candles()), daily_from(candles("2024-02-01"))], ignore_index=True)
    old = daily.iloc[[0]].copy()
    old["symbol"] = "OLDUSDT"
    placeholder = old.copy()
    placeholder["date"] = pd.Timestamp("2024-02-01")
    placeholder[["open", "high", "low", "close"]] = 10.0
    placeholder[["volume", "quote_volume"]] = 0.0
    unrelated = old.copy()
    unrelated["symbol"] = "OTHERUSDT"
    plans = plan_partitions(universe, pd.concat([daily, old, placeholder, unrelated]))
    assert {(p.symbol, p.month) for p in plans} == {("BTCUSDT", "2024-01"), ("BTCUSDT", "2024-02"), ("OLDUSDT", "2024-01")}
    assert min(p.start for p in plans) == pd.Timestamp("2024-01-01")


def test_validation_checks_every_field_and_detects_internal_gap():
    frame = candles()
    daily = daily_from(frame)
    assert validate_partition(frame, daily)["ok"]
    broken = frame.drop(index=100)
    result = validate_partition(broken, daily)
    assert not result["ok"]
    assert result["internal_missing_bars"] == 1
    assert result["daily_mismatch_days"] == ["2024-01-01"]
    changed = frame.copy()
    changed.loc[0, "taker_buy_quote_volume"] += 1.0
    assert not validate_partition(changed, daily)["ok"]


def test_validation_does_not_accept_missing_required_day_or_nonfinite_price():
    frame = candles()
    daily = pd.concat([daily_from(frame), daily_from(candles("2024-01-02"))])
    assert validate_partition(frame, daily)["missing_days"] == ["2024-01-02"]
    bad = frame.copy()
    bad.loc[0, "close"] = np.inf
    assert not validate_partition(bad, daily_from(frame))["ok"]


def test_read_cutoff_returns_only_completed_candles(tmp_path):
    frame = candles(n=4)
    path = tmp_path / "klines" / "BTCUSDT" / "2024-01.parquet"
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    actual = read_intraday_klines(tmp_path, "BTCUSDT", "2024-01-01", "2024-01-01 00:10:00")
    assert actual.date.tolist() == frame.date.iloc[:2].tolist()


def test_archive_checksum_failure_never_publishes_cache(tmp_path, monkeypatch):
    source = ArchiveClient(tmp_path)
    payload = zip_payload(candles(n=2))
    monkeypatch.setattr(source, "_request", lambda url: b"0" * 64 if url.endswith("CHECKSUM") else payload)
    with pytest.raises(ValueError, match="checksum mismatch"):
        source.archive("BTCUSDT", "2024-01", "monthly")
    assert not list(tmp_path.rglob("*.zip"))


def test_archive_cache_is_checksum_verified_and_reused(tmp_path, monkeypatch):
    source = ArchiveClient(tmp_path)
    payload = zip_payload(candles(n=2))
    checksum = hashlib.sha256(payload).hexdigest().encode()
    calls = []

    def request(url):
        calls.append(url)
        return checksum if url.endswith("CHECKSUM") else payload

    monkeypatch.setattr(source, "_request", request)
    first, provenance = source.archive("BTCUSDT", "2024-01", "monthly")
    second, _ = source.archive("BTCUSDT", "2024-01", "monthly")
    pd.testing.assert_frame_equal(first, second)
    assert provenance["official_checksum_verified"]
    assert len(calls) == 2


def test_backfill_resumes_without_duplicate_rows_or_changing_h5(tmp_path):
    frame = candles()
    store = tmp_path / "daily.h5"
    with pd.HDFStore(store, mode="w") as hdf:
        hdf.put("universe_monthly", pd.DataFrame({"binance_symbol": ["BTCUSDT"]}), format="table")
        hdf.put("klines_daily", daily_from(frame), format="table")
    original = hashlib.sha256(store.read_bytes()).hexdigest()

    class Source:
        calls = 0

        def fetch(self, plan):
            self.calls += 1
            return frame, []

    source = Source()
    output = tmp_path / "intraday"
    first = backfill_intraday(store, output, source=source, workers=1)
    second = backfill_intraday(store, output, source=source, workers=1)
    assert first["ok"] and second["ok"]
    assert source.calls == 1
    assert second["rows"] == 288
    assert hashlib.sha256(store.read_bytes()).hexdigest() == original


def test_partial_listing_day_is_preserved_and_reported():
    frame = candles().iloc[100:].copy()
    result = validate_partition(frame, daily_from(frame))
    assert result["ok"]
    assert result["partial_days"][0]["bars"] == 188


def test_read_month_end_does_not_require_next_month_partition(tmp_path):
    frame = candles()
    path = tmp_path / "klines" / "BTCUSDT" / "2024-01.parquet"
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    actual = read_intraday_klines(tmp_path, "BTCUSDT", "2024-01-01", "2024-02-01")
    assert len(actual) == len(frame)


def test_bounded_backfill_preserves_other_dates_in_existing_partition(tmp_path):
    frame = pd.concat([candles("2024-01-01"), candles("2024-01-02"), candles("2024-01-03")], ignore_index=True)
    store = tmp_path / "daily.h5"
    with pd.HDFStore(store, mode="w") as hdf:
        hdf.put("universe_monthly", pd.DataFrame({"binance_symbol": ["BTCUSDT"]}), format="table")
        hdf.put("klines_daily", daily_from(frame), format="table")

    class Source:
        def fetch(self, plan):
            return frame, []

    output = tmp_path / "intraday"
    backfill_intraday(store, output, source=Source(), workers=1)
    backfill_intraday(store, output, source=Source(), workers=1, start="2024-01-02", end="2024-01-02")
    stored = pd.read_parquet(output / "klines" / "BTCUSDT" / "2024-01.parquet")
    assert len(stored) == len(frame)


def test_official_cross_frequency_difference_is_reported_without_rewriting_data(tmp_path):
    frame = candles()
    reference = daily_from(frame)
    reference["quote_volume"] += 10.0
    store = tmp_path / "daily.h5"
    with pd.HDFStore(store, mode="w") as hdf:
        hdf.put("universe_monthly", pd.DataFrame({"binance_symbol": ["BTCUSDT"]}), format="table")
        hdf.put("klines_daily", reference, format="table")

    class Source:
        def fetch(self, plan):
            return frame, []

        def api_day(self, symbol, day):
            return frame, {"sha256": "independent-five-minute-response"}

        def api_daily(self, symbol, day):
            return reference, {"sha256": "independent-daily-response"}

    output = tmp_path / "intraday"
    result = backfill_intraday(store, output, source=Source(), workers=1)
    assert result["ok"] and result["source_complete"]
    assert not result["daily_consistency_ok"]
    assert result["daily_mismatch_days"] == 1
    assert result["confirmed_frequency_discrepancy_days"] == 1
    stored = pd.read_parquet(output / "klines" / "BTCUSDT" / "2024-01.parquet")
    assert stored.quote_volume.sum() == frame.quote_volume.sum()


def test_unconfirmed_cross_frequency_difference_still_fails(tmp_path):
    frame = candles()
    reference = daily_from(frame)
    reference["quote_volume"] += 10.0
    store = tmp_path / "daily.h5"
    with pd.HDFStore(store, mode="w") as hdf:
        hdf.put("universe_monthly", pd.DataFrame({"binance_symbol": ["BTCUSDT"]}), format="table")
        hdf.put("klines_daily", reference, format="table")

    class Source:
        def fetch(self, plan):
            return frame, []

        def api_day(self, symbol, day):
            return frame, {}

        def api_daily(self, symbol, day):
            inconsistent = reference.copy()
            inconsistent["quote_volume"] += 10.0
            return inconsistent, {}

    result = backfill_intraday(store, tmp_path / "intraday", source=Source(), workers=1)
    assert not result["ok"]


def test_conflicting_official_sources_keep_archive_and_export_exclusion(tmp_path):
    frame = candles()
    reference = daily_from(frame)
    reference["quote_volume"] += 10.0
    api = frame.copy()
    api.loc[40, "volume"] += 0.5
    store = tmp_path / "daily.h5"
    with pd.HDFStore(store, mode="w") as hdf:
        hdf.put("universe_monthly", pd.DataFrame({"binance_symbol": ["BTCUSDT"]}), format="table")
        hdf.put("klines_daily", reference, format="table")

    class Source:
        def fetch(self, plan):
            return frame, [{"sha256": "archive"}]

        def api_day(self, symbol, day):
            return api, {"sha256": "five-minute-api"}

        def api_daily(self, symbol, day):
            return reference, {"sha256": "daily-api"}

    output = tmp_path / "intraday"
    result = backfill_intraday(store, output, source=Source(), workers=1)
    assert result["source_complete"] and not result["ok"]
    assert result["unresolved_daily_mismatch_days"] == 1
    conflict = result["source_conflicts"][0]
    assert conflict["date"] == "2024-01-01"
    assert conflict["differing_candles"] == 1
    assert conflict["h5_matches_1d_api"]
    assert conflict["five_minute_api_sha256"] == "five-minute-api"
    stored = pd.read_parquet(output / "klines" / "BTCUSDT" / "2024-01.parquet")
    pd.testing.assert_frame_equal(stored, frame)
    import json
    exclusions = json.loads((output / "quality_exclusions.json").read_text())
    assert exclusions == [{"symbol": "BTCUSDT", "date": "2024-01-01", "reason": "unresolved_daily_mismatch"}]
    audit = validate_intraday(store, output, workers=1)
    assert audit["source_conflicts"] == result["source_conflicts"]
    assert not audit["ok"]


def test_invalid_5m_volume_can_be_rebuilt_from_observed_minutes(tmp_path):
    frame = candles()
    broken = frame.copy()
    broken.loc[40, "volume"] = 0.5
    minutes = []
    for offset in range(5):
        part = frame.copy()
        part["date"] += pd.Timedelta(minutes=offset)
        part["close_time"] = part.date + pd.Timedelta(minutes=1) - pd.Timedelta(milliseconds=1)
        for column in ["volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"]:
            part[column] /= 5
        part["trade_count"] = 3 if offset == 0 else 0
        minutes.append(part)
    minutes = pd.concat(minutes).sort_values("date").reset_index(drop=True)
    store = tmp_path / "daily.h5"
    with pd.HDFStore(store, mode="w") as hdf:
        hdf.put("universe_monthly", pd.DataFrame({"binance_symbol": ["BTCUSDT"]}), format="table")
        hdf.put("klines_daily", daily_from(frame), format="table")

    class Source:
        def fetch(self, plan):
            return broken, []

        def api_day(self, symbol, day):
            return broken, {}

        def api_minute_day(self, symbol, day):
            return minutes, {"interval": "1m", "sha256": "minute-source"}

    output = tmp_path / "intraday"
    result = backfill_intraday(store, output, source=Source(), workers=1)
    assert result["ok"]
    assert result["reconstructed_days"] == [{"symbol": "BTCUSDT", "date": "2024-01-01", "source_interval": "1m"}]
    stored = pd.read_parquet(output / "klines" / "BTCUSDT" / "2024-01.parquet")
    assert stored.volume.iloc[40] == frame.volume.iloc[40]
