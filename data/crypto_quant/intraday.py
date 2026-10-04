"""Resumable five-minute Binance archives for the historical daily universe.

The daily H5 remains read-only. Candle-open and close timestamps are UTC-naive,
matching the daily adapter, but the intraday open time is never normalized to a
day. Quality reports are observations, not point-in-time trading eligibility.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .binance import BINANCE_KLINES_URL, _normalize_klines
from .http import JsonHttpClient
from .store import single_writer_lock
from .universe import placeholder_kline_mask

ARCHIVE_BASE = "https://data.binance.vision/data/futures/um"
BAR_MS = 300_000
VALUE_COLUMNS = (
    "open", "high", "low", "close", "volume", "quote_volume", "trade_count",
    "taker_buy_base_volume", "taker_buy_quote_volume",
)
SUM_COLUMNS = VALUE_COLUMNS[4:]


@dataclass(frozen=True)
class KlinePartition:
    symbol: str
    month: str
    start: pd.Timestamp
    end: pd.Timestamp  # Exclusive next-day boundary.
    daily: pd.DataFrame


def _utc(value) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True).tz_localize(None)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def normalize_archive(payload: bytes, symbol: str) -> pd.DataFrame:
    """Read either historical headerless or headered official ZIP CSV files."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(names) != 1:
            raise ValueError("expected exactly one candle CSV in archive")
        with archive.open(names[0]) as stream:
            raw = pd.read_csv(stream, header=None)
    if not raw.empty and str(raw.iloc[0, 0]).strip() == "open_time":
        raw = raw.iloc[1:]
    if raw.shape[1] != 12:
        raise ValueError(f"unexpected candle archive width: {raw.shape[1]}")
    frame = _normalize_klines(raw.to_numpy().tolist(), symbol)
    duplicates = frame[frame.duplicated(["date", "symbol"], keep=False)]
    if not duplicates.empty:
        for _, group in duplicates.groupby(["date", "symbol"]):
            if len(group.drop_duplicates()) != 1:
                raise ValueError("conflicting duplicate candle keys")
    return frame.drop_duplicates(["date", "symbol"]).sort_values("date").reset_index(drop=True)


def plan_partitions(universe: pd.DataFrame, daily: pd.DataFrame, *, symbols=None,
                    start=None, end=None) -> list[KlinePartition]:
    """Plan all historical members, including already stored pre-entry warmup."""
    historical = set(universe["binance_symbol"].astype(str))
    if symbols is not None:
        requested = set(symbols)
        unknown = requested - historical
        if unknown:
            raise ValueError(f"symbols outside historical universe: {sorted(unknown)}")
        historical &= requested
    selected = daily[daily["symbol"].isin(historical)].copy()
    selected = selected[~placeholder_kline_mask(selected)]
    selected = selected[selected["quote_volume"].gt(0) & selected["close"].gt(0)]
    if start is not None:
        selected = selected[selected["date"].ge(_utc(start).normalize())]
    if end is not None:
        selected = selected[selected["date"].le(_utc(end).normalize())]
    if selected.empty:
        raise ValueError("no daily reference observations in requested range")
    selected["_month"] = selected["date"].dt.strftime("%Y-%m")
    plans = []
    for (symbol, month), group in selected.groupby(["symbol", "_month"], sort=True):
        group = group.drop(columns="_month").sort_values("date").reset_index(drop=True)
        plans.append(KlinePartition(symbol, month, group.date.min(),
                                    group.date.max() + pd.Timedelta(days=1), group))
    return plans


def validate_partition(frame: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Compare observed 5m bars with source daily bars without filling gaps."""
    required_days = pd.DatetimeIndex(daily["date"].unique()).sort_values()
    observed_days = pd.DatetimeIndex(frame["date"].dt.normalize().unique())
    missing = required_days.difference(observed_days)
    result = {
        "ok": True, "rows": len(frame), "required_days": len(required_days),
        "missing_days": missing.strftime("%Y-%m-%d").tolist(),
        "duplicate_keys": int(frame.duplicated(["date", "symbol"]).sum()),
        "internal_missing_bars": 0, "gap_days": [], "partial_days": [],
        "daily_mismatch_days": [], "max_abs_diff": {},
        "invalid_values": 0, "bad_timestamps": 0,
        "invalid_value_days": [], "bad_timestamp_days": [],
        "first_open": str(frame.date.min()) if len(frame) else None,
        "last_close": str(frame.close_time.max()) if len(frame) else None,
        "placeholder_bars": int(placeholder_kline_mask(frame).sum()),
    }
    if not frame.empty:
        values = frame[list(VALUE_COLUMNS)].to_numpy(dtype="float64")
        invalid = ~np.isfinite(values).all(axis=1)
        invalid |= frame[["open", "high", "low", "close"]].le(0).any(axis=1).to_numpy()
        invalid |= frame[list(SUM_COLUMNS)].lt(0).any(axis=1).to_numpy()
        invalid |= (frame.high < frame[["open", "close", "low"]].max(axis=1)).to_numpy()
        invalid |= (frame.low > frame[["open", "close", "high"]].min(axis=1)).to_numpy()
        invalid |= (frame.taker_buy_base_volume > frame.volume + 1e-8).to_numpy()
        invalid |= (frame.taker_buy_quote_volume > frame.quote_volume + 1e-8).to_numpy()
        result["invalid_values"] = int(invalid.sum())
        result["invalid_value_days"] = frame.loc[invalid, "date"].dt.strftime("%Y-%m-%d").unique().tolist()
        duration = frame.close_time - frame.date
        alignment = frame.date.astype("datetime64[ns]").astype("int64") % (BAR_MS * 1_000_000)
        bad_times = alignment.ne(0) | duration.ne(pd.Timedelta(milliseconds=BAR_MS - 1))
        result["bad_timestamps"] = int(bad_times.sum())
        result["bad_timestamp_days"] = frame.loc[bad_times, "date"].dt.strftime("%Y-%m-%d").unique().tolist()
        grouped = frame.sort_values("date").assign(_day=lambda x: x.date.dt.normalize())
        steps = grouped.groupby("_day", sort=False).date.diff() / pd.Timedelta(minutes=5)
        missing_steps = (steps - 1).clip(lower=0).fillna(0)
        result["internal_missing_bars"] = int(missing_steps.sum())
        result["gap_days"] = grouped.loc[missing_steps.gt(0), "_day"].drop_duplicates().dt.strftime("%Y-%m-%d").tolist()
        day_sizes = grouped.groupby("_day").agg(bars=("date", "size"),
            first_open=("date", "min"), last_close=("close_time", "max"))
        result["partial_days"] = [{"date": day.date().isoformat(), "bars": int(row.bars),
            "first_open": str(row.first_open), "last_close": str(row.last_close)}
            for day, row in day_sizes[day_sizes.bars.ne(288)].iterrows()]
        aggs = {"open": "first", "high": "max", "low": "min", "close": "last"}
        aggs.update({column: "sum" for column in SUM_COLUMNS})
        aggregated = grouped.groupby("_day").agg(aggs)
        reference = daily.set_index("date")
        joined = reference[list(VALUE_COLUMNS)].join(aggregated, how="inner", lsuffix="_daily", rsuffix="_5m")
        mismatch = np.zeros(len(joined), dtype=bool)
        for column in VALUE_COLUMNS:
            expected = joined[f"{column}_daily"].to_numpy(dtype="float64")
            actual = joined[f"{column}_5m"].to_numpy(dtype="float64")
            result["max_abs_diff"][column] = float(np.max(np.abs(actual - expected))) if len(joined) else None
            close = actual == expected if column == "trade_count" else np.isclose(actual, expected, rtol=1e-8, atol=1e-8)
            mismatch |= ~close
        result["daily_mismatch_days"] = joined.index[mismatch].strftime("%Y-%m-%d").tolist()
    result["ok"] = not any(result[key] for key in (
        "missing_days", "duplicate_keys", "internal_missing_bars", "daily_mismatch_days",
        "invalid_values", "bad_timestamps",
    ))
    return result


def _source_complete(quality: dict) -> bool:
    return not any(quality[key] for key in (
        "missing_days", "duplicate_keys", "internal_missing_bars", "invalid_values", "bad_timestamps",
    ))


def _accepted(metadata: dict) -> bool:
    quality = metadata["validation"]
    confirmed = {entry["date"] for entry in metadata.get("frequency_discrepancies", [])}
    return _source_complete(quality) and set(quality["daily_mismatch_days"]).issubset(confirmed)


def _same_candles(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    left, right = left.sort_values("date"), right.sort_values("date")
    if len(left) != len(right) or not np.array_equal(
        left.date.to_numpy(dtype="datetime64[ns]"), right.date.to_numpy(dtype="datetime64[ns]")
    ):
        return False
    a = left[list(VALUE_COLUMNS)].to_numpy(dtype="float64")
    b = right[list(VALUE_COLUMNS)].to_numpy(dtype="float64")
    return bool(np.allclose(a, b, rtol=1e-12, atol=1e-8) and np.array_equal(left.trade_count, right.trade_count))


def _daily_values(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {}
    ordered = frame.sort_values("date")
    sums = ordered[list(SUM_COLUMNS)].sum()
    return {"open": float(ordered.open.iloc[0]), "high": float(ordered.high.max()),
        "low": float(ordered.low.min()), "close": float(ordered.close.iloc[-1]),
        **{column: float(sums[column]) for column in SUM_COLUMNS}}


def _differing_candles(left: pd.DataFrame, right: pd.DataFrame) -> int:
    joined = left.set_index("date")[list(VALUE_COLUMNS)].join(
        right.set_index("date")[list(VALUE_COLUMNS)], how="outer", lsuffix="_left", rsuffix="_right")
    different = np.zeros(len(joined), dtype=bool)
    for column in VALUE_COLUMNS:
        a, b = joined[f"{column}_left"], joined[f"{column}_right"]
        different |= (a != b).to_numpy() if column == "trade_count" else ~np.isclose(a, b, rtol=1e-12, atol=1e-8)
    return int(different.sum())


def _aggregate_minutes(minute: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct complete 5m buckets from observed 1m candles, without fill."""
    minute = minute.sort_values("date")
    if minute.empty or minute.date.duplicated().any():
        raise ValueError("empty or duplicate minute observations")
    if minute.date.diff().dropna().ne(pd.Timedelta(minutes=1)).any():
        raise ValueError("missing minute observations")
    if (minute.close_time - minute.date).ne(pd.Timedelta(milliseconds=59_999)).any():
        raise ValueError("invalid minute candle duration")
    if not np.isfinite(minute[list(VALUE_COLUMNS)].to_numpy(dtype="float64")).all():
        raise ValueError("nonfinite minute candle values")
    indexed = minute.set_index("date")
    if indexed.resample("5min").size().ne(5).any():
        raise ValueError("incomplete five-minute reconstruction bucket")
    aggs = {"open": "first", "high": "max", "low": "min", "close": "last", "close_time": "last"}
    aggs.update({column: "sum" for column in SUM_COLUMNS})
    result = indexed.resample("5min").agg(aggs).reset_index()
    result["symbol"] = minute.symbol.iloc[0]
    return result.loc[:, minute.columns]


class ArchiveClient:
    """Thread-local HTTP sessions and immutable checksum-verified source cache."""

    def __init__(self, cache: Path, *, timeout=30.0, max_attempts=5):
        self.cache = Path(cache)
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.local = threading.local()

    def _session(self):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session

    def _request(self, url: str) -> bytes | None:
        for attempt in range(self.max_attempts):
            try:
                response = self._session().get(url, timeout=self.timeout)
                if response.status_code == 404:
                    return None
                if response.status_code == 429 or response.status_code >= 500:
                    response.raise_for_status()
                response.raise_for_status()
                return response.content
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status != 429 and status < 500:
                    raise
                if attempt + 1 == self.max_attempts:
                    raise
                time.sleep(min(30.0, 0.5 * 2**attempt))
        raise AssertionError("unreachable")

    def archive(self, symbol: str, period: str, kind: str) -> tuple[pd.DataFrame, dict] | None:
        filename = f"{symbol}-5m-{period}.zip"
        path = self.cache / symbol / filename
        checksum_path = path.with_suffix(".zip.CHECKSUM")
        url = f"{ARCHIVE_BASE}/{kind}/klines/{symbol}/5m/{filename}"
        if path.exists() and checksum_path.exists():
            payload = path.read_bytes()
            checksum = checksum_path.read_text(encoding="utf-8").split()[0]
        else:
            payload = self._request(url)
            if payload is None:
                return None
            checksum_payload = self._request(url + ".CHECKSUM")
            if checksum_payload is None:
                raise ValueError(f"missing official checksum for {filename}")
            checksum = checksum_payload.decode("utf-8").split()[0]
            if hashlib.sha256(payload).hexdigest() != checksum:
                raise ValueError(f"archive checksum mismatch: {filename}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".zip.tmp")
            temporary.write_bytes(payload)
            os.replace(temporary, path)
            checksum_path.write_bytes(checksum_payload)
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError(f"cached archive checksum mismatch: {filename}")
        frame = normalize_archive(payload, symbol)
        return frame, {"url": url, "sha256": checksum, "official_checksum_verified": True}

    def _api_interval(self, symbol: str, day: pd.Timestamp, interval: str) -> tuple[pd.DataFrame, dict]:
        start_ms = day.value // 1_000_000
        end_ms = (day + pd.Timedelta(days=1)).value // 1_000_000 - 1
        client = JsonHttpClient(self._session(), timeout=self.timeout, max_attempts=self.max_attempts)
        payload = client.get_json(BINANCE_KLINES_URL, params={"symbol": symbol, "interval": interval,
            "startTime": start_ms, "endTime": end_ms, "limit": 1500})
        if not isinstance(payload, list):
            raise ValueError(f"unexpected kline response for {symbol}")
        frame = _normalize_klines(payload, symbol)
        frame = frame[frame.date.ge(day) & frame.close_time.lt(day + pd.Timedelta(days=1))]
        fingerprint = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        return frame, {"url": BINANCE_KLINES_URL, "symbol": symbol, "date": str(day.date()),
            "interval": interval, "sha256": fingerprint, "official_checksum_verified": False, "source_type": "rest"}

    def api_day(self, symbol: str, day: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
        return self._api_interval(symbol, day, "5m")

    def api_daily(self, symbol: str, day: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
        return self._api_interval(symbol, day, "1d")

    def api_minute_day(self, symbol: str, day: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
        return self._api_interval(symbol, day, "1m")

    def fetch(self, plan: KlinePartition) -> tuple[pd.DataFrame, list[dict]]:
        monthly = self.archive(plan.symbol, plan.month, "monthly")
        if monthly is not None:
            frame, source = monthly
            return frame, [source]
        pieces, sources = [], []
        for day in plan.daily.date:
            available = self.archive(plan.symbol, day.date().isoformat(), "daily")
            if available is None:
                available = self.api_day(plan.symbol, day)
            frame, source = available
            pieces.append(frame)
            sources.append(source)
        return pd.concat(pieces, ignore_index=True), sources


def _paths(output: Path, plan: KlinePartition) -> tuple[Path, Path]:
    path = output / "klines" / plan.symbol / f"{plan.month}.parquet"
    return path, path.with_suffix(".metadata.json")


def _reference_hash(plan: KlinePartition) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(plan.daily[["date", "symbol", *VALUE_COLUMNS]], index=False).to_numpy().tobytes()).hexdigest()


def _process(plan: KlinePartition, output: Path, source: ArchiveClient) -> dict:
    path, metadata_path = _paths(output, plan)
    fingerprint = _reference_hash(plan)
    if path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("reference_hash") == fingerprint and _accepted(metadata) and metadata.get("parquet_sha256") == _sha256(path):
            return metadata
    frame, sources = source.fetch(plan)
    frame = frame[frame.date.ge(plan.start) & frame.close_time.lt(plan.end)].sort_values("date").reset_index(drop=True)
    quality = validate_partition(frame, plan.daily)
    # Retry observable source gaps through REST; retain the original diagnostics
    # if the repair itself is unavailable. Never synthesize candles.
    structural_days = set(quality["missing_days"] + quality["gap_days"] + quality["invalid_value_days"] + quality["bad_timestamp_days"])
    repair_days = structural_days | set(quality["daily_mismatch_days"])
    repair_errors = []
    frequency_discrepancies = []
    source_conflicts = []
    reconstructed_days = []
    for day in sorted(repair_days):
        try:
            replacement, provenance = source.api_day(plan.symbol, pd.Timestamp(day))
            target_daily = plan.daily[plan.daily.date.eq(pd.Timestamp(day))]
            replacement_quality = validate_partition(replacement, target_daily)
            reconstructed = False
            if not _source_complete(replacement_quality):
                minutes, provenance = source.api_minute_day(plan.symbol, pd.Timestamp(day))
                replacement = _aggregate_minutes(minutes)
                replacement_quality = validate_partition(replacement, target_daily)
                reconstructed = True
            if replacement_quality["ok"]:
                frame = pd.concat([frame[~frame.date.dt.normalize().eq(pd.Timestamp(day))], replacement], ignore_index=True).sort_values("date").reset_index(drop=True)
                sources.append(provenance)
                if reconstructed:
                    reconstructed_days.append({"date": day, "source_interval": "1m"})
            elif _source_complete(replacement_quality):
                archived_day = frame[frame.date.dt.normalize().eq(pd.Timestamp(day))]
                archive_agrees = _same_candles(archived_day, replacement)
                official_daily, daily_provenance = source.api_daily(plan.symbol, pd.Timestamp(day))
                daily_agrees = _same_candles(target_daily, official_daily)
                if archive_agrees or reconstructed or day in structural_days:
                    if daily_agrees:
                        frequency_discrepancies.append({"date": day,
                            "daily_reference": {column: float(target_daily.iloc[0][column]) for column in VALUE_COLUMNS},
                            "five_minute_aggregate": _daily_values(replacement),
                            "five_minute_api_sha256": None if reconstructed else provenance.get("sha256"),
                            "minute_api_sha256": provenance.get("sha256") if reconstructed else None,
                            "daily_api_sha256": daily_provenance.get("sha256"),
                            "archive_matches_5m_api": archive_agrees and not reconstructed,
                            "reconstructed_from_1m": reconstructed, "h5_matches_1d_api": True})
                        if reconstructed or day in structural_days:
                            frame = pd.concat([frame[~frame.date.dt.normalize().eq(pd.Timestamp(day))], replacement], ignore_index=True).sort_values("date").reset_index(drop=True)
                        if reconstructed:
                            reconstructed_days.append({"date": day, "source_interval": "1m"})
                        sources.extend([provenance, daily_provenance])
                if not daily_agrees or (not archive_agrees and not reconstructed and day not in structural_days):
                    source_conflicts.append({"date": day,
                        "kind": "archive_rest_disagreement" if not archive_agrees else "daily_reference_rest_disagreement",
                        "differing_candles": _differing_candles(archived_day, replacement),
                        "archive_aggregate": _daily_values(archived_day),
                        "five_minute_api_aggregate": _daily_values(replacement),
                        "daily_reference": _daily_values(target_daily),
                        "daily_api_values": _daily_values(official_daily),
                        "five_minute_api_sha256": provenance.get("sha256"),
                        "daily_api_sha256": daily_provenance.get("sha256"),
                        "h5_matches_1d_api": daily_agrees})
                    sources.extend([provenance, daily_provenance])
        except Exception as exc:
            repair_errors.append({"date": day, "error": f"{type(exc).__name__}: {exc}"})
    if repair_days:
        quality = validate_partition(frame, plan.daily)
    stored_frame = frame
    if path.exists():
        existing = pd.read_parquet(path)
        outside = existing[existing.date.lt(plan.start) | existing.date.ge(plan.end)]
        stored_frame = pd.concat([outside, frame], ignore_index=True).sort_values("date").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    stored_frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)
    metadata = {"symbol": plan.symbol, "month": plan.month, "interval": "5m", "reference_hash": fingerprint,
        "parquet_sha256": _sha256(path), "sources": sources, "validation": quality,
        "repair_errors": repair_errors, "frequency_discrepancies": frequency_discrepancies,
        "source_conflicts": source_conflicts,
        "reconstructed_days": reconstructed_days,
        "updated_at_utc": datetime.now(timezone.utc).isoformat()}
    _write_json(metadata_path, metadata)
    return metadata


def _load_plan(store_path: Path, *, symbols=None, start=None, end=None):
    with pd.HDFStore(store_path, mode="r") as store:
        universe = store["universe_monthly"]
        daily = store["klines_daily"]
    return plan_partitions(universe, daily, symbols=symbols, start=start, end=end)


def _summary(plans, results, failures, store_path, source_hash) -> dict:
    quality = [r["validation"] for r in results]
    invalid = [{"symbol": r["symbol"], "month": r["month"], "validation": r["validation"],
                "repair_errors": r.get("repair_errors", [])} for r in results if not _accepted(r)]
    frequency_discrepancies = [{"symbol": r["symbol"], **entry} for r in results for entry in r.get("frequency_discrepancies", [])]
    source_conflicts = [{"symbol": r["symbol"], **entry} for r in results for entry in r.get("source_conflicts", [])]
    reconstructed_days = [{"symbol": r["symbol"], **entry} for r in results for entry in r.get("reconstructed_days", [])]
    exclusions = []
    unresolved = 0
    for result in results:
        q = result["validation"]
        confirmed = {entry["date"] for entry in result.get("frequency_discrepancies", [])}
        structural = set(q["missing_days"] + q["gap_days"] + q.get("invalid_value_days", []) + q.get("bad_timestamp_days", []))
        unresolved += len(set(q["daily_mismatch_days"]) - confirmed)
        for day in sorted(structural | set(q["daily_mismatch_days"])):
            reason = "invalid_structure" if day in structural else (
                "confirmed_frequency_discrepancy" if day in confirmed else "unresolved_daily_mismatch")
            exclusions.append({"symbol": result["symbol"], "date": day, "reason": reason})
    actual_first = [q["first_open"] for q in quality if q["first_open"]]
    actual_last = [q["last_close"] for q in quality if q["last_close"]]
    return {"ok": not failures and not invalid and len(results) == len(plans),
        "source_complete": not failures and len(results) == len(plans) and all(_source_complete(q) for q in quality),
        "daily_consistency_ok": not failures and len(results) == len(plans) and not any(q["daily_mismatch_days"] for q in quality),
        "confirmed_frequency_discrepancy_days": len(frequency_discrepancies),
        "frequency_discrepancies": frequency_discrepancies,
        "unresolved_daily_mismatch_days": unresolved,
        "source_conflicts": source_conflicts,
        "quality_exclusions": sorted(exclusions, key=lambda entry: (entry["symbol"], entry["date"])),
        "reconstructed_days": reconstructed_days,
        "interval": "5m", "universe": "historical_top50", "symbols": len({p.symbol for p in plans}),
        "planned_partitions": len(plans), "saved_partitions": len(results),
        "rows": sum(q["rows"] for q in quality), "required_daily_observations": sum(len(p.daily) for p in plans),
        "first_open": min(actual_first) if actual_first else None,
        "last_close": max(actual_last) if actual_last else None,
        "missing_days": sum(len(q["missing_days"]) for q in quality),
        "duplicate_keys": sum(q["duplicate_keys"] for q in quality),
        "internal_missing_bars": sum(q["internal_missing_bars"] for q in quality),
        "daily_mismatch_days": sum(len(q["daily_mismatch_days"]) for q in quality),
        "partial_days": [{"symbol": r["symbol"], **day} for r in results for day in r["validation"]["partial_days"]],
        "placeholder_bars": sum(q["placeholder_bars"] for q in quality),
        "invalid_partitions": invalid, "failures": failures, "source_store": str(store_path.resolve()),
        "source_store_sha256": source_hash, "source_store_unchanged": _sha256(store_path) == source_hash,
        "updated_at_utc": datetime.now(timezone.utc).isoformat()}


def backfill_intraday(store_path: Path, output: Path, *, workers=6, symbols=None,
                      start=None, end=None, source=None) -> dict:
    """Populate missing/changed partitions; reruns reuse verified partitions."""
    store_path, output = Path(store_path), Path(output)
    if workers < 1 or workers > 16:
        raise ValueError("workers must be between 1 and 16")
    plans = _load_plan(store_path, symbols=symbols, start=start, end=end)
    source_hash = _sha256(store_path)
    source = source or ArchiveClient(output / "archives")
    results, failures = [], []
    with single_writer_lock(output / ".lock"):
        _write_json(output / "manifest.json", {"status": "running", "interval": "5m", "planned_partitions": len(plans),
            "symbols": len({p.symbol for p in plans}), "source_store_sha256": source_hash})
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(_process, plan, output, source): plan for plan in plans}
            for future in as_completed(pending):
                plan = pending[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    failures.append({"symbol": plan.symbol, "month": plan.month, "error": f"{type(exc).__name__}: {exc}"})
                    print(json.dumps({"partition_error": failures[-1]}, ensure_ascii=False), flush=True)
                completed = len(results) + len(failures)
                if completed == 1 or completed % 50 == 0 or completed == len(plans):
                    progress = {"status": "running", "completed": completed, "planned_partitions": len(plans),
                        "rows": sum(r["validation"]["rows"] for r in results), "failures": len(failures)}
                    _write_json(output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
        summary = _summary(plans, results, failures, store_path, source_hash)
        if not summary["source_store_unchanged"]:
            summary["ok"] = False
        _write_json(output / "manifest.json", summary)
        _write_json(output / "validation.json", summary)
        _write_json(output / "quality_exclusions.json", summary["quality_exclusions"])
    return summary


def validate_intraday(store_path: Path, output: Path, *, symbols=None, start=None,
                      end=None, workers=6) -> dict:
    """Re-read every Parquet partition, independently recomputing its quality."""
    store_path, output = Path(store_path), Path(output)
    if not output.is_dir():
        raise FileNotFoundError(output)
    if workers < 1 or workers > 16:
        raise ValueError("workers must be between 1 and 16")
    plans = _load_plan(store_path, symbols=symbols, start=start, end=end)
    source_hash = _sha256(store_path)
    results, failures = [], []

    def inspect(plan):
        path, metadata_path = _paths(output, plan)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if _sha256(path) != metadata["parquet_sha256"]:
            raise ValueError("Parquet checksum mismatch")
        frame = pd.read_parquet(path)
        frame = frame[frame.date.ge(plan.start) & frame.close_time.lt(plan.end)]
        quality = validate_partition(frame, plan.daily)
        evidence = metadata.get("frequency_discrepancies", []) if metadata["reference_hash"] == _reference_hash(plan) else []
        conflicts = metadata.get("source_conflicts", []) if metadata["reference_hash"] == _reference_hash(plan) else []
        return {"symbol": plan.symbol, "month": plan.month, "validation": quality, "frequency_discrepancies": evidence,
                "source_conflicts": conflicts,
                "reconstructed_days": metadata.get("reconstructed_days", [])}

    with single_writer_lock(output / ".lock"):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(inspect, plan): plan for plan in plans}
            for future in as_completed(pending):
                plan = pending[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    failures.append({"symbol": plan.symbol, "month": plan.month, "error": f"{type(exc).__name__}: {exc}"})
                completed = len(results) + len(failures)
                if completed % 250 == 0 or completed == len(plans):
                    print(json.dumps({"validation_completed": completed, "planned_partitions": len(plans), "failures": len(failures)}), flush=True)
        summary = _summary(plans, results, failures, store_path, source_hash)
        if not summary["source_store_unchanged"]:
            summary["ok"] = False
        _write_json(output / "validation.json", summary)
        _write_json(output / "quality_exclusions.json", summary["quality_exclusions"])
    return summary


def read_intraday_klines(output: Path, symbol: str, start, end) -> pd.DataFrame:
    """Read a bounded history using only bars closed by the requested cutoff."""
    first, cutoff = _utc(start), _utc(end)
    if first > cutoff:
        raise ValueError("start must not exceed end")
    last_open = cutoff - pd.Timedelta(milliseconds=BAR_MS - 1)
    if last_open < first:
        return _normalize_klines([], symbol)
    pieces = []
    for month in pd.period_range(first, last_open, freq="M"):
        path = Path(output) / "klines" / symbol / f"{month}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path)
        pieces.append(frame[frame.date.ge(first) & frame.close_time.le(cutoff)])
    return pd.concat(pieces, ignore_index=True).sort_values("date").reset_index(drop=True)
