"""5-minute data audit: where the quality gaps are, and whether a gate can pass.

The v3 report quotes three numbers — 73 frequency-inconsistent days, 116
daily-inconsistent days, and a PIT coverage gap — without saying which months,
coins or contracts they sit in. This module takes them apart twice.

First from the manifest (metadata only, no price values): every flagged day is
bucketed by symbol and by month, and split by whether it falls inside the
2024-01-01..2025-12-31 evaluation span or outside it.

Second by direct measurement on sampled month partitions: the 5m bars of a month
are aggregated to a UTC day and compared, field by field, against
``klines_daily`` in ``data/crypto_quant.h5`` on the same day. That is the check the
manifest asserts but does not let you audit, and it is the one that matters: a 5m
feature is only usable if its own daily aggregate is the daily panel.

Sealed window
-------------
The 5m store runs to 2026-10-03, i.e. into the sealed period. Every partition read
here has a month on or before 2025-12 and every daily comparison is restricted to
the same dates: a 2026 month is never opened and no 2026 price or volume value is
read. The manifest numbers are pre-computed counts, not values.

Provenance
----------
``manifest["source_store_sha256"]`` is ``49301cfb…`` while the file on disk is
``0e621685…``: the 5m store was built against an earlier vintage of
``data/crypto_quant.h5`` than the one every daily number in this round comes from.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import common

STORE = common.ROOT / "data" / "crypto_quant_5m"
SEALED_START = pd.Timestamp("2026-01-01")
EVAL_START = pd.Timestamp("2024-01-01")
EVAL_END = pd.Timestamp("2025-12-31")
PROBE_MONTHS = ("2024-01", "2024-07", "2025-01", "2025-07", "2025-12")
FIELDS = ("open", "high", "low", "close", "volume", "quote_volume", "trade_count")

#: Frozen before any partition was opened. A criterion is met or not; the
#: thresholds are not tuned after seeing a signal.
GATE = {
    "G1_span_frequency_discrepancy_days": "confirmed frequency-discrepancy days inside 2024-01-01..2025-12-31 == 0",
    "G2_daily_aggregate_match": "on sampled months, >= 99.5% of symbol-days match the daily panel exactly on OHLC and within 1e-6 relative on volume fields",
    "G3_bar_count_complete": ">= 95% of sampled symbol-days have exactly 288 bars",
    "G4_duplicate_keys": "duplicate timestamps == 0",
    "G5_last_bar_available": "the last bar of a UTC day is 23:55, i.e. the day's information set is closed before the next open",
    "G6_grid_alignment": "every timestamp sits on the 5-minute UTC grid",
    "G7_vintage": "manifest source_store_sha256 equals the current data/crypto_quant.h5 sha256",
}


def _month_of(value) -> str:
    return str(pd.Timestamp(value))[:7]


def manifest_breakdown(manifest: dict) -> dict:
    freq = manifest.get("frequency_discrepancies") or []
    conflicts = manifest.get("source_conflicts") or []
    exclusions = manifest.get("quality_exclusions") or []
    invalid = manifest.get("invalid_partitions") or []
    partial = manifest.get("partial_days") or []

    def split(rows, key="date"):
        inside, outside = [], []
        for row in rows:
            date = pd.Timestamp(row[key])
            (inside if EVAL_START <= date <= EVAL_END else outside).append(row)
        return inside, outside

    def by_month(rows, key="date"):
        return dict(sorted(Counter(_month_of(r[key]) for r in rows).items()))

    def by_symbol(rows):
        return dict(sorted(Counter(r["symbol"] for r in rows).items(), key=lambda kv: -kv[1]))

    freq_in, freq_out = split(freq)
    excl_in, excl_out = split(exclusions)
    partial_in, partial_out = split(partial)
    mismatch_days = [{"symbol": row["symbol"], "date": day, "month": row["month"]}
                     for row in invalid
                     for day in (row.get("validation", {}).get("daily_mismatch_days") or [])]
    mismatch_in, mismatch_out = split(mismatch_days)

    field_pattern = Counter()
    for row in freq:
        ref, agg = row.get("daily_reference") or {}, row.get("five_minute_aggregate") or {}
        ohlc_equal = all(abs(float(ref.get(k, np.nan)) - float(agg.get(k, np.nan))) < 1e-9
                         for k in ("open", "high", "low", "close"))
        ratios = {key: float(agg[key]) / float(ref[key])
                  for key in ("volume", "quote_volume", "trade_count")
                  if ref.get(key) and agg.get(key)}
        field_pattern[(ohlc_equal, round(ratios.get("volume", 0.0), 4),
                       round(ratios.get("trade_count", 0.0), 4))] += 1

    return {
        "frequency_discrepancy_days": {"total": len(freq), "in_span": len(freq_in),
                                       "outside_span": len(freq_out),
                                       "by_month_in_span": by_month(freq_in),
                                       "by_month_outside": by_month(freq_out),
                                       "by_symbol_outside": by_symbol(freq_out),
                                       "earliest": min((r["date"] for r in freq), default=None),
                                       "latest": max((r["date"] for r in freq), default=None)},
        "quality_exclusions": {"total": len(exclusions), "in_span": len(excl_in),
                               "outside_span": len(excl_out),
                               "by_reason": dict(Counter(r["reason"] for r in exclusions)),
                               "by_month_in_span": by_month(excl_in),
                               "by_month_outside": by_month(excl_out)},
        "daily_mismatch_days": {"total": len(mismatch_days), "in_span": len(mismatch_in),
                                "outside_span": len(mismatch_out),
                                "by_month_in_span": by_month(mismatch_in),
                                "by_month_outside": by_month(mismatch_out)},
        "source_conflicts": {"total": len(conflicts),
                             "by_kind": dict(Counter(r.get("kind") for r in conflicts)),
                             "by_month": dict(sorted(Counter(_month_of(r["date"]) for r in conflicts).items())),
                             "in_span": len(split(conflicts)[0])},
        "partial_days": {"total": len(partial), "in_span": len(partial_in),
                         "outside_span": len(partial_out),
                         "by_month_in_span": by_month(partial_in),
                         "by_month_outside": by_month(partial_out),
                         "by_symbol_in_span": by_symbol(partial_in)},
        "invalid_partitions": {"total": len(invalid),
                               "by_month": dict(sorted(Counter(r["month"] for r in invalid).items()))},
        "discrepancy_pattern": [
            {"ohlc_equal": bool(k[0]), "volume_ratio": k[1], "trade_count_ratio": k[2], "days": v}
            for k, v in field_pattern.most_common(10)],
        "placeholder_bars": manifest.get("placeholder_bars"),
        "reconstructed_days": manifest.get("reconstructed_days"),
        "rows": manifest.get("rows"), "symbols": manifest.get("symbols"),
        "first_open": manifest.get("first_open"), "last_close": manifest.get("last_close"),
        "missing_days": manifest.get("missing_days"),
        "duplicate_keys": manifest.get("duplicate_keys"),
        "internal_missing_bars": manifest.get("internal_missing_bars"),
        "daily_mismatch_days_total_field": manifest.get("daily_mismatch_days"),
    }


def _daily_reference(symbols, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    with pd.HDFStore(common.DATA, "r") as store:
        frame = store.select("klines_daily", where="date>=Timestamp(%r) and date<=Timestamp(%r)"
                             % (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
    frame = frame[frame["symbol"].isin(symbols)]
    return frame.set_index(["date", "symbol"])


def probe_month(month: str, symbols: list[str], reference: pd.DataFrame) -> dict:
    """Aggregate one month of 5m bars to UTC days and compare with the daily panel."""
    if pd.Timestamp(f"{month}-01") >= SEALED_START:
        raise RuntimeError(f"{month} is inside the sealed window")
    rows, anomalies, grid = 0, [], 0
    aggregates = []
    off_grid = duplicates = 0
    bars_per_day = Counter()
    for symbol in symbols:
        path = STORE / "klines" / symbol / f"{month}.parquet"
        if not path.is_file():
            anomalies.append({"symbol": symbol, "reason": "missing_partition"})
            continue
        frame = pd.read_parquet(path)
        if frame.empty:
            anomalies.append({"symbol": symbol, "reason": "empty_partition"})
            continue
        times = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None)
        duplicates += int(times.duplicated().sum())
        off_grid += int(((times.dt.minute % 5 != 0) | (times.dt.second != 0)).sum())
        day = times.dt.normalize()
        for value, count in day.value_counts().items():
            bars_per_day[int(count)] += 1
        rows += len(frame)
        grouped = frame.assign(_day=day).groupby("_day")
        agg = pd.DataFrame({
            "open": grouped["open"].first(), "high": grouped["high"].max(),
            "low": grouped["low"].min(), "close": grouped["close"].last(),
            "volume": grouped["volume"].sum(), "quote_volume": grouped["quote_volume"].sum(),
            "trade_count": grouped["trade_count"].sum(), "bars": grouped.size(),
        })
        agg["symbol"] = symbol
        aggregates.append(agg.reset_index().rename(columns={"_day": "date"}))
    if not aggregates:
        return {"month": month, "error": "no partitions read"}
    five = pd.concat(aggregates, ignore_index=True)
    five = five[five["date"] <= EVAL_END]
    merged = five.set_index(["date", "symbol"]).join(reference, how="inner", rsuffix="_daily")
    compared = len(merged)
    exact_ohlc = 0
    volume_ok = 0
    worst = {field: 0.0 for field in FIELDS}
    mismatched = []
    for row in merged.itertuples():
        ohlc = all(abs(float(getattr(row, f)) - float(getattr(row, f + "_daily"))) < 1e-9
                   for f in ("open", "high", "low", "close") if hasattr(row, f + "_daily"))
        volume = True
        for field in ("volume", "quote_volume", "trade_count"):
            left, right = float(getattr(row, field)), float(getattr(row, field + "_daily"))
            if right:
                relative = abs(left - right) / abs(right)
                worst[field] = max(worst[field], relative)
                if relative > 1e-6:
                    volume = False
        exact_ohlc += int(ohlc)
        volume_ok += int(volume)
        if not (ohlc and volume):
            mismatched.append({"date": str(row.Index[0])[:10], "symbol": row.Index[1],
                               "bars": int(row.bars)})
    total_days = int(five.shape[0])
    complete = sum(v for k, v in bars_per_day.items() if k == 288)
    return {"month": month, "symbols_read": len(symbols), "five_minute_rows": rows,
            "symbol_days": total_days, "compared_to_daily": compared,
            "ohlc_exact_days": exact_ohlc, "volume_exact_days": volume_ok,
            "mismatched_days": len(mismatched), "mismatched_examples": mismatched[:10],
            "max_relative_diff": worst,
            "bar_count_histogram": dict(sorted(bars_per_day.items())),
            "days_with_288_bars": complete,
            "share_288": complete / max(total_days, 1),
            "off_grid_bars": off_grid, "duplicate_timestamps": duplicates,
            "anomalies": anomalies[:10], "anomaly_count": len(anomalies)}


def sealed_check() -> dict:
    months = sorted({path.stem for path in (STORE / "klines").glob("*/*.parquet")})
    sealed = [m for m in months if pd.Timestamp(f"{m}-01") >= SEALED_START]
    return {"month_partitions_present": len(months), "first": months[0], "last": months[-1],
            "sealed_months_present": sealed, "sealed_months_read": [],
            "note": "months on or after 2026-01 are never opened"}


def execute(out: Path = common.AUDITS / "data5m") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((STORE / "manifest.json").read_text())
    validation = json.loads((STORE / "validation.json").read_text())
    breakdown = manifest_breakdown(manifest)

    symbols = sorted(p.stem for p in (STORE / "klines").iterdir() if p.is_dir())
    probes = []
    for month in PROBE_MONTHS:
        start = pd.Timestamp(f"{month}-01")
        end = start + pd.offsets.MonthEnd(0)
        reference = _daily_reference(symbols, start, end)
        probe = probe_month(month, symbols, reference)
        probes.append(probe)
        print(f"{month}: days={probe['symbol_days']} ohlc_exact={probe['ohlc_exact_days']} "
              f"vol_exact={probe['volume_exact_days']} worst={probe['max_relative_diff']}", flush=True)

    total_days = sum(p["symbol_days"] for p in probes)
    total_ohlc = sum(p["ohlc_exact_days"] for p in probes)
    total_volume = sum(p["volume_exact_days"] for p in probes)
    match_share = min(total_ohlc, total_volume) / max(total_days, 1)
    share_288 = sum(p["days_with_288_bars"] for p in probes) / max(total_days, 1)
    duplicates = sum(p["duplicate_timestamps"] for p in probes)
    off_grid = sum(p["off_grid_bars"] for p in probes)
    latest_last_bar = None
    sample = STORE / "klines" / "BTCUSDT" / f"{PROBE_MONTHS[-1]}.parquet"
    if sample.is_file():
        times = pd.to_datetime(pd.read_parquet(sample, columns=["date"])["date"], utc=True)
        latest_last_bar = str(times.max().time())

    results = {
        "G1_span_frequency_discrepancy_days": {
            "observed": breakdown["frequency_discrepancy_days"]["in_span"], "threshold": 0,
            "pass": breakdown["frequency_discrepancy_days"]["in_span"] == 0},
        "G2_daily_aggregate_match": {"observed": match_share, "threshold": 0.995,
                                     "pass": match_share >= 0.995},
        "G3_bar_count_complete": {"observed": share_288, "threshold": 0.95,
                                  "pass": share_288 >= 0.95},
        "G4_duplicate_keys": {"observed": duplicates, "threshold": 0, "pass": duplicates == 0},
        "G5_last_bar_available": {"observed": latest_last_bar,
                                  "pass": bool(latest_last_bar and latest_last_bar.startswith("23:55"))},
        "G6_grid_alignment": {"observed": off_grid, "pass": off_grid == 0},
        "G7_vintage": {"observed": manifest.get("source_store_sha256"),
                       "current": common.data_fingerprint()["sha256"],
                       "pass": manifest.get("source_store_sha256") == common.data_fingerprint()["sha256"]},
    }
    payload = {
        "manifest_ok": manifest.get("ok"),
        "daily_consistency_ok": manifest.get("daily_consistency_ok"),
        "breakdown": breakdown, "probes": probes, "gate": GATE, "gate_results": results,
        "passed": all(v.get("pass") for v in results.values()),
        "failed": [k for k, v in results.items() if not v.get("pass")],
        "provenance": {"manifest_source_store_sha256": manifest.get("source_store_sha256"),
                       "current_h5_sha256": common.data_fingerprint()["sha256"],
                       "vintage_match": manifest.get("source_store_sha256") == common.data_fingerprint()["sha256"],
                       "manifest_updated_at_utc": manifest.get("updated_at_utc")},
        "sealed": sealed_check(), "eval_span": [str(EVAL_START.date()), str(EVAL_END.date())],
        "validation_ok": validation.get("ok"),
        "totals": {"symbol_days_sampled": total_days, "ohlc_exact": total_ohlc,
                   "volume_exact": total_volume, "match_share": match_share,
                   "share_288": share_288},
    }
    common.dump(out / "audit.json", common.seal({"data5m": payload}))
    return payload
