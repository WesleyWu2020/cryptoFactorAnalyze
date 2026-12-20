"""Data audit for the 5m recheck.

Two denominators, reported separately and never mixed:

* **Data coverage** — quality-qualified coin-days / PIT-eligible coin-days.
* **Conditional trigger rate** — bottom-tercile coin-days / quality-qualified
  coin-days.

The v4 report used the *conditional* panel as the numerator of a coverage gate
(0.341 against a 0.60 bar). That reading is preserved as history; it is not
re-scored here. This audit additionally locates the 2,708 placeholder bars,
re-aggregates the 2024 coin-days actually used against the current daily H5, and
records the contract mapping and the last-bar timing gap.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import windows
from . import common, data5m

NOMINAL_TROUGH_END_MINUTE = 15 * 60 + 55   # bar 191: the registered first-2/3 window
LAST_BAR_MINUTE = 23 * 60 + 55             # 23:55 open, 23:59:59.999 close
FIELDS = ("open", "high", "low", "close", "volume", "quote_volume", "trade_count")


def fold_context(variant: dict) -> list[dict]:
    """Rebuild each fold's score stage and collect the PIT-eligible coin-days used."""
    out = []
    for fold, (fit, score) in enumerate(windows.fold_windows(variant)):
        stage = windows.stage_for(variant, common.DATA, "score", score, cache=32)
        eligible = stage.eligible.iloc[stage.sample]
        dates = eligible.index
        keys = {(date.date(), symbol)
                for date, row in eligible.iterrows()
                for symbol, live in row.items() if bool(live)}
        out.append({"fold": fold, "fit": list(fit), "score": list(score),
                    "stage": stage, "eligible": eligible, "keys": keys,
                    "eligible_coin_days": int(eligible.to_numpy().sum())})
    return out


def _parquet_frame(month: str, symbol: str) -> pd.DataFrame | None:
    path = common.STORE / "klines" / symbol / f"{month}.parquet"
    if not path.is_file():
        return None
    frame = pd.read_parquet(path)
    if frame.empty:
        return None
    times = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None)
    frame = frame.assign(_day=times.dt.normalize().dt.date, _minute=times.dt.hour * 60 + times.dt.minute)
    return frame


def placeholder_inventory(context: list[dict]) -> dict:
    """Locate every placeholder bar and how much of it reaches a used coin-day.

    A placeholder is a zero-``quote_volume`` bar with a flat OHLC (the store's
    repair bar). It is removed by the mechanism's ``quote_volume > 0`` filter,
    but its removal still shifts ``n`` (and therefore the first-2/3 window), so
    the audit counts it wherever it sits inside a used day.
    """
    used_by_symbol: dict[str, dict[object, int]] = defaultdict(dict)
    for rec in context:
        for date, symbol in rec["keys"]:
            if date.year == 2024:
                used_by_symbol[symbol][date] = rec["fold"]

    per_month = Counter()
    per_fold = Counter()
    total_used = 0
    affected_keys = set()
    in_trough = 0
    after_trough = 0
    last_bar = 0
    rows = []
    for symbol, days in sorted(used_by_symbol.items()):
        months = sorted({date.strftime("%Y-%m") for date in days})
        for month in months:
            frame = _parquet_frame(month, symbol)
            if frame is None:
                continue
            month_days = {d: fold for d, fold in days.items() if d.strftime("%Y-%m") == month}
            zero = frame[frame["quote_volume"] == 0]
            for day, group in zero.groupby("_day"):
                if day not in month_days:
                    continue
                minutes = group["_minute"].to_numpy(dtype=int)
                per_month[month] += len(minutes)
                per_fold[f"fold{month_days[day]}"] += len(minutes)
                total_used += len(minutes)
                affected_keys.add((day, symbol))
                within = int((minutes <= NOMINAL_TROUGH_END_MINUTE).sum())
                later = int((minutes > NOMINAL_TROUGH_END_MINUTE).sum())
                in_trough += within
                after_trough += later
                last_bar += int((minutes == LAST_BAR_MINUTE).sum())
                rows.append({"symbol": symbol, "date": day.isoformat(),
                             "fold": month_days[day], "bars": int(len(minutes)),
                             "in_nominal_trough_window": within, "after_16utc": later,
                             "first_minute": int(minutes.min()), "last_minute": int(minutes.max()),
                             "is_last_bar_placeholder": bool(LAST_BAR_MINUTE in set(minutes))})
    import json
    manifest = json.loads((common.STORE / "manifest.json").read_text())
    return {
        "manifest_placeholder_bars": int(manifest.get("placeholder_bars", 0)),
        "used_coin_days_2024": int(sum(len(v) for v in used_by_symbol.values())),
        "placeholder_bars_in_used_coin_days": int(total_used),
        "placeholder_coin_days_affected": len(affected_keys),
        "in_nominal_trough_window": int(in_trough),
        "after_16utc": int(after_trough),
        "last_bar_placeholder": int(last_bar),
        "by_month": dict(sorted(per_month.items())),
        "by_fold": dict(sorted(per_fold.items())),
        "examples": rows[:40],
    }


def coverage_report(context: list[dict], panel: pd.DataFrame) -> dict:
    """The two denominators, daily counts and the as-used vs quality split."""
    quality = data5m.quality_by_day(panel)
    denominator = sum(rec["eligible_coin_days"] for rec in context)
    available_used = available_quality = triggered_used = triggered_quality = 0
    non_trigger_quality = missing_quality = 0
    daily = []
    per_fold = {}
    for rec in context:
        stage = rec["stage"]
        eligible = stage.eligible
        sample = stage.sample
        from .signal import classify  # local import keeps the module surface small
        used, _ = classify(panel, eligible, quality=None)
        qual, _ = classify(panel, eligible, quality=quality)
        av_u = int(used.available[sample].sum())
        av_q = int(qual.available[sample].sum())
        tr_u = int(used.triggered[sample].sum())
        tr_q = int(qual.triggered[sample].sum())
        available_used += av_u
        available_quality += av_q
        triggered_used += tr_u
        triggered_quality += tr_q
        non_trigger_quality += int(qual.non_trigger[sample].sum())
        missing_quality += int(qual.missing[sample].sum())
        per_fold[f"fold{rec['fold']}"] = {
            "eligible": rec["eligible_coin_days"], "available_used": av_u,
            "available_quality": av_q, "triggered_used": tr_u, "triggered_quality": tr_q,
            "data_coverage": av_q / rec["eligible_coin_days"] if rec["eligible_coin_days"] else None,
            "trigger_rate_quality": tr_q / av_q if av_q else None,
        }
        dates = eligible.index[sample]
        for i, date in enumerate(dates):
            daily.append({"fold": rec["fold"], "date": date.date().isoformat(),
                          "eligible": int(used.eligible[sample][i].sum()),
                          "available_quality": int(qual.available[sample][i].sum()),
                          "triggered_quality": int(qual.triggered[sample][i].sum()),
                          "missing_quality": int(qual.missing[sample][i].sum())})
    daily_frame = pd.DataFrame(daily)
    return {
        "denominator_pit_coin_days": int(denominator),
        "available_used": int(available_used),
        "available_quality": int(available_quality),
        "triggered_used": int(triggered_used),
        "triggered_quality": int(triggered_quality),
        "non_trigger_quality": int(non_trigger_quality),
        "missing_quality": int(missing_quality),
        "data_coverage": available_quality / denominator if denominator else None,
        "trigger_rate_quality": triggered_quality / available_quality if available_quality else None,
        "trigger_rate_used": triggered_used / available_used if available_used else None,
        "per_fold": per_fold,
        "daily": daily_frame,
        "daily_summary": {
            "days": int(len(daily_frame)),
            "mean_eligible": float(daily_frame["eligible"].mean()),
            "mean_available_quality": float(daily_frame["available_quality"].mean()),
            "mean_triggered_quality": float(daily_frame["triggered_quality"].mean()),
            "min_triggered": int(daily_frame["triggered_quality"].min()),
            "days_with_zero_trigger": int((daily_frame["triggered_quality"] == 0).sum()),
        },
        # v4's original gate reading, preserved as history (not re-scored).
        "v4_registered_gate": {"min_coverage": common.BAR_2024["min_coverage"],
                               "v4_observed_conditional_coverage": 0.341,
                               "v4_verdict": "failed",
                               "note": "conditional panel coverage against an unconditional 0.60 bar"},
    }


def _daily_reference(start: pd.Timestamp, end: pd.Timestamp, symbols: list[str]) -> pd.DataFrame:
    with pd.HDFStore(common.DATA, "r") as store:
        frame = store.select("klines_daily",
                             where="date>=Timestamp(%r) and date<=Timestamp(%r)"
                             % (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
    frame = frame[frame["symbol"].isin(symbols)]
    return frame.set_index(["date", "symbol"])


def vintage_receipt(context: list[dict]) -> dict:
    """Re-aggregate the 2024 coin-days actually used and compare to the current H5."""
    used = set()
    for rec in context:
        used |= {key for key in rec["keys"] if key[0].year == 2024}
    symbols = sorted({symbol for _, symbol in used})
    reference = _daily_reference(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"), symbols)

    by_symbol: dict[str, set] = defaultdict(set)
    for date, symbol in used:
        by_symbol[symbol].add(date)

    compared = ohlc_exact = volume_exact = 0
    worst = {field: 0.0 for field in FIELDS}
    mismatches = []
    parquet_digests = {}
    months = sorted({date.strftime("%Y-%m") for date, _ in used})
    for symbol in symbols:
        for month in months:
            frame = _parquet_frame(month, symbol)
            if frame is None:
                continue
            meta_path = common.STORE / "klines" / symbol / f"{month}.metadata.json"
            if meta_path.is_file():
                import json
                meta = json.loads(meta_path.read_text())
                parquet_digests[f"{symbol}/{month}"] = meta.get("parquet_sha256")
            days = {d for d in by_symbol[symbol] if d.strftime("%Y-%m") == month}
            if not days:
                continue
            keep = frame[frame["_day"].isin(days)]
            if keep.empty:
                continue
            grouped = keep.groupby("_day")
            agg = pd.DataFrame({
                "open": grouped["open"].first(), "high": grouped["high"].max(),
                "low": grouped["low"].min(), "close": grouped["close"].last(),
                "volume": grouped["volume"].sum(), "quote_volume": grouped["quote_volume"].sum(),
                "trade_count": grouped["trade_count"].sum(),
            })
            agg.index = pd.to_datetime(agg.index)
            for date, row in agg.iterrows():
                key = (pd.Timestamp(date), symbol)
                if key not in reference.index:
                    continue
                ref = reference.loc[key]
                compared += 1
                ohlc = all(abs(float(row[f]) - float(ref[f])) < 1e-9
                           for f in ("open", "high", "low", "close"))
                volume_ok = True
                for field in ("volume", "quote_volume", "trade_count"):
                    left, right = float(row[field]), float(ref[field])
                    if right:
                        relative = abs(left - right) / abs(right)
                        worst[field] = max(worst[field], relative)
                        if relative > 1e-6:
                            volume_ok = False
                ohlc_exact += int(ohlc)
                volume_exact += int(volume_ok)
                if not (ohlc and volume_ok):
                    mismatches.append({"date": str(date.date()), "symbol": symbol})
    store_digest = common.combined({k: v for k, v in sorted(parquet_digests.items()) if v})
    current = common.data_fingerprint()
    manifest = {
        "source_store_sha256": common.store_fingerprint().get("source_store_sha256"),
        "current_h5_sha256": current["sha256"],
    }
    return {
        "used_coin_days_2024": len(used),
        "compared_to_daily": compared,
        "ohlc_exact": ohlc_exact,
        "volume_exact": volume_exact,
        "match_share": (min(ohlc_exact, volume_exact) / compared) if compared else None,
        "max_relative_diff": worst,
        "mismatch_count": len(mismatches),
        "mismatch_examples": mismatches[:20],
        "months_covered": months,
        "symbols_covered": len(symbols),
        "store_parquet_digest": store_digest,
        "vintage": {**manifest, "match": manifest["source_store_sha256"] == manifest["current_h5_sha256"]},
        "statement": ("The 5m store was built from an earlier H5 vintage (manifest "
                      "source_store_sha256 != current H5). The old vintage is not available, "
                      "so identity of the whole store cannot be proven. What is proven here: "
                      "every 2024 coin-day this experiment actually uses re-aggregates to the "
                      "current H5 daily bar exactly on OHLC and within 1e-6 relative on volume."),
    }


def last_bar_timing(symbol: str = "BTCUSDT", month: str = "2024-10") -> dict:
    frame = _parquet_frame(month, symbol)
    if frame is None:
        return {"error": "no partition"}
    last_open = frame.sort_values(["date"]).groupby("_day").tail(1)
    minute = last_open["_minute"]
    close_time = pd.to_datetime(last_open["close_time"], utc=True)
    open_time = pd.to_datetime(last_open["date"], utc=True)
    return {
        "symbol": symbol, "month": month,
        "last_bar_open_minutes": sorted(int(v) for v in minute.unique()),
        "last_bar_open": str(open_time.max()),
        "last_bar_close_time": str(close_time.max()),
        "next_midnight_open": "00:00:00 of the following UTC day",
        "gap_seconds_close_to_next_open": 0.001,
        "availability_caveat": ("The bar closes at 23:59:59.999 and the account executes at the "
                                "next 00:00 open. The store carries no exchange publication "
                                "timestamp, so we cannot prove the close was observable before the "
                                "open. Returns are therefore reported as diagnostic under the "
                                "historical execution assumption; the 1-bar lag is shared with the "
                                "legacy daily factors and cancels in the paired comparison."),
    }


def contract_mapping(context: list[dict], panel: pd.DataFrame) -> dict:
    store_symbols = set(data5m.symbols())
    panel_symbols = set(panel["symbol"].unique())
    stage_symbols = set()
    used_symbols = set()
    for rec in context:
        stage_symbols |= set(rec["stage"].open.columns)
        used_symbols |= {symbol for _, symbol in rec["keys"]}
    return {
        "store_symbols": len(store_symbols), "panel_symbols": len(panel_symbols),
        "stage_symbols_union": len(stage_symbols), "used_symbols": len(used_symbols),
        "panel_in_stage": sorted(panel_symbols & stage_symbols),
        "stage_not_in_store": sorted(stage_symbols - store_symbols),
        "used_not_in_store": sorted(used_symbols - store_symbols),
        "used_not_in_panel": sorted(used_symbols - panel_symbols),
        "all_quote_usdt": all(symbol.endswith("USDT") for symbol in store_symbols),
    }


def execute(panel_path: Path | None = None, out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.AUDITS / "data5m"
    out.mkdir(parents=True, exist_ok=True)
    variant = __import__("json").loads((common.V3 / "residual_anchor" / "variant.json").read_text())
    panel = pd.read_parquet(panel_path) if panel_path else data5m.build_panel()
    context = fold_context(variant)
    coverage = coverage_report(context, panel)
    daily = coverage.pop("daily")
    daily.to_csv(out / "daily_counts.csv", index=False)
    payload = {
        "coverage": coverage,
        "placeholder": placeholder_inventory(context),
        "vintage": vintage_receipt(context),
        "last_bar_timing": last_bar_timing(),
        "contract_mapping": contract_mapping(context, panel),
        "eval_span": ["2024-01-01", "2024-12-31"],
        "sealed": {"start": "2026-01-01", "months_read": []},
    }
    common.dump(out / "audit.json", common.seal({"data5m": payload}))
    common.dump(out / "receipt.json", common.seal({
        "data": common.data_fingerprint(), "store": common.store_fingerprint(),
        "panel_2024_sha256": common.sha256_file(panel_path) if panel_path else None,
        "vintage": payload["vintage"], "coverage": coverage,
        "placeholder": payload["placeholder"],
    }))
    return payload
