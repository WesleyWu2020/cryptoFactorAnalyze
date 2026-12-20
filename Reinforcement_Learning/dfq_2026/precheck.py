"""Pre-freeze data verification: coverage, quality flags and fingerprints only.

This module never derives returns, labels or performance. It only establishes
that the local store really covers the four registered windows and records the
content fingerprint and the last observable timestamps of each table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import protocol

KLINE_COLUMNS = ["date", "symbol"]
PANEL_COLUMNS = ["date", "binance_symbol", "has_complete_kline", "has_complete_funding",
                 "has_placeholder_kline", "funding_coverage_status"]
UNIVERSE_COLUMNS = ["decision_date", "effective_date", "effective_end_date", "binance_symbol"]


def _read(path: Path, table: str, columns, where=None) -> pd.DataFrame:
    with pd.HDFStore(path, mode="r") as store:
        return store.select(table, where=where, columns=columns)


def run_precheck(run: Path, data: Path, config: dict) -> dict:
    protocol.verify_config(config)
    run.mkdir(parents=True, exist_ok=True)
    stat = data.stat()
    klines = _read(data, "klines_daily", KLINE_COLUMNS)
    klines["date"] = pd.to_datetime(klines["date"])
    panel = _read(data, "research_panel_daily", PANEL_COLUMNS)
    panel["date"] = pd.to_datetime(panel["date"])
    universe = _read(data, "universe_monthly", UNIVERSE_COLUMNS)
    universe["decision_date"] = pd.to_datetime(universe["decision_date"])
    universe["effective_date"] = pd.to_datetime(universe["effective_date"])
    funding = _read(data, "funding_events", ["funding_time", "symbol"])
    funding["funding_time"] = pd.to_datetime(funding["funding_time"], utc=True)

    payload = {
        "generated_utc": protocol.utc_now(),
        "statement": ("Coverage and quality verification before any training or test read. "
                      "No return, label or performance series was computed here."),
        "source": str(data),
        "source_bytes": stat.st_size,
        "source_mtime_utc": pd.Timestamp(stat.st_mtime, unit="s", tz="UTC").isoformat(),
        "source_sha256": protocol.digest(data),
        "tables": {
            "klines_daily": {"rows": int(len(klines)),
                             "min_date": str(klines["date"].min().date()),
                             "max_date": str(klines["date"].max().date()),
                             "symbols": int(klines["symbol"].nunique())},
            "research_panel_daily": {"rows": int(len(panel)),
                                     "min_date": str(panel["date"].min().date()),
                                     "max_date": str(panel["date"].max().date()),
                                     "symbols": int(panel["binance_symbol"].nunique())},
            "universe_monthly": {"rows": int(len(universe)),
                                 "max_decision_date": str(universe["decision_date"].max().date()),
                                 "max_effective_date": str(universe["effective_date"].max().date())},
            "funding_events": {"rows": int(len(funding)),
                               "min_time_utc": funding["funding_time"].min().isoformat(),
                               "max_time_utc": funding["funding_time"].max().isoformat(),
                               "symbols": int(funding["symbol"].nunique())},
        },
        "stages": {},
    }
    for name in protocol.STAGE_ORDER:
        start, end = (pd.Timestamp(value) for value in config["stages"][name])
        days = pd.date_range(start, end, freq="D")
        window = klines[(klines["date"] >= start) & (klines["date"] <= end)]
        presence = window.groupby("date")["symbol"].nunique()
        months = universe[(universe["decision_date"] >= start) & (universe["decision_date"] <= end)]
        effective = months.drop_duplicates("decision_date").set_index("decision_date")["effective_date"]
        window_funding = funding[(funding["funding_time"] >= start.tz_localize("UTC"))
                                 & (funding["funding_time"] < (end + pd.Timedelta(days=1)).tz_localize("UTC"))]
        members = months.drop_duplicates("binance_symbol")["binance_symbol"].astype(str)
        panel_window = panel[(panel["date"] >= start) & (panel["date"] <= end)
                             & panel["binance_symbol"].astype(str).isin(set(members))]
        status = panel_window["funding_coverage_status"].astype(str)
        payload["stages"][name] = {
            "window": [start.date().isoformat(), end.date().isoformat()],
            "calendar_days": int(len(days)),
            "kline_dates_present": int(presence.size),
            "missing_kline_dates": [str(day.date()) for day in days.difference(presence.index)],
            "symbols_with_any_kline": int(window["symbol"].nunique()),
            "mean_symbols_per_day": float(presence.mean()) if presence.size else 0.0,
            "universe_decision_dates": int(effective.size),
            "first_universe_effective": str(effective.min().date()) if effective.size else None,
            "last_universe_decision": str(effective.index.max().date()) if effective.size else None,
            "funding_events": int(len(window_funding)),
            "funding_last_event_utc": (window_funding["funding_time"].max().isoformat()
                                       if len(window_funding) else None),
            "pool_quality_rows": int(len(panel_window)),
            "pool_incomplete_kline_days": int((~panel_window["has_complete_kline"].astype(bool)).sum()),
            "pool_placeholder_kline_days": int(panel_window["has_placeholder_kline"].astype(bool).sum()),
            "pool_interpolated_funding_days": int((status == "interpolated").sum()),
            "pool_partial_funding_days": int((status == "partial").sum()),
            "pool_incomplete_funding_days": int((~panel_window["has_complete_funding"].astype(bool)).sum()),
        }

    final_day = pd.Timestamp(config["authorization"]["sealed_end"])
    last = panel[panel["date"] == final_day]
    effective_end = universe["effective_end_date"].fillna(pd.Timestamp("2100-01-01"))
    members_final = universe[(universe["effective_date"] <= final_day) & (effective_end >= final_day)][
        "binance_symbol"].astype(str).unique()
    covered = set(last[last["has_complete_kline"].astype(bool)]["binance_symbol"].astype(str))
    payload["final_day_audit"] = {
        "date": final_day.date().isoformat(),
        "panel_rows": int(len(last)),
        "complete_kline_symbols": int(len(covered)),
        "effective_members_on_final_day": int(len(members_final)),
        "members_without_complete_kline": sorted(set(members_final) - covered),
        "placeholder_on_final_day": sorted(last[last["has_placeholder_kline"].astype(bool)]["binance_symbol"].astype(str)),
    }
    protocol.dump(run / "receipts" / "data_precheck.json", payload)
    return payload
