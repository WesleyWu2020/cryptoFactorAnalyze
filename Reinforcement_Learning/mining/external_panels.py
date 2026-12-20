"""Sealed ext_v3 panels for DFQ: existing extended panels + external daily fields.

The ``ext_v3`` vocabulary keeps every panel already served to ``ext_v1`` /
``ext_v2`` and adds the archived external daily derivatives panels under
``data/external_daily_cmc100_repaired`` (Binance OI / long-short ratios /
premium, Bybit funding / OI, Binance spot activity).

Every panel follows the same daily-grid contract as the frozen DFQ stages:

* index is the closed-UTC-day calendar, columns are the base HDF5 symbols;
* a value on day ``D`` only uses observations from UTC day ``D`` or earlier,
  and is consumed by the signal on day ``D`` to execute at ``D+1`` open;
* ``+/-inf`` is invalid and is stored as ``NaN``; missing cells are never
  filled, shifted or forward-filled;
* the sealed snapshot never carries rows after ``SEALED_END`` (2025-12-31),
  so the 2026 confirmation window cannot enter the file.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.data_provider import EXTERNAL_DAILY_FIELDS, DataProvider
from Reinforcement_Learning.mining import features_5m
from Reinforcement_Learning.mining.snapshot_ext import write_snapshot_ext

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "crypto_quant.h5"
EXTERNAL_SOURCE = ROOT / "data" / "external_daily_cmc100_repaired"
INTRADAY_ROOT = ROOT / "data" / "crypto_quant_5m"
BARS_ROOT = INTRADAY_ROOT / "klines"
EXCLUSIONS = INTRADAY_ROOT / "quality_exclusions.json"
HISTORY_START = pd.Timestamp("2023-07-05")
SEALED_END = pd.Timestamp("2025-12-31")

# Panels that make up the ext_v3 vocabulary beyond the legacy fourteen fields.
EXT_V1_PANELS = features_5m.FEATURE_NAMES
EXT_V2_PANELS = (
    "btc_beta_20d", "btc_beta_60d", "btc_corr_20d", "btc_corr_60d",
    "rel_btc_20d", "volume_concentration_5m_daily_v3",
    "volume_return_corr_5m_daily_v3", "log_market_cap_rank",
)
EXTERNAL_PANELS = tuple(EXTERNAL_DAILY_FIELDS)


def _clean_panel(frame: pd.DataFrame, dates: pd.DatetimeIndex,
                 symbols: pd.Index) -> pd.DataFrame:
    """Align to the daily grid, coerce to float64 and map non-finite to NaN."""
    values = frame.reindex(index=dates, columns=symbols).astype("float64")
    return values.where(np.isfinite(values.to_numpy()))


def _read_external(name: str, source: Path, start, end) -> pd.DataFrame:
    path = Path(source) / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"external daily panel is missing: {path}")
    raw = pd.read_parquet(path)
    if not isinstance(raw.index, pd.DatetimeIndex):
        raise ValueError(f"{path} must be indexed by date")
    index = raw.index.tz_convert("UTC").tz_localize(None) if raw.index.tz is not None else raw.index
    index = pd.DatetimeIndex(index.normalize())
    if index.has_duplicates:
        raise ValueError(f"{path} contains duplicate dates")
    values = raw.copy()
    values.index = index
    values.columns = values.columns.astype(str)
    values = values.sort_index().loc[pd.Timestamp(start):pd.Timestamp(end)]
    return values.astype("float64")


def external_panel(name: str, dates, symbols, start=HISTORY_START,
                   end=SEALED_END, source=EXTERNAL_SOURCE) -> pd.DataFrame:
    values = _read_external(name, source, start, end)
    return _clean_panel(values, pd.DatetimeIndex(dates), pd.Index(symbols))


def _excluded_by_symbol() -> dict[str, set[pd.Timestamp]]:
    excluded: dict[str, set[pd.Timestamp]] = {}
    for symbol, day in features_5m.excluded_days(EXCLUSIONS):
        excluded.setdefault(symbol, set()).add(pd.Timestamp(day).normalize())
    return excluded


def _clean_bars(bars: pd.DataFrame, excluded, start, end) -> pd.DataFrame:
    """Keep only complete closed-UTC-day bar sets that pass every check."""
    if bars.empty:
        return bars
    frame = bars.copy()
    opens = pd.to_datetime(frame["date"])
    days = opens.dt.normalize()
    keep = days.between(pd.Timestamp(start), pd.Timestamp(end))
    frame = frame.loc[keep].copy()
    if frame.empty:
        return frame.reset_index(drop=True)
    opens = pd.to_datetime(frame["date"])
    days = opens.dt.normalize()
    closes = pd.to_datetime(frame["close_time"])
    quote = frame["quote_volume"].astype("float64")
    taker = frame["taker_buy_quote_volume"].astype("float64")
    share_ok = (np.isfinite(taker) & np.isfinite(quote) & (quote > 0)
                & taker.between(0, quote))
    quality = pd.DataFrame({
        "count": days.groupby(days).size().ne(288),
        "duplicate": opens.duplicated(keep=False).groupby(days).any(),
        "grid": opens.ne(opens.dt.floor("5min")).groupby(days).any(),
        "closing_time": closes.ne(opens + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1))
        .groupby(days).any(),
        "invalid_share": (~share_ok).groupby(days).any(),
    })
    quality["source_exclusion"] = quality.index.isin(set(excluded or ()))
    clean_days = quality.index[~quality.any(axis=1)]
    return frame.loc[days.isin(clean_days)].sort_values("date").reset_index(drop=True)


def build_ext_v1(dates, symbols, start=HISTORY_START, end=SEALED_END,
                 workers: int = 4) -> dict[str, pd.DataFrame]:
    dates = pd.DatetimeIndex(dates)
    symbols = list(symbols)
    excluded = _excluded_by_symbol()

    def one(symbol: str):
        bars = features_5m.load_bars(BARS_ROOT, symbol, start=start, end=end)
        clean = _clean_bars(bars, excluded.get(symbol, ()), start, end)
        if clean.empty:
            return symbol, None
        values = features_5m.day_features(clean).reindex(dates)
        return symbol, values

    panels = {name: {} for name in EXT_V1_PANELS}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for symbol, values in pool.map(one, symbols):
            if values is None:
                continue
            for name in EXT_V1_PANELS:
                panels[name][symbol] = values[name]
    return {name: pd.DataFrame(columns).reindex(index=dates, columns=symbols).astype("float64")
            .pipe(lambda f: f.where(np.isfinite(f.to_numpy())))
            for name, columns in panels.items()}


def build_ext_v2(dates, symbols, start=HISTORY_START, end=SEALED_END,
                 base=DATA) -> dict[str, pd.DataFrame]:
    dates = pd.DatetimeIndex(dates)
    symbols = pd.Index(symbols)
    provider = DataProvider(base, as_of=pd.Timestamp(end))
    close = provider.get_single_data("close", start=start, end=end)
    returns = close.pct_change(fill_method=None)
    if "BTCUSDT" not in returns.columns:
        raise ValueError("BTCUSDT is required for cross-asset features")
    btc = returns["BTCUSDT"]
    out: dict[str, pd.DataFrame] = {}
    for window in (20, 60):
        minimum = int(window * 0.75)
        mean_btc = btc.rolling(window, min_periods=minimum).mean()
        mean_i = returns.rolling(window, min_periods=minimum).mean()
        joint = returns.mul(btc, axis=0).rolling(window, min_periods=minimum).mean()
        covariance = joint.sub(mean_i.mul(mean_btc, axis=0))
        variance_btc = (btc * btc).rolling(window, min_periods=minimum).mean() - mean_btc ** 2
        beta = covariance.div(variance_btc.where(variance_btc > 0), axis=0)
        std_i = returns.rolling(window, min_periods=minimum).std()
        std_btc = btc.rolling(window, min_periods=minimum).std()
        denominator = std_i.mul(std_btc, axis=0)
        corr = covariance.div(denominator.where(denominator > 0), axis=0)
        out[f"btc_beta_{window}d"] = beta
        out[f"btc_corr_{window}d"] = corr.clip(-1.0, 1.0)
    log_close = np.log(close.where(close > 0))
    out["rel_btc_20d"] = log_close.diff(20).sub(log_close["BTCUSDT"].diff(20), axis=0)
    raw = provider._store.read("research_panel_daily")
    raw = raw[["date", "binance_symbol", "market_cap_rank"]].copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw = raw.loc[raw["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    raw["market_cap_rank"] = pd.to_numeric(raw["market_cap_rank"], errors="coerce")
    raw = raw.drop_duplicates(["date", "binance_symbol"], keep="last")
    rank = raw.pivot(index="date", columns="binance_symbol", values="market_cap_rank")
    rank = rank.reindex(index=close.index, columns=close.columns)
    out["log_market_cap_rank"] = np.log(rank.where(rank > 0))
    panels = {name: _clean_panel(out[name], dates, symbols) for name in
              ("btc_beta_20d", "btc_beta_60d", "btc_corr_20d", "btc_corr_60d",
               "rel_btc_20d", "log_market_cap_rank")}
    intraday = DataProvider(base, as_of=pd.Timestamp(end), intraday_dir=INTRADAY_ROOT)
    for name in ("volume_concentration_5m_daily_v3", "volume_return_corr_5m_daily_v3"):
        panel = intraday.get_single_data(name, start=start, end=end)
        panels[name] = _clean_panel(panel, dates, symbols)
    return panels


def build_panels(dates, symbols, start=HISTORY_START, end=SEALED_END,
                 source=EXTERNAL_SOURCE, workers: int = 4) -> dict[str, pd.DataFrame]:
    dates = pd.DatetimeIndex(dates)
    symbols = list(symbols)
    panels: dict[str, pd.DataFrame] = {}
    panels.update(build_ext_v1(dates, symbols, start=start, end=end, workers=workers))
    panels.update(build_ext_v2(dates, symbols, start=start, end=end))
    for name in EXTERNAL_PANELS:
        panels[name] = external_panel(name, dates, symbols, start=start, end=end, source=source)
    return panels


def build_snapshot(out, *, base=DATA, sealed_end=SEALED_END, start=HISTORY_START,
                   source=EXTERNAL_SOURCE, workers: int = 4, overwrite: bool = False) -> dict:
    out = Path(out)
    provider = DataProvider(base, as_of=pd.Timestamp(sealed_end))
    opens = provider.get_single_data("open", start=start, end=sealed_end)
    dates, symbols = opens.index, list(opens.columns)
    panels = build_panels(dates, symbols, start=start, end=sealed_end, source=source,
                          workers=workers)
    report = write_snapshot_ext(Path(base), out, panels, overwrite=overwrite,
                                sealed_end=sealed_end)
    manifest = {
        **report,
        "sealed_end": pd.Timestamp(sealed_end).date().isoformat(),
        "history_start": pd.Timestamp(start).date().isoformat(),
        "external_source": str(Path(source).relative_to(ROOT)),
        "panel_groups": {
            "ext_v1": list(EXT_V1_PANELS),
            "ext_v2": list(EXT_V2_PANELS),
            "external": list(EXTERNAL_PANELS),
        },
        "shape": {"dates": len(dates), "symbols": len(symbols)},
        "coverage": {
            name: {
                "non_null_cells": int(np.isfinite(panel.to_numpy()).sum()),
                "cells": int(panel.size),
                "first_valid": panel.index[np.isfinite(panel.to_numpy()).any(axis=1)][0].date().isoformat()
                if np.isfinite(panel.to_numpy()).any() else None,
            }
            for name, panel in panels.items()
        },
    }
    import json
    out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
