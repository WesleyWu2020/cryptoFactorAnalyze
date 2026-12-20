"""Build daily external terminal fields on the CMC100 universe.

Sources (read only):
  Binance USD-M metrics 5m / premium index 5m (old cmc50 dirs + cmc100 p0 backfill)
  Binance spot 5m (old cmc50 dir; only part of the expanded universe has spot)
  Bybit daily kline / funding / native 5m open interest
    (old bybit_cmc50 dirs + data/bybit_cmc100_backfill)

Base daily fields come from data/crypto_quant_cmc100_research.h5.

Output: data/external_daily_cmc100/<field>.parquet (wide date x symbol panels)
        data/external_daily_cmc100/_manifest.json

Each field value for UTC day t uses only observations inside day t (and, for
day-over-day changes, earlier days). Nothing after the day boundary is used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
H5 = DATA / "crypto_quant_cmc100_research.h5"
OUTPUT = DATA / "external_daily_cmc100"
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-12-17")
MIN_BARS = 144            # at least half of the 288 five-minute slots
MIN_FUNDING_EVENTS = 1
REPAIR_ROOT: Path | None = None
BYBIT_ALIASES: dict[str, str] = {}
BYBIT_PRICE_MULTIPLIERS: dict[str, float] = {}

FIELDS: dict[str, dict[str, str]] = {
    # Binance USD-M derivatives (metrics 5m)
    "oi_chg_1d": {"family": "binance_derivatives", "desc": "Binance OI day last / previous UTC day last - 1"},
    "oi_chg_intraday_1d": {"family": "binance_derivatives", "desc": "Binance OI day last / day first - 1"},
    "oi_value_to_quote_volume_1d": {"family": "binance_derivatives", "desc": "Binance OI value last / Binance perp quote volume"},
    "taker_lsr_mean_1d": {"family": "binance_derivatives", "desc": "Mean intraday taker long-short ratio"},
    "top_sum_lsr_mean_1d": {"family": "binance_derivatives", "desc": "Mean intraday top-trader sum long-short ratio"},
    "count_lsr_mean_1d": {"family": "binance_derivatives", "desc": "Mean intraday global account long-short ratio"},
    "top_minus_retail_lsr_1d": {"family": "binance_derivatives", "desc": "top_sum_lsr_mean - count_lsr_mean"},
    "premium_mean_1d": {"family": "binance_derivatives", "desc": "Mean Binance perp premium index close (non-zero bars)"},
    "premium_std_1d": {"family": "binance_derivatives", "desc": "Std of Binance perp premium index close (non-zero bars)"},
    "premium_positive_share_1d": {"family": "binance_derivatives", "desc": "Share of valid 5m bars with premium > 0"},
    # Bybit funding
    "bybit_funding_mean_1d": {"family": "bybit_funding", "desc": "Mean Bybit funding rate over UTC day settlements"},
    "bybit_funding_last_1d": {"family": "bybit_funding", "desc": "Last Bybit funding rate of UTC day"},
    "funding_spread_1d": {"family": "bybit_funding", "desc": "bybit_funding_mean - Binance daily mean funding"},
    # Bybit OI (native 5m)
    "bybit_oi_chg_1d": {"family": "bybit_positioning", "desc": "Bybit OI day last / previous UTC day last - 1"},
    "bybit_oi_chg_intraday_1d": {"family": "bybit_positioning", "desc": "Bybit OI day last / day first - 1"},
    "bybit_oi_range_1d": {"family": "bybit_positioning", "desc": "(max - min) / mean of Bybit 5m OI within UTC day"},
    "bybit_oi_to_turnover_1d": {"family": "bybit_positioning", "desc": "Bybit OI last * Bybit close / Bybit turnover"},
    "bybit_oi_share_1d": {"family": "bybit_positioning", "desc": "Bybit OI notional / (Bybit + Binance OI value)"},
    # Cross-venue / spot
    "bybit_volume_share_1d": {"family": "cross_venue", "desc": "Bybit turnover / (Bybit turnover + Binance perp quote volume)"},
    "bybit_price_gap_1d": {"family": "cross_venue", "desc": "Bybit daily close / Binance perp close - 1"},
    "spot_perp_volume_ratio_1d": {"family": "cross_venue", "desc": "Binance spot quote volume / Binance perp quote volume"},
    "spot_taker_quote_ratio_1d": {"family": "cross_venue", "desc": "Binance spot taker buy quote / spot quote volume"},
    "spot_perp_basis_1d": {"family": "cross_venue", "desc": "Binance spot close / Binance perp close - 1"},
}


def _month_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.glob("*.parquet") if path.is_file())


def _repair_files(source: str, symbol: str) -> list[Path]:
    if REPAIR_ROOT is None:
        return []
    return _month_files(REPAIR_ROOT / source / symbol)


def _bybit_backfill_symbol(symbol: str) -> str:
    return BYBIT_ALIASES.get(symbol, symbol)


def _dates(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, unit="ms", utc=True).dt.tz_localize(None).dt.normalize()


def _filter_cutoff(frame: pd.DataFrame, cutoff: pd.Timestamp | None) -> pd.DataFrame:
    frame = frame.loc[(frame["date"] >= START) & (frame["date"] <= END)]
    if cutoff is not None:
        frame = frame.loc[frame["date"] <= cutoff]
    return frame


def _empty(dates, symbols, name: str) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=dates, columns=symbols, dtype="float64")


def _assemble(series_by_symbol: dict[str, pd.Series], dates, symbols) -> pd.DataFrame:
    if not series_by_symbol:
        return _empty(dates, symbols, "")
    frame = pd.DataFrame(series_by_symbol)
    return frame.reindex(index=dates, columns=symbols).astype("float64")


def _concat_frames(paths: list[Path], columns: list[str]) -> pd.DataFrame | None:
    frames = []
    for path in paths:
        try:
            frames.append(pd.read_parquet(path, columns=columns))
        except Exception:
            continue
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def load_base(symbols, dates) -> dict[str, pd.DataFrame]:
    from factor_common.data_provider import DataProvider

    provider = DataProvider(str(H5), as_of=str(END.date()))
    out = {}
    for field in ("close", "quote_volume", "funding"):
        frame = provider.get_single_data(field, start=START, end=END)
        out[field] = frame.reindex(index=dates, columns=symbols).astype("float64")
    return out


# ---------------------------------------------------------------------------
# Source builders
# ---------------------------------------------------------------------------
def build_metrics(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    old_root = DATA / "crypto_quant_metrics_cmc50" / "panel"
    new_root = DATA / "cmc100_p0_backfill" / "binance" / "metrics_5m"
    keys = ("oi", "oi_value", "top_sum_lsr", "count_lsr", "taker_lsr")
    per_day: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        chunks = []
        old_path = old_root / f"{symbol}.parquet"
        if old_path.is_file():
            chunks.append(pd.read_parquet(old_path, columns=["ts", *keys]))
        new_dir = new_root / symbol
        if new_dir.is_dir():
            new_chunk = _concat_frames(_month_files(new_dir), ["ts", *keys])
            if new_chunk is not None:
                chunks.append(new_chunk)
        recovered = _concat_frames(_repair_files("metrics", symbol), ["ts", *keys])
        if recovered is not None:
            chunks.insert(0, recovered)
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = _dates(frame["ts"])
        frame = frame.dropna(subset=["ts"]).drop_duplicates(["date", "ts"], keep="last").sort_values("ts")
        frame = _filter_cutoff(frame, cutoff)
        if frame.empty:
            continue
        grouped = frame.groupby("date")
        counts = grouped.size()
        valid_days = counts[counts >= MIN_BARS].index
        if len(valid_days) == 0:
            continue
        frame = frame[frame["date"].isin(valid_days)]
        grouped = frame.groupby("date")
        per_day[symbol] = pd.DataFrame({
            "oi_first": grouped["oi"].first(),
            "oi_last": grouped["oi"].last(),
            "oi_value_last": grouped["oi_value"].last(),
            "top_sum_lsr_mean": grouped["top_sum_lsr"].mean(),
            "count_lsr_mean": grouped["count_lsr"].mean(),
            "taker_lsr_mean": grouped["taker_lsr"].mean(),
        })

    def collect(column: str) -> dict[str, pd.Series]:
        return {symbol: day[column] for symbol, day in per_day.items()}

    def pct_change(column: str) -> dict[str, pd.Series]:
        out = {}
        for symbol, day in per_day.items():
            series = day[column].sort_index()
            full = series.reindex(dates)
            prev = full.shift(1)
            out[symbol] = full / prev - 1.0
        return out

    def intraday(column: str) -> dict[str, pd.Series]:
        return {s: d[column] for s, d in per_day.items()}

    return {
        "oi_chg_1d": _assemble(pct_change("oi_last"), dates, symbols),
        "oi_chg_intraday_1d": _assemble(
            {s: d["oi_last"] / d["oi_first"] - 1.0 for s, d in per_day.items()}, dates, symbols),
        "taker_lsr_mean_1d": _assemble(collect("taker_lsr_mean"), dates, symbols),
        "top_sum_lsr_mean_1d": _assemble(collect("top_sum_lsr_mean"), dates, symbols),
        "count_lsr_mean_1d": _assemble(collect("count_lsr_mean"), dates, symbols),
        "top_minus_retail_lsr_1d": _assemble(
            {s: d["top_sum_lsr_mean"] - d["count_lsr_mean"] for s, d in per_day.items()}, dates, symbols),
        "_oi_last": _assemble(collect("oi_last"), dates, symbols),
        "_oi_value_last": _assemble(collect("oi_value_last"), dates, symbols),
    }


def build_premium(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    old_root = DATA / "crypto_quant_premium_5m_cmc50" / "klines"
    new_root = DATA / "cmc100_p0_backfill" / "binance" / "premium_5m"
    values = {name: {} for name in ("premium_mean_1d", "premium_std_1d", "premium_positive_share_1d")}
    for symbol in symbols:
        chunks = []
        old_dir = old_root / symbol
        if old_dir.is_dir():
            chunk = _concat_frames(_month_files(old_dir), ["open_time_ms", "close"])
            if chunk is not None:
                chunk = chunk.rename(columns={"open_time_ms": "ts"})
                chunks.append(chunk)
        new_dir = new_root / symbol
        if new_dir.is_dir():
            chunk = _concat_frames(_month_files(new_dir), ["ts", "close"])
            if chunk is not None:
                chunks.append(chunk)
        recovered = _concat_frames(_repair_files("premium", symbol), ["ts", "close"])
        if recovered is not None:
            chunks.insert(0, recovered)
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = _dates(frame["ts"])
        frame = frame.dropna(subset=["ts"]).drop_duplicates(["date", "ts"], keep="last")
        frame = _filter_cutoff(frame, cutoff)
        if frame.empty:
            continue
        # Exact-zero close rows are placeholder bars; negative premium is valid.
        frame = frame.assign(close=pd.to_numeric(frame["close"], errors="coerce"))
        frame.loc[frame["close"] == 0, "close"] = np.nan
        valid = frame.dropna(subset=["close"])
        counts = valid.groupby("date")["close"].size()
        valid_days = counts[counts >= MIN_BARS].index
        valid = valid[valid["date"].isin(valid_days)]
        if valid.empty:
            continue
        grouped = valid.groupby("date")["close"]
        values["premium_mean_1d"][symbol] = grouped.mean()
        values["premium_std_1d"][symbol] = grouped.std()
        values["premium_positive_share_1d"][symbol] = valid.assign(
            positive=valid["close"] > 0).groupby("date")["positive"].mean()
    return {name: _assemble(by_symbol, dates, symbols) for name, by_symbol in values.items()}


def build_spot(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    root = DATA / "crypto_quant_spot_5m_cmc50" / "klines"
    sums = {"quote_volume": {}, "taker_buy_quote": {}, "close_last": {}}
    for symbol in symbols:
        directory = root / symbol
        frame = _concat_frames(_repair_files("spot", symbol) + _month_files(directory),
                               ["open_time_ms", "close", "quote_volume", "taker_buy_quote"])
        if frame is None:
            continue
        frame["date"] = _dates(frame["open_time_ms"])
        frame = frame.dropna(subset=["open_time_ms"]).drop_duplicates(["date", "open_time_ms"], keep="last").sort_values("open_time_ms")
        frame = _filter_cutoff(frame, cutoff)
        if frame.empty:
            continue
        frame = frame.assign(close=pd.to_numeric(frame["close"], errors="coerce"))
        frame.loc[frame["close"] <= 0, ["close", "quote_volume", "taker_buy_quote"]] = np.nan
        counts = frame.groupby("date")["close"].count()
        valid_days = counts[counts >= MIN_BARS].index
        frame = frame[frame["date"].isin(valid_days)]
        if frame.empty:
            continue
        grouped = frame.groupby("date")
        sums["quote_volume"][symbol] = grouped["quote_volume"].sum(min_count=1)
        sums["taker_buy_quote"][symbol] = grouped["taker_buy_quote"].sum(min_count=1)
        sums["close_last"][symbol] = grouped["close"].last()
    return {name: _assemble(by_symbol, dates, symbols) for name, by_symbol in sums.items()}


def build_bybit_kline(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    old_root = DATA / "bybit_cmc50" / "kline_d"
    new_root = DATA / "bybit_cmc100_backfill" / "kline_d"
    out = {name: {} for name in ("turnover", "close", "high", "low")}
    for symbol in symbols:
        multiplier = BYBIT_PRICE_MULTIPLIERS.get(symbol, 1)
        chunks = []
        old_path = old_root / f"{symbol}.parquet"
        if old_path.is_file():
            chunks.append(pd.read_parquet(old_path, columns=["ts", "high", "low", "close", "turnover"])
                          .assign(_priority=0))
        new_files = sorted((new_root / _bybit_backfill_symbol(symbol)).rglob("history.parquet")) if (new_root / _bybit_backfill_symbol(symbol)).is_dir() else []
        for path in new_files:
            chunks.append(pd.read_parquet(path, columns=["ts", "high", "low", "close", "turnover"])
                          .assign(_priority=1))
        recovered = _concat_frames(_repair_files("kline_d", symbol), ["ts", "high", "low", "close", "turnover"])
        if recovered is not None:
            chunks.append(recovered.assign(_priority=-1))
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = _dates(frame["ts"])
        frame = frame.dropna(subset=["ts"]).sort_values(["_priority", "ts"])
        frame = frame.drop_duplicates("date", keep="last")
        frame = _filter_cutoff(frame, cutoff)
        if frame.empty:
            continue
        frame = frame.set_index("date")
        for column in ("turnover", "close", "high", "low"):
            series = pd.to_numeric(frame[column], errors="coerce").reindex(dates)
            out[column][symbol] = series if column == "turnover" else series / multiplier
    return {name: _assemble(series, dates, symbols) for name, series in out.items()}


def build_bybit_funding(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    old_root = DATA / "bybit_cmc50" / "funding"
    new_root = DATA / "bybit_cmc100_backfill" / "funding"
    mean_by_symbol, last_by_symbol = {}, {}
    for symbol in symbols:
        chunks = []
        old_path = old_root / f"{symbol}.parquet"
        if old_path.is_file():
            chunks.append(pd.read_parquet(old_path, columns=["ts", "funding_rate"]).assign(_priority=0))
        new_files = sorted((new_root / _bybit_backfill_symbol(symbol)).rglob("history.parquet")) if (new_root / _bybit_backfill_symbol(symbol)).is_dir() else []
        for path in new_files:
            chunks.append(pd.read_parquet(path, columns=["ts", "funding_rate"]).assign(_priority=1))
        recovered = _concat_frames(_repair_files("funding", symbol), ["ts", "funding_rate"])
        if recovered is not None:
            chunks.append(recovered.assign(_priority=-1))
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = _dates(frame["ts"])
        frame = frame.dropna(subset=["ts"]).sort_values(["_priority", "ts"])
        frame = frame.drop_duplicates("ts", keep="last").sort_values("ts")
        # keep one settlement per UTC day for daily mean; multiple events are averaged
        frame = _filter_cutoff(frame, cutoff)
        if frame.empty:
            continue
        grouped = frame.groupby("date")["funding_rate"]
        mean_by_symbol[symbol] = grouped.mean()
        last_by_symbol[symbol] = grouped.last()
    return {
        "bybit_funding_mean_1d": _assemble(mean_by_symbol, dates, symbols),
        "bybit_funding_last_1d": _assemble(last_by_symbol, dates, symbols),
    }


def build_bybit_oi(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    old_root = DATA / "bybit_cmc50_oi5m_full"
    new_root = DATA / "bybit_cmc100_backfill" / "oi_5m"
    last_by_symbol, first_by_symbol = {}, {}
    contract_by_symbol = {}
    mean_by_symbol, min_by_symbol, max_by_symbol = {}, {}, {}
    for symbol in symbols:
        old_files = sorted((old_root / symbol).rglob("*.parquet")) if (old_root / symbol).is_dir() else []
        new_files = sorted((new_root / _bybit_backfill_symbol(symbol)).rglob("*.parquet")) if (new_root / _bybit_backfill_symbol(symbol)).is_dir() else []
        repair_files = _repair_files("oi_5m", symbol)
        if not old_files and not new_files and not repair_files:
            continue
        chunks = []
        for path in repair_files:
            chunks.append(pd.read_parquet(path, columns=["ts", "oi", "contract_id"]).assign(_priority=-1))
        for path in old_files:
            try:
                chunks.append(pd.read_parquet(path, columns=["ts", "oi"]).assign(_priority=0, contract_id=int(path.parent.name)))
            except Exception:
                continue
        for path in new_files:
            try:
                chunks.append(pd.read_parquet(path, columns=["ts", "oi"]).assign(_priority=1, contract_id=int(path.parent.name)))
            except Exception:
                continue
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = _dates(frame["ts"])
        frame = frame.dropna(subset=["ts", "oi"]).sort_values(["_priority", "ts"])
        frame = frame.drop_duplicates("ts", keep="last").sort_values("ts")
        frame = _filter_cutoff(frame, cutoff)
        if frame.empty:
            continue
        counts = frame.groupby("date")["oi"].size()
        valid_days = counts[counts >= MIN_BARS].index
        if REPAIR_ROOT is not None:
            one_contract = frame.groupby("date")["contract_id"].nunique().eq(1)
            valid_days = valid_days.intersection(one_contract[one_contract].index)
        frame = frame[frame["date"].isin(valid_days)]
        if frame.empty:
            continue
        grouped = frame.groupby("date")["oi"]
        contract_by_symbol[symbol] = frame.groupby("date")["contract_id"].last()
        units = BYBIT_PRICE_MULTIPLIERS.get(symbol, 1)
        last_by_symbol[symbol] = grouped.last() * units
        first_by_symbol[symbol] = grouped.first() * units
        mean_by_symbol[symbol] = grouped.mean() * units
        min_by_symbol[symbol] = grouped.min() * units
        max_by_symbol[symbol] = grouped.max() * units

    def change(by_symbol, op):
        out = {}
        for symbol, series in by_symbol.items():
            full = series.reindex(dates)
            if op == "pct":
                change = full / full.shift(1) - 1.0
                if REPAIR_ROOT is not None:
                    contracts = contract_by_symbol[symbol].reindex(dates)
                    change = change.where(contracts.eq(contracts.shift(1)))
                out[symbol] = change
            elif op == "intraday":
                first = first_by_symbol[symbol].reindex(dates)
                out[symbol] = full / first - 1.0
            elif op == "range":
                lo = min_by_symbol[symbol].reindex(dates)
                hi = max_by_symbol[symbol].reindex(dates)
                out[symbol] = (hi - lo) / mean_by_symbol[symbol].reindex(dates)
        return out

    return {
        "bybit_oi_chg_1d": _assemble(change(last_by_symbol, "pct"), dates, symbols),
        "bybit_oi_chg_intraday_1d": _assemble(change(last_by_symbol, "intraday"), dates, symbols),
        "bybit_oi_range_1d": _assemble(change(last_by_symbol, "range"), dates, symbols),
        "_bybit_oi_last": _assemble(last_by_symbol, dates, symbols),
    }


def build_fields(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    base = load_base(symbols, dates)
    if cutoff is not None:
        base = {k: v.loc[:cutoff] for k, v in base.items()}
        base = {k: v.reindex(index=dates) for k, v in base.items()}
    metrics = build_metrics(symbols, dates, cutoff)
    premium = build_premium(symbols, dates, cutoff)
    spot = build_spot(symbols, dates, cutoff)
    bybit_kline = build_bybit_kline(symbols, dates, cutoff)
    bybit_funding = build_bybit_funding(symbols, dates, cutoff)
    bybit_oi = build_bybit_oi(symbols, dates, cutoff)

    close_bin = base["close"].where(base["close"] > 0)
    qv_bin = base["quote_volume"].where(base["quote_volume"] > 0)
    funding_bin = base["funding"]

    bybit_close = bybit_kline["close"].where(bybit_kline["close"] > 0)
    bybit_turnover = bybit_kline["turnover"].where(bybit_kline["turnover"] >= 0)
    bybit_notional = bybit_oi["_bybit_oi_last"] * bybit_close

    out: dict[str, pd.DataFrame] = {}
    for name in ("oi_chg_1d", "oi_chg_intraday_1d", "taker_lsr_mean_1d",
                 "top_sum_lsr_mean_1d", "count_lsr_mean_1d", "top_minus_retail_lsr_1d"):
        out[name] = metrics[name]
    for name in ("premium_mean_1d", "premium_std_1d", "premium_positive_share_1d"):
        out[name] = premium[name]
    out["oi_value_to_quote_volume_1d"] = metrics["_oi_value_last"] / qv_bin
    out["bybit_funding_mean_1d"] = bybit_funding["bybit_funding_mean_1d"]
    out["bybit_funding_last_1d"] = bybit_funding["bybit_funding_last_1d"]
    out["funding_spread_1d"] = bybit_funding["bybit_funding_mean_1d"] - funding_bin
    out["bybit_oi_chg_1d"] = bybit_oi["bybit_oi_chg_1d"]
    out["bybit_oi_chg_intraday_1d"] = bybit_oi["bybit_oi_chg_intraday_1d"]
    out["bybit_oi_range_1d"] = bybit_oi["bybit_oi_range_1d"]
    out["bybit_oi_to_turnover_1d"] = bybit_notional / bybit_turnover
    out["bybit_oi_share_1d"] = bybit_notional / (bybit_notional + metrics["_oi_value_last"])
    out["bybit_volume_share_1d"] = bybit_turnover / (bybit_turnover + qv_bin)
    out["bybit_price_gap_1d"] = bybit_close / close_bin - 1.0
    out["spot_perp_volume_ratio_1d"] = spot["quote_volume"] / qv_bin
    out["spot_taker_quote_ratio_1d"] = spot["taker_buy_quote"] / spot["quote_volume"]
    out["spot_perp_basis_1d"] = spot["close_last"] / close_bin - 1.0
    return {name: out[name].reindex(index=dates, columns=symbols).astype("float64") for name in FIELDS}


def universe_mask(dates, symbols) -> pd.DataFrame:
    from factor_common.data_provider import DataProvider

    provider = DataProvider(str(H5), as_of=str(END.date()))
    universe = provider.get_universe(start=START, end=END)
    return universe.reindex(index=dates, columns=symbols).fillna(False).astype(bool)


def coverage_report(fields: dict[str, pd.DataFrame], mask: pd.DataFrame) -> dict:
    stages = {
        "train": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")),
        "validation": (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")),
        "test": (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-30")),
    }
    report = {}
    for name, frame in fields.items():
        report[name] = {}
        for stage, (start, end) in stages.items():
            member = mask.loc[start:end]
            values = frame.loc[start:end]
            valid = values.notna() & member
            total = int(member.to_numpy().sum())
            report[name][stage] = {
                "cell_coverage": round(float(valid.to_numpy().sum() / total), 4) if total else 0.0,
                "mean_daily_available": round(float(valid.sum(axis=1).mean()), 2),
                "days_ge20": int((valid.sum(axis=1) >= 20).sum()),
                "days": int(len(member)),
            }
    return report


def causality_check(symbols, dates, fields_full) -> dict:
    result = {"cutoff": "2024-12-31", "fields": {}}
    cutoff = pd.Timestamp("2024-12-31")
    truncated = build_fields(symbols, dates, cutoff=cutoff)
    for name in FIELDS:
        a = fields_full[name].loc[:cutoff]
        b = truncated[name].loc[:cutoff]
        same_nan = bool((a.isna() == b.isna()).all().all())
        diff = (a - b).abs()
        max_diff = float(np.nanmax(diff.to_numpy())) if diff.notna().any().any() else 0.0
        result["fields"][name] = {
            "same_nan_mask": same_nan,
            "max_abs_diff": max_diff,
            "passed": same_nan and (not np.isfinite(max_diff) or max_diff <= 1e-12),
        }
    if REPAIR_ROOT is not None:
        from Genetic_Algorithm.daily_intraday.operators import rolling_mean_available

        result["rolling"] = {}
        for name in FIELDS:
            for window in (10, 20, 40):
                full = rolling_mean_available(fields_full[name], window).loc[:cutoff]
                clipped = rolling_mean_available(truncated[name].loc[:cutoff], window)
                same_nan = full.isna().equals(clipped.isna())
                diff = (full - clipped).abs().max().max()
                max_diff = float(diff) if pd.notna(diff) else 0.0
                result["rolling"][f"{name}:{window}"] = {
                    "passed": same_nan and max_diff <= 1e-12,
                    "same_nan_mask": same_nan,
                    "max_abs_diff": max_diff,
                }
    return result


def main() -> int:
    global START, REPAIR_ROOT, BYBIT_ALIASES, BYBIT_PRICE_MULTIPLIERS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cutoff", type=str, default=None, help="limit raw rows to UTC dates <= cutoff")
    parser.add_argument("--skip-causality", action="store_true")
    parser.add_argument("--repair-root", type=Path)
    parser.add_argument("--start", type=pd.Timestamp, default=START)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "outputs" / "cmc100_external_daily")
    args = parser.parse_args()
    START = args.start
    REPAIR_ROOT = args.repair_root
    if REPAIR_ROOT is not None:
        alias = pd.read_csv(ROOT / "outputs/bybit_cmc100_backfill/mapping_price_evidence.csv")
        BYBIT_ALIASES = alias.set_index("binance_symbol").bybit_symbol.to_dict()
        BYBIT_PRICE_MULTIPLIERS = alias.set_index("binance_symbol").bybit_price_multiplier.to_dict()


    from factor_common.data_provider import DataProvider

    started = time.time()
    provider = DataProvider(str(H5))
    symbols = list(provider.symbols)
    dates = pd.date_range(START, END, freq="D", name="date")
    cutoff = pd.Timestamp(args.cutoff) if args.cutoff else None
    print(f"axes: {len(dates)} dates x {len(symbols)} symbols", flush=True)
    fields = build_fields(symbols, dates, cutoff=cutoff)
    print(f"built {len(fields)} fields in {time.time() - started:.1f}s", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in fields.items():
        frame.to_parquet(args.output / f"{name}.parquet")

    mask = universe_mask(dates, symbols)
    coverage = coverage_report(fields, mask)
    causality = None
    if not args.skip_causality:
        causality = causality_check(symbols, dates, fields)
        print("causality:", sum(1 for v in causality["fields"].values() if v["passed"]), "/", len(fields), flush=True)

    manifest = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "h5": str(H5.relative_to(ROOT)),
        "range": [str(START.date()), str(END.date())],
        "symbols": len(symbols),
        "min_bars_per_day": MIN_BARS,
        "repair_root": str(REPAIR_ROOT) if REPAIR_ROOT else None,
        "fields": FIELDS,
        "coverage": coverage,
        "causality": causality,
    }
    (args.output / "_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# CMC100 外部日频字段构造",
        "",
        f"- 区间: {START.date()} – {END.date()}; 标的数: {len(symbols)}; 字段数: {len(fields)}",
        f"- 5 分钟日内统计要求每日至少 {MIN_BARS} 根有效 bar；premium 的 0 值占位视为缺失。",
        "",
        "| field | family | train | validation | test | test avg/day | causality |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for name in FIELDS:
        cov = coverage[name]
        status = "-" if causality is None else ("pass" if causality["fields"][name]["passed"] else "FAIL")
        lines.append(
            f"| {name} | {FIELDS[name]['family']} | {cov['train']['cell_coverage']:.2f} | "
            f"{cov['validation']['cell_coverage']:.2f} | {cov['test']['cell_coverage']:.2f} | "
            f"{cov['test']['mean_daily_available']:.1f} | {status} |"
        )
    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved to {args.output} ({time.time() - started:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
