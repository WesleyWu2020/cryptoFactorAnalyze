"""Calendar-safe access to the CryptoQuant HDF5 store for factor research."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Iterable
import zlib

import numpy as np
import pandas as pd

from data.crypto_quant.panel import annotate_funding_prices
from data.crypto_quant.reader import (
    _require_hdf_query_columns,
    load_market_history,
    load_membership_history,
)
from data.crypto_quant.schemas import TABLE_SPECS
from data.crypto_quant.store import CryptoQuantStore


MARKET_FIELDS = tuple(
    column
    for column in TABLE_SPECS["klines_daily"].columns
    if column not in {"date", "symbol"}
)
QUALITY_FIELDS = (
    "has_complete_kline",
    "has_complete_funding",
    "has_placeholder_kline",
    "funding_coverage_status",
    "funding_invalid_price_count",
)
FUNDING_FIELDS = (
    "funding_time",
    "instrument",
    "funding_rate",
    "mark_price",
    "rate_type",
    "mark_price_valid",
)
# Daily funding-rate series sourced from research_panel_daily.funding_rate_mean
# (mean of the day's funding settlement events). Exposed as a regular
# get_single_data field named "funding" for daily factor modules.
FUNDING_DAILY_FIELDS = ("funding",)
MARKET_CAP_DAILY_FIELDS = ("market_cap_usd",)
INTRADAY_FIELDS = tuple(field for field in MARKET_FIELDS if field != "close_time")
INTRADAY_DAILY_FIELDS = ("dollar_volume_5m_daily", "turnover_5m_daily")
INTRADAY_PATH_VERSION = "closed_utc_288_v2"
INTRADAY_PATH_FIELDS = (
    "realized_vol_5m_daily", "downside_share_5m_daily",
    "path_efficiency_5m_daily", "volume_concentration_5m_daily",
    "flow_price_corr_5m_daily", "late_flow_shift_5m_daily",
    "return_autocorr_5m_daily", "large_volume_flow_5m_daily",
    "close_vwap_gap_5m_daily", "volume_return_corr_5m_daily",
    "late_variance_share_5m_daily", "lag_flow_return_corr_5m_daily",
)
INTRADAY_PATH_VERSION_V3 = "closed_utc_activity_v3"
# Explicit field names keep historical v2 formulas on their original semantics.
INTRADAY_PATH_FIELDS_V3 = tuple(f"{field}_v3" for field in INTRADAY_PATH_FIELDS)
INTRADAY_EVENT_VERSION = "closed_utc_event_response_v4"
INTRADAY_EVENT_FIELDS = ("event_pressure_5m_daily_v4", "event_response_5m_daily_v4")
INTRADAY_MOMENT_VERSION = "closed_utc_realized_moments_v5"
INTRADAY_MOMENT_FIELDS = ("bipower_variation_5m_daily_v5", "jump_variation_share_5m_daily_v5",
                          "realized_quarticity_5m_daily_v5")
INTRADAY_FLOW_LOCATION_VERSION = "closed_utc_flow_location_v6"
#: Price location of aggressive flow, not its level or its timing.
#:
#: ``flow_price_location_5m_daily_v6`` is the within-day difference between the
#: quote-weighted average execution price of taker-*buy* flow and that of
#: taker-*sell* flow, divided by the day's VWAP. Buyer-initiated and seller-initiated
#: quotes do not carry a separate base-volume split in the archive, so each side's
#: average price is proxied by weighting the bar VWAP by that side's quote volume.
#: Positive means aggressive buyers transacted at higher prices than aggressive
#: sellers within the same UTC day.
#:
#: ``flow_price_location_placebo_5m_daily_v6`` applies the same arithmetic to a
#: deterministic within-day permutation of the bar-level buy quotes. It keeps every
#: bar VWAP, the day's total buy and sell quote volume, and the number of bars, so
#: it is mechanically identical in distribution but carries no buy-price association.
#: Its seed is a function of the UTC day and the symbol only, so the placebo is
#: reproducible and does not depend on evaluation order.
INTRADAY_FLOW_LOCATION_FIELDS = ("flow_price_location_5m_daily_v6",
                                 "flow_price_location_placebo_5m_daily_v6")

#: Registered placebo design. The null keeps every bar VWAP, every bar's quote
#: (so the day's total quote volume), the day's total buy and sell quote volume and
#: the bar count; every bar satisfies ``0 <= buy_quote <= quote_volume``, so the
#: implied sell amount is never negative. It destroys only the association between
#: a bar's buy amount and that bar's own price.
#:
#: Algorithm: the observed per-bar buy/quote ratio is permuted across the day's
#: bars, the permuted ratios are scaled by each bar's quote, and the allocation is
#: fitted to the day's observed buy total by a capped proportional (water-filling)
#: repair. The repair only moves volume from a bar that would exceed its own quote
#: to bars with spare quote capacity, so it never breaks the day's totals and it is
#: not a post-hoc clip.
#:
#: Seed: ``numpy.random.default_rng([utc_day_number, crc32(symbol)])``; identical
#: inputs therefore give an identical placebo regardless of evaluation order.
#: Tolerance: relative 1e-12 on the day's buy total. A day whose allocation cannot
#: be fitted is written as NaN and counted in ``infeasible``; a day whose buy share
#: is constant across its bars cannot be re-paired at all, is written as NaN and
#: counted in ``ineffective``, so an empty null is never read as a passing one.
FLOW_LOCATION_PLACEBO = {
    "algorithm": "within-day permutation of the observed buy/quote ratio, reallocated "
                 "proportionally to permuted_ratio x bar_quote under a capped "
                 "proportional repair",
    "seed": "default_rng([utc_day_number, crc32(symbol)])",
    "tolerance": 1e-12,
    "preserves": ["bar VWAP", "bar quote", "day buy total", "day sell total",
                  "bar count", "0 <= buy_quote <= quote_volume"],
    "on_infeasible": "placebo is NaN for that coin-day and is recorded",
    "on_ineffective": "constant buy share cannot be re-paired: placebo is NaN for that "
                      "coin-day and is recorded",
}


def _safe_ratio(numerator, denominator):
    numerator = np.asarray(numerator, dtype="float64")
    denominator = np.asarray(denominator, dtype="float64")
    return np.divide(numerator, denominator,
                     out=np.full(np.broadcast(numerator, denominator).shape, np.nan),
                     where=np.asarray(denominator > 0, dtype=bool))


def _bounded_allocation(weights, capacity, total, *, tolerance=1e-12):
    """Split ``total`` over bins in proportion to ``weights`` without exceeding
    ``capacity``, moving overflow to bins that still have room.

    Bins are capped at their own capacity; the capped excess is re-offered to the
    bins that remain. When the positive weights cannot carry the whole total (a
    permuted ratio can land on a bar whose quote is already fully used), the
    remainder is spread over the spare capacity itself, so the allocation is always
    feasible whenever ``sum(capacity) >= total`` and always respects
    ``0 <= allocation <= capacity``.

    Returns ``(allocation, converged, stats)``; ``stats`` counts capped bars and
    whether the capacity fallback ran. No post-hoc clipping happens anywhere: every
    unit is placed by the procedure, so the day's total is preserved.
    """
    weights = np.clip(np.asarray(weights, dtype="float64"), 0.0, None)
    capacity = np.clip(np.asarray(capacity, dtype="float64"), 0.0, None)
    allocation = np.zeros_like(capacity)
    stats = {"capped_bars": 0, "fallback": False}
    remaining = float(total)
    tol = max(float(tolerance) * max(abs(remaining), 1.0), 0.0)
    if remaining <= tol:
        return allocation, True, stats
    if capacity.sum() < remaining - tol:
        return allocation, False, stats
    weights = weights.copy()
    for _ in range(capacity.size + 2):
        if remaining <= tol:
            return allocation, True, stats
        room = capacity - allocation
        free = room > tol
        if not free.any():
            return allocation, False, stats
        share = np.zeros_like(allocation)
        weight_total = float(weights[free].sum())
        if weight_total > 0:
            share[free] = remaining * weights[free] / weight_total
        else:
            share[free] = remaining * room[free] / float(room[free].sum())
            stats["fallback"] = True
        over = free & (share > room + tol)
        if not over.any():
            allocation = allocation + np.minimum(share, room)
            return allocation, True, stats
        allocation[over] += room[over]
        remaining -= float(room[over].sum())
        weights[over] = 0.0
        stats["capped_bars"] += int(over.sum())
    return allocation, False, stats


def _flow_location_arrays(quote, volume, buy, day_ids, symbol_code):
    """Per-coin-day flow-price location and its constrained placebo.

    ``quote``/``volume``/``buy`` are ``(days, bars)`` arrays in bar order;
    ``day_ids`` carries one UTC day number per row. Every row is computed from its
    own bars only -- nothing here may see another day's VWAP.
    """
    quote = np.asarray(quote, dtype="float64")
    volume = np.asarray(volume, dtype="float64")
    buy = np.asarray(buy, dtype="float64")
    days, bars = quote.shape

    # Each bar's VWAP is recomputed on this block. The day-validation loop in
    # ``_compute_intraday_paths`` rebinds its own one-day ``vwap`` per iteration;
    # reading that name here broadcast the file's *last* day onto every date, which
    # was the v6 look-ahead defect.
    vwap = _safe_ratio(quote, volume)
    vwap_safe = np.where(np.isfinite(vwap), vwap, 0.0)
    day_price = _safe_ratio(quote.sum(axis=1), volume.sum(axis=1))

    def side_price(side_quote):
        return _safe_ratio((side_quote * vwap_safe).sum(axis=1), side_quote.sum(axis=1))

    location = _safe_ratio(side_price(buy) - side_price(quote - buy), day_price)

    placebo_buy = np.full_like(quote, np.nan)
    info = {"days": int(days), "capacity_repaired": 0, "capacity_fallback": 0,
            "ineffective": [], "infeasible": []}
    totals = buy.sum(axis=1)
    for row in range(days):
        row_quote, row_buy = quote[row], buy[row]
        active = row_quote > 0
        if active.sum() <= 1:
            info["ineffective"].append(row)
            continue
        observed = np.divide(row_buy, row_quote,
                             out=np.zeros(bars), where=active)
        if np.unique(observed[active]).size <= 1:
            info["ineffective"].append(row)
            continue
        rng = np.random.default_rng([int(day_ids[row]), int(symbol_code)])
        order = rng.permutation(bars)
        if np.array_equal(order, np.arange(bars)):
            order = np.roll(order, 1)
        allocation, converged, stats = _bounded_allocation(
            observed[order] * row_quote, row_quote, float(totals[row]))
        if not converged:
            info["infeasible"].append(row)
            continue
        info["capacity_repaired"] += int(stats["capped_bars"] > 0)
        info["capacity_fallback"] += int(stats["fallback"])
        placebo_buy[row] = allocation

    placebo = _safe_ratio(side_price(placebo_buy) - side_price(quote - placebo_buy), day_price)
    return location, placebo, placebo_buy, info
ALL_INTRADAY_PATH_FIELDS = (INTRADAY_PATH_FIELDS + INTRADAY_PATH_FIELDS_V3
                            + INTRADAY_EVENT_FIELDS + INTRADAY_MOMENT_FIELDS
                            + INTRADAY_FLOW_LOCATION_FIELDS)
# Keep the old sum fields' zero-on-empty semantics separate from path features.
INTRADAY_DAILY_FIELDS += ALL_INTRADAY_PATH_FIELDS

# External daily panels built by ``scripts/build_cmc100_external_daily.py``
# from archived five-minute derivatives (Binance OI/LSR/premium), Bybit
# kline/funding/OI and Binance spot data. Each field is a date x instrument
# wide table of closed-UTC-day ratios. Missing cells stay NaN; the provider
# only slices the calendar and never forward-fills or looks past ``as_of``.
EXTERNAL_DAILY_VERSION = "external_daily_cmc100_v2_repaired"
EXTERNAL_DAILY_DIRNAME = "external_daily_cmc100"
EXTERNAL_DAILY_FIELDS = (
    "oi_chg_1d", "oi_chg_intraday_1d", "oi_value_to_quote_volume_1d",
    "taker_lsr_mean_1d", "top_sum_lsr_mean_1d", "count_lsr_mean_1d",
    "top_minus_retail_lsr_1d", "premium_mean_1d", "premium_std_1d",
    "premium_positive_share_1d",
    "bybit_funding_mean_1d", "bybit_funding_last_1d", "funding_spread_1d",
    "bybit_oi_chg_1d", "bybit_oi_chg_intraday_1d", "bybit_oi_range_1d",
    "bybit_oi_to_turnover_1d", "bybit_oi_share_1d", "bybit_volume_share_1d",
    "bybit_price_gap_1d",
    "spot_perp_volume_ratio_1d", "spot_taker_quote_ratio_1d", "spot_perp_basis_1d",
)


def _normalized_day(value: date | str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.normalize()


def _requested_range(
    start: date | str | pd.Timestamp,
    end: date | str | pd.Timestamp,
    as_of: pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_day, end_day = _normalized_day(start), _normalized_day(end)
    if start_day > end_day:
        raise ValueError("start must be on or before end")
    if as_of is not None:
        end_day = min(end_day, as_of)
    return start_day, end_day


def _symbol_list(symbols: Iterable[str] | str) -> list[str]:
    if isinstance(symbols, str):
        symbols = [symbols]
    return list(dict.fromkeys(str(symbol) for symbol in symbols))


def _daily_where(column: str, *, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> str:
    clauses = []
    if start is not None:
        clauses.append(f"{column} >= '{start.strftime('%Y-%m-%d')}'")
    if end is not None:
        clauses.append(f"{column} <= '{end.strftime('%Y-%m-%d')}'")
    return " & ".join(clauses)


def _event_where(start: pd.Timestamp, end: pd.Timestamp) -> str:
    next_midnight = end + pd.Timedelta(days=1)
    return (
        "funding_time >= "
        f"'{start.strftime('%Y-%m-%d %H:%M:%S+00:00')}' & funding_time < "
        f"'{next_midnight.strftime('%Y-%m-%d %H:%M:%S+00:00')}'"
    )


class DataProvider:
    """Expose raw market/events and point-in-time quality on daily axes.

    Market and universe methods return a ``date`` index with symbol columns.
    Funding preserves one row per raw settlement event. Quality returns one row
    per requested date/instrument pair, retaining unknown values when an older
    panel schema does not carry the corresponding quality flag.
    """

    def __init__(self, path: str | Path, *, as_of: date | str | pd.Timestamp | None = None,
                 intraday_dir: str | Path | None = None):
        self.path = Path(path)
        self.intraday_dir = (Path(intraday_dir) if intraday_dir is not None
                             else self.path.parent / "crypto_quant_5m")
        self._as_of = _normalized_day(as_of) if as_of is not None else None
        self._store = CryptoQuantStore(self.path)
        self._intraday_daily_cache = None
        self._intraday_path_cache = None
        self._intraday_raw_cache = None
        self._external_daily_cache = {}
        if self._as_of is not None:
            _require_hdf_query_columns(self.path, "klines_daily", {"date"}, {"date"})
            market = self._store.read("klines_daily", where=_daily_where("date", end=self._as_of))
        else:
            market = self._store.read("klines_daily")
        market_symbols = set(market["symbol"].astype(str)) if "symbol" in market else set()
        if self._as_of is not None:
            _require_hdf_query_columns(
                self.path, "universe_monthly", {"decision_date"}, {"decision_date"}
            )
            universe = self._store.read(
                "universe_monthly",
                where=_daily_where("decision_date", end=self._as_of),
            )
        else:
            universe = self._store.read("universe_monthly")
        if "binance_symbol" in universe.columns:
            universe_symbols = set(universe["binance_symbol"].astype(str))
        else:
            universe_symbols = set()
        self._symbols = tuple(sorted(market_symbols | universe_symbols))

    def list_datas(self, *, data_frequency="daily") -> list[str]:
        """List fields for daily H5 inputs or five-minute Parquet inputs."""
        if data_frequency == "5m":
            return list(INTRADAY_FIELDS) + list(FUNDING_DAILY_FIELDS)
        if data_frequency != "daily":
            raise ValueError("data_frequency must be 'daily' or '5m'")
        fields = list(MARKET_FIELDS) + list(FUNDING_DAILY_FIELDS) + list(INTRADAY_DAILY_FIELDS)
        if self.external_daily_dir.is_dir():
            fields.extend(EXTERNAL_DAILY_FIELDS)
        if any((self.path.parent / f"market_cap_usd_daily.{suffix}").is_file()
               for suffix in ("parquet", "csv")):
            fields.extend(MARKET_CAP_DAILY_FIELDS)
        return fields

    @property
    def external_daily_dir(self) -> Path:
        """External daily feature panels beside the HDF5 store."""

        return Path(self.path).parent / EXTERNAL_DAILY_DIRNAME

    @property
    def market_cap_path(self) -> Path:
        """External daily market-cap table, with no ranking/weight proxy fallback."""

        candidates = [self.path.parent / f"market_cap_usd_daily.{suffix}"
                      for suffix in ("parquet", "csv")]
        found = [path for path in candidates if path.is_file()]
        if len(found) != 1:
            raise FileNotFoundError(
                "market_cap_usd requires exactly one of "
                f"{candidates[0]} or {candidates[1]}; found {len(found)}"
            )
        return found[0]

    def _get_intraday_daily(self, *, start, end):
        """Stream five-minute amounts into daily sums without wide minute matrices.

        Empty days sum to zero, matching the supplied minute-factor resample.sum
        definitions. Explicit source-quality exclusions remain NaN. dollar_volume
        is sum(max(close*volume, 0)); turnover is sum(max(quote_volume, 0)).
        """
        from .storage import snapshot_source_stats

        days = self._calendar(start, end)
        paths = self.intraday_source_paths(start=start, end=end)
        signature = (tuple(days), snapshot_source_stats(paths))
        if self._intraday_daily_cache is not None:
            previous, matrices = self._intraday_daily_cache
            if previous == signature:
                return matrices
        result = {field: pd.DataFrame(0., index=days, columns=self.symbols)
                  for field in INTRADAY_DAILY_FIELDS if field not in ALL_INTRADAY_PATH_FIELDS}
        if len(days):
            cutoff = days[-1] + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
            for path in paths:
                if path.suffix != ".parquet":
                    continue
                bars = pd.read_parquet(path, columns=["date", "close_time", "close", "volume", "quote_volume"],
                    filters=[("date", ">=", days[0]), ("date", "<", days[-1] + pd.Timedelta(days=1))])
                if bars.empty:
                    continue
                bars["date"] = pd.to_datetime(bars["date"], utc=True).dt.tz_localize(None)
                bars["close_time"] = pd.to_datetime(bars["close_time"], utc=True).dt.tz_localize(None)
                if bars.date.duplicated().any():
                    raise ValueError(f"duplicate five-minute open timestamps: {path}")
                expected_close = bars.date + pd.Timedelta(minutes=5, milliseconds=-1)
                if not (bars.close_time.eq(expected_close) & bars.close_time.le(cutoff)).all():
                    raise ValueError(f"invalid or unfinished five-minute bars: {path}")
                numeric = bars[["close", "volume", "quote_volume"]].astype("float64")
                if not np.isfinite(numeric.to_numpy()).all():
                    raise ValueError(f"non-finite five-minute amounts: {path}")
                amounts = pd.DataFrame({
                    "dollar_volume_5m_daily": (numeric.close * numeric.volume).clip(lower=0).to_numpy(),
                    "turnover_5m_daily": numeric.quote_volume.clip(lower=0).to_numpy(),
                }, index=pd.DatetimeIndex(bars.date, name="date"))
                daily = amounts.sort_index().resample("1440min", origin="epoch", label="left", closed="left").sum()
                for field, matrix in result.items():
                    matrix.loc[daily.index, path.parent.name] = daily[field].to_numpy()
        exclusions = self.intraday_dir / "quality_exclusions.json"
        if exclusions.is_file():
            for entry in json.loads(exclusions.read_text(encoding="utf-8")):
                day, symbol = _normalized_day(entry["date"]), entry["symbol"]
                if day in days and symbol in self.symbols:
                    for matrix in result.values():
                        matrix.loc[day, symbol] = np.nan
        for matrix in result.values():
            matrix.index.name, matrix.columns.name = "date", None
        self._intraday_daily_cache = (signature, result)
        return result

    def _get_intraday_paths(self, *, start, end, version=INTRADAY_PATH_VERSION):
        """Closed UTC days only; stream symbol/month files once for all fields.

        Require exactly 288 aligned bars with finite, consistent positive OHLC,
        positive activity and valid taker amounts. Missing/placeholder/excluded
        days stay NaN. Undefined feature denominators stay NaN independently.
        Returns start at today's open, never at the previous day's close.
        """
        from .storage import snapshot_source_stats

        days = self._calendar(start, end)
        paths = self.intraday_source_paths(start=start, end=end)
        signature = (version, tuple(days), snapshot_source_stats(paths))
        if self._intraday_path_cache is not None and self._intraday_path_cache[0] == signature:
            return self._intraday_path_cache[1]
        # Use the same bounded calendar for file discovery and row filters.
        # A month file can contain bars after the cutoff even if it overlaps it.
        result = self._compute_intraday_paths(days, paths, version=version)
        self._intraday_path_cache = (signature, result)
        return result

    def _compute_intraday_paths(self, days, paths, *, version=INTRADAY_PATH_VERSION):
        if version not in {INTRADAY_PATH_VERSION, INTRADAY_PATH_VERSION_V3, INTRADAY_EVENT_VERSION,
                           INTRADAY_MOMENT_VERSION, INTRADAY_FLOW_LOCATION_VERSION}:
            raise ValueError(f"unknown intraday aggregation version: {version}")
        event_response = version == INTRADAY_EVENT_VERSION
        moments = version == INTRADAY_MOMENT_VERSION
        flow_location = version == INTRADAY_FLOW_LOCATION_VERSION
        activity_v3 = version in {INTRADAY_PATH_VERSION_V3, INTRADAY_EVENT_VERSION,
                                  INTRADAY_MOMENT_VERSION, INTRADAY_FLOW_LOCATION_VERSION}
        result = {field: pd.DataFrame(np.nan, index=days, columns=self.symbols)
                  for field in (INTRADAY_MOMENT_FIELDS if moments else
                                INTRADAY_EVENT_FIELDS if event_response else
                                INTRADAY_FLOW_LOCATION_FIELDS if flow_location else
                                INTRADAY_PATH_FIELDS)}
        columns = ["open", "high", "low", "close", "volume", "quote_volume",
                   "trade_count", "taker_buy_quote_volume"]
        if len(days):
            ns_day = 86_400_000_000_000
            ns_bar = 300_000_000_000
            ns_close = ns_bar - 1_000_000  # open + 5min - 1ms, as stored
            for path in paths:
                if path.suffix != ".parquet":
                    continue
                bars = pd.read_parquet(path, columns=["date", "close_time", *columns],
                    filters=[("date", ">=", days[0]), ("date", "<", days[-1] + pd.Timedelta(days=1))])
                if bars.empty:
                    continue
                stamp = pd.DatetimeIndex(
                    pd.to_datetime(bars["date"], utc=True)).tz_localize(None).values
                close_stamp = pd.DatetimeIndex(
                    pd.to_datetime(bars["close_time"], utc=True)).tz_localize(None).values
                if pd.DatetimeIndex(stamp).has_duplicates:
                    raise ValueError(f"duplicate five-minute open timestamps: {path}")
                order = np.argsort(stamp, kind="mergesort")
                stamp, close_stamp = stamp[order], close_stamp[order]
                values = bars[columns].to_numpy(dtype="float64")[order]
                stamp_ns = pd.DatetimeIndex(stamp).as_unit("ns").asi8
                close_ns = pd.DatetimeIndex(close_stamp).as_unit("ns").asi8
                day_id = stamp_ns // ns_day
                starts = np.flatnonzero(np.r_[True, day_id[1:] != day_id[:-1]])
                ends = np.r_[starts[1:], len(day_id)]
                keep, keep_days = [], []
                for s, e in zip(starts, ends):
                    if e - s != 288 or stamp_ns[s] != day_id[s] * ns_day:
                        continue
                    seg = stamp_ns[s:e]
                    if (np.diff(seg) != ns_bar).any() or (close_ns[s:e] != seg + ns_close).any():
                        continue
                    block = values[s:e]
                    if not np.isfinite(block).all():
                        continue
                    o, h, l, c, v, q, trades, buy = block.T
                    active = (v > 0) & (q > 0) & (trades > 0)
                    # A consistent, flat zero-activity bar is observed data.
                    # Mixed zero/positive activity or price changes without trades
                    # are invalid. Missing timestamps still invalidate the day.
                    idle = ((v == 0) & (q == 0) & (trades == 0) & (buy == 0)
                            & (o == h) & (h == l) & (l == c))
                    invalid_activity = ~(active | idle) if activity_v3 else ~active
                    vwap = np.divide(q, v, out=np.full_like(q, np.nan), where=v > 0)
                    if (np.any(block[:, :4] <= 0) or np.any(invalid_activity)
                            or np.any(buy < 0)
                            or np.any(buy > q * (1 + 1e-10))
                            or np.any(l > np.minimum(o, c)) or np.any(h < np.maximum(o, c))
                            or np.any(active & (vwap < l * (1 - 1e-8)))
                            or np.any(active & (vwap > h * (1 + 1e-8)))):
                        continue
                    keep.append(block)
                    keep_days.append(pd.Timestamp(day_id[s] * ns_day))
                if not keep:
                    continue
                o = np.stack([b[:, 0] for b in keep])
                h = np.stack([b[:, 1] for b in keep])
                l = np.stack([b[:, 2] for b in keep])
                c = np.stack([b[:, 3] for b in keep])
                v = np.stack([b[:, 4] for b in keep])
                q = np.stack([b[:, 5] for b in keep])
                buy = np.stack([b[:, 7] for b in keep])
                previous = np.concatenate([o[:, :1], c[:, :-1]], axis=1)
                returns = np.log(c / previous)
                squared = returns ** 2
                variance = squared.sum(axis=1)
                price_path = np.abs(c - previous).sum(axis=1)
                flow = (2 * np.divide(buy, q, out=np.full_like(q, np.nan), where=q > 0) - 1
                        if activity_v3 else 2 * buy / q - 1)
                first, last = slice(0, 12), slice(-12, None)
                q_large = np.quantile(q, 0.75, axis=1, keepdims=True)
                large = q >= q_large
                has_large, has_small = large.any(axis=1), (~large).any(axis=1)

                def row_corr(left, right):
                    # Vectorized equivalent of np.corrcoef(left, right)[0, 1]
                    # with the original constant-sequence guard (std > 1e-12).
                    if activity_v3:
                        valid = np.isfinite(left) & np.isfinite(right)
                        count = valid.sum(axis=1)
                        # Flow correlations require 90% observed pairs, independently
                        # of the price/volume features and without filling idle bars.
                        minimum = int(np.ceil(.9 * left.shape[1]))
                        left_mean = np.where(valid, left, 0).sum(axis=1) / np.maximum(count, 1)
                        right_mean = np.where(valid, right, 0).sum(axis=1) / np.maximum(count, 1)
                        lc = np.where(valid, left - left_mean[:, None], 0)
                        rc = np.where(valid, right - right_mean[:, None], 0)
                        ls = np.sqrt(np.square(lc).sum(axis=1) / np.maximum(count, 1))
                        rs = np.sqrt(np.square(rc).sum(axis=1) / np.maximum(count, 1))
                        denom = np.sqrt(np.square(lc).sum(axis=1) * np.square(rc).sum(axis=1))
                        corr = np.divide((lc * rc).sum(axis=1), denom,
                                         out=np.full(len(count), np.nan), where=denom > 0)
                        return np.where((count >= minimum) & (ls > 1e-12) & (rs > 1e-12), corr, np.nan)
                    l_std, r_std = left.std(axis=1), right.std(axis=1)
                    guard = (l_std > 1e-12) & (r_std > 1e-12)
                    l_c = left - left.mean(axis=1, keepdims=True)
                    r_c = right - right.mean(axis=1, keepdims=True)
                    denom = np.sqrt((l_c ** 2).sum(axis=1) * (r_c ** 2).sum(axis=1))
                    with np.errstate(invalid="ignore", divide="ignore"):
                        corr = (l_c * r_c).sum(axis=1) / denom
                    return np.where(guard, corr, np.nan)

                downside_num = np.where(returns < 0, squared, 0.0).sum(axis=1)
                large_flow_num = np.where(large, buy, 0.0).sum(axis=1)
                large_flow_den = np.where(large, q, 0.0).sum(axis=1)
                small_flow_num = np.where(~large, buy, 0.0).sum(axis=1)
                small_flow_den = np.where(~large, q, 0.0).sum(axis=1)
                pos_var = variance > 0
                def ratio(numerator, denominator):
                    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan),
                                     where=denominator > 0)

                total_q, total_v = q.sum(axis=1), v.sum(axis=1)
                aggregates = {
                    "realized_vol_5m_daily": np.sqrt(variance),
                    "downside_share_5m_daily": np.where(
                        pos_var, downside_num / np.where(pos_var, variance, 1.0), np.nan),
                    "path_efficiency_5m_daily": np.where(
                        price_path > 0, (c[:, -1] - o[:, 0]) / np.where(price_path > 0, price_path, 1.0), np.nan),
                    "volume_concentration_5m_daily": np.where(total_q > 0,
                        np.square(q / np.where(total_q[:, None] > 0, total_q[:, None], 1)).sum(axis=1), np.nan),
                    "flow_price_corr_5m_daily": row_corr(flow, returns),
                    "late_flow_shift_5m_daily": (
                        2 * ratio(buy[:, last].sum(axis=1), q[:, last].sum(axis=1)) - 1)
                        - (2 * ratio(buy[:, first].sum(axis=1), q[:, first].sum(axis=1)) - 1),
                    "return_autocorr_5m_daily": row_corr(returns[:, :-1], returns[:, 1:]),
                    "large_volume_flow_5m_daily": np.where(
                        has_large & has_small & (large_flow_den > 0) & (small_flow_den > 0),
                        (2 * large_flow_num / np.where(large_flow_den > 0, large_flow_den, 1.0) - 1)
                        - (2 * small_flow_num / np.where(small_flow_den > 0, small_flow_den, 1.0) - 1),
                        np.nan),
                    "close_vwap_gap_5m_daily": ratio(c[:, -1], ratio(total_q, total_v)) - 1,
                    "volume_return_corr_5m_daily": row_corr(np.abs(returns), q),
                    "late_variance_share_5m_daily": np.where(
                        pos_var, squared[:, last].sum(axis=1) / np.where(pos_var, variance, 1.0), np.nan),
                    "lag_flow_return_corr_5m_daily": row_corr(flow[:, :-1], returns[:, 1:]),
                }
                if flow_location:
                    # Price location of aggressive flow, not its level: each side's
                    # bar VWAP weighted by that side's quote volume. ``vwap`` above
                    # is bound to the last validated day, so the per-bar VWAP is
                    # recomputed from this block inside the helper.
                    day_ids = np.array([int(pd.Timestamp(day).value // ns_day)
                                        for day in keep_days], dtype=np.int64)
                    symbol_code = zlib.crc32(path.parent.name.encode("utf-8"))
                    venue, control, _, _ = _flow_location_arrays(q, v, buy, day_ids,
                                                                 symbol_code)
                    aggregates.update({
                        "flow_price_location_5m_daily_v6": venue,
                        "flow_price_location_placebo_5m_daily_v6": control,
                    })
                if moments:
                    # Finite-sample debiased adjacent-return BPV, matching the
                    # project's existing 288-return jump research convention.
                    bipower = (np.pi / 2 * 288 / 287
                               * (np.abs(returns[:, 1:]) * np.abs(returns[:, :-1])).sum(axis=1))
                    aggregates.update({
                        "bipower_variation_5m_daily_v5": bipower,
                        "jump_variation_share_5m_daily_v5": ratio(np.maximum(variance - bipower, 0), variance),
                        "realized_quarticity_5m_daily_v5": 288 / 3 * np.square(squared).sum(axis=1),
                    })
                if event_response:
                    # Select one pressure episode without labels. Only the
                    # first 23 fixed UTC hours can be events, leaving a complete
                    # following hour inside this already closed UTC day.
                    hourly_q = q.reshape(-1, 24, 12).sum(axis=2)
                    hourly_net = (2 * buy - q).reshape(-1, 24, 12).sum(axis=2)
                    hour = np.abs(hourly_net[:, :23]).argmax(axis=1)  # earliest tie
                    rows = np.arange(len(keep))
                    event_q = hourly_q[rows, hour]
                    event_net = hourly_net[rows, hour]
                    pressure = np.divide(event_net, event_q, out=np.full(len(keep), np.nan), where=event_q > 0)
                    hourly_close = c[:, 11::12]
                    response = np.log(hourly_close[rows, hour + 1] / hourly_close[rows, hour])
                    hourly_var = squared.reshape(-1, 24, 12).sum(axis=2)
                    scale = np.sqrt(hourly_var[rows, hour] + hourly_var[rows, hour + 1])
                    response = np.divide(response, scale, out=np.full(len(keep), np.nan), where=scale > 0)
                    supported = (event_q > 0) & (np.abs(event_net) > 0)
                    aggregates.update(event_pressure_5m_daily_v4=np.where(supported, pressure, np.nan),
                                      event_response_5m_daily_v4=np.where(supported, response, np.nan))
                idx = pd.DatetimeIndex(keep_days)
                symbol = path.parent.name
                for field, matrix in result.items():
                    matrix.loc[idx, symbol] = aggregates[field]
        exclusions = self.intraday_dir / "quality_exclusions.json"
        if exclusions.is_file():
            for entry in json.loads(exclusions.read_text(encoding="utf-8")):
                day, symbol = _normalized_day(entry["date"]), entry["symbol"]
                if day in days and symbol in self.symbols:
                    for matrix in result.values():
                        matrix.loc[day, symbol] = np.nan
        for matrix in result.values():
            matrix.index.name, matrix.columns.name = "date", None
        return ({f"{name}_v3": matrix for name, matrix in result.items()}
                if activity_v3 and not event_response and not moments and not flow_location else result)

    def intraday_source_paths(self, *, start, end) -> list[Path]:
        """Input files/directories for guards, including newly created sources."""
        if not (self.intraday_dir / "klines").is_dir():
            raise FileNotFoundError(f"five-minute data directory is missing: {self.intraday_dir}")
        first, last = _requested_range(start, end, self._as_of)
        paths = [self.intraday_dir, self.intraday_dir / "klines"]
        if first <= last:
            for symbol in self.symbols:
                directory = self.intraday_dir / "klines" / symbol
                if directory.is_dir():
                    paths.append(directory)
            for month in pd.period_range(first, last, freq="M"):
                for symbol in self.symbols:
                    path = self.intraday_dir / "klines" / symbol / f"{month}.parquet"
                    if path.is_file():
                        paths.append(path)
        exclusions = self.intraday_dir / "quality_exclusions.json"
        if exclusions.is_file():
            paths.append(exclusions)
        return paths

    def get_intraday_data(self, fields, *, start, end, window_minutes=1440) -> dict[str, pd.DataFrame]:
        """Batch-read closed five-minute bars, preserving gaps on a UTC grid.

        start/end and as_of are inclusive UTC *days*, just as daily reads.
        window_minutes keeps [00:00, window end) on each day. Open timestamps
        label observations; close_time must be the end of that exact bar.
        Excluded symbol-days are masked before any formula or input hashing.
        """
        fields = list(fields)
        if not fields or len(set(fields)) != len(fields) or set(fields) - set(INTRADAY_FIELDS):
            raise ValueError(f"unsupported five-minute fields: {fields}")
        if (isinstance(window_minutes, bool) or not isinstance(window_minutes, int)
                or window_minutes < 5 or window_minutes > 1440 or window_minutes % 5):
            raise ValueError("window_minutes must be a multiple of 5 between 5 and 1440")
        days = self._calendar(start, end)
        offsets = pd.timedelta_range(start="0min", periods=window_minutes // 5, freq="5min")
        index = pd.DatetimeIndex(
            (days.to_numpy()[:, None] + offsets.to_numpy()).reshape(-1), name="date"
        ).as_unit("ns")
        paths = self.intraday_source_paths(start=start, end=end)
        # Reuse identical requests within this provider only. Expanded bar
        # matrices are deliberately not persisted to disk.
        from .storage import snapshot_source_stats
        key = (tuple(fields), window_minutes, tuple(days), self._as_of,
               snapshot_source_stats(paths))
        if self._intraday_raw_cache is not None and self._intraday_raw_cache[0] == key:
            return self._intraday_raw_cache[1]
        result = {field: pd.DataFrame(np.nan, index=index, columns=self.symbols,
                                      dtype="float64") for field in fields}
        if len(days):
            cutoff = days[-1] + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
            column_pos = {sym: sym for sym in self.symbols}
            for path in paths:
                if path.suffix != ".parquet":
                    continue
                bars = pd.read_parquet(path, columns=["date", "close_time", *fields], filters=[
                    ("date", ">=", days[0]), ("date", "<", days[-1] + pd.Timedelta(days=1)),
                ])
                if bars.empty:
                    continue
                bars["date"] = pd.to_datetime(bars["date"], utc=True).dt.tz_localize(None)
                bars["close_time"] = pd.to_datetime(bars["close_time"], utc=True).dt.tz_localize(None)
                bars = bars[bars.date.isin(index)]
                if bars.empty:
                    continue
                if bars.date.duplicated().any():
                    raise ValueError(f"duplicate five-minute open timestamps: {path}")
                expected_close = bars.date + pd.Timedelta(minutes=5, milliseconds=-1)
                bars = bars[bars.close_time.eq(expected_close) & bars.close_time.le(cutoff)]
                if bars.empty:
                    continue
                symbol = path.parent.name
                if symbol not in column_pos:
                    continue
                stamp_index = bars.date
                for field in fields:
                    values = (pd.to_numeric(bars[field], errors="raise")
                              .replace([np.inf, -np.inf], np.nan).to_numpy(dtype="float64"))
                    if field in {"open", "high", "low", "close"}:
                        values = np.where(values > 0, values, np.nan)
                    result[field].loc[stamp_index, symbol] = values
        exclusions = self.intraday_dir / "quality_exclusions.json"
        if exclusions.is_file():
            for entry in json.loads(exclusions.read_text(encoding="utf-8")):
                symbol, day = entry["symbol"], _normalized_day(entry["date"])
                if symbol in self.symbols and day in days:
                    for matrix in result.values():
                        matrix.loc[matrix.index.normalize() == day, symbol] = np.nan
        self._intraday_raw_cache = (key, result)
        return result

    def get_time_range(self) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        if self._as_of is not None:
            _require_hdf_query_columns(self.path, "klines_daily", {"date"}, {"date"})
            market = self._store.read("klines_daily", where=_daily_where("date", end=self._as_of))
        else:
            market = self._store.read("klines_daily")
        if market.empty or "date" not in market:
            return None, None
        dates = pd.to_datetime(market["date"], errors="raise", utc=True).dt.tz_localize(None).dt.normalize()
        if dates.empty:
            return None, None
        return dates.min(), dates.max()

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    def _calendar(self, start, end) -> pd.DatetimeIndex:
        start_day, end_day = _requested_range(start, end, self._as_of)
        if end_day < start_day:
            return pd.DatetimeIndex([], name="date")
        return pd.date_range(start_day, end_day, freq="D", name="date")

    def get_single_data(self, field: str, *, start, end) -> pd.DataFrame:
        if field in EXTERNAL_DAILY_FIELDS:
            return self._get_external_daily(field, start=start, end=end)
        if field in MARKET_CAP_DAILY_FIELDS:
            return self._get_market_cap_daily(start=start, end=end)
        if field in INTRADAY_EVENT_FIELDS:
            return self._get_intraday_paths(start=start, end=end, version=INTRADAY_EVENT_VERSION)[field].copy()
        if field in INTRADAY_MOMENT_FIELDS:
            return self._get_intraday_paths(start=start, end=end, version=INTRADAY_MOMENT_VERSION)[field].copy()
        if field in INTRADAY_FLOW_LOCATION_FIELDS:
            return self._get_intraday_paths(start=start, end=end,
                                            version=INTRADAY_FLOW_LOCATION_VERSION)[field].copy()
        if field in INTRADAY_PATH_FIELDS_V3:
            return self._get_intraday_paths(start=start, end=end, version=INTRADAY_PATH_VERSION_V3)[field].copy()
        if field in INTRADAY_PATH_FIELDS:
            return self._get_intraday_paths(start=start, end=end)[field].copy()
        if field in INTRADAY_DAILY_FIELDS:
            return self._get_intraday_daily(start=start, end=end)[field].copy()
        if field in FUNDING_DAILY_FIELDS:
            return self._get_funding_daily(start=start, end=end)
        if field not in MARKET_FIELDS:
            raise ValueError(f"unknown market field: {field}")
        calendar = self._calendar(start, end)
        history = load_market_history(
            self.path,
            start,
            end,
            lookback_days=0,
            symbols=self.symbols,
            as_of=self._as_of,
        )
        if history.empty:
            result = pd.DataFrame(index=calendar, columns=self.symbols, dtype="float64")
        else:
            history["date"] = pd.to_datetime(history["date"]).dt.normalize()
            result = history.pivot(index="date", columns="instrument", values=field)
            result = result.reindex(index=calendar, columns=self.symbols)
        result.index.name = "date"
        result.columns.name = None
        return result

    def _get_external_daily(self, field: str, *, start, end) -> pd.DataFrame:
        """Return one archived external daily panel on the requested calendar.

        The parquet holds a closed-UTC-day date x instrument matrix. Only
        calendar slicing, ``as_of`` clipping and symbol reindexing happen here:
        there is no fill, shift or forward-looking selection, so missing cells
        remain NaN and the panel never exposes dates after ``end``/``as_of``.
        """
        if field not in EXTERNAL_DAILY_FIELDS:
            raise ValueError(f"unknown external daily field: {field}")
        calendar = self._calendar(start, end)
        path = self.external_daily_dir / f"{field}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"external daily panel is missing: {path}; build it with "
                "scripts/build_cmc100_external_daily.py"
            )
        if field not in self._external_daily_cache:
            if self._as_of is None:
                raw = pd.read_parquet(path)
            else:
                import pyarrow.parquet as pq

                schema = pq.read_schema(path)
                indices = (schema.pandas_metadata or {}).get("index_columns", [])
                if len(indices) != 1 or not isinstance(indices[0], str):
                    raise ValueError(f"{path} requires a physical datetime index for bounded reads")
                column = indices[0]
                stop = self._as_of + pd.Timedelta(days=1)
                if getattr(schema.field(column).type, "tz", None):
                    stop = stop.tz_localize("UTC")
                raw = pd.read_parquet(path, engine="pyarrow", filters=[(column, "<", stop)])
            if not isinstance(raw.index, pd.DatetimeIndex):
                raise ValueError(f"{path} must be indexed by date")
            index = pd.DatetimeIndex(raw.index)
            if index.tz is not None:
                index = index.tz_convert("UTC").tz_localize(None)
            index = index.normalize()
            if index.has_duplicates:
                raise ValueError(f"{path} contains duplicate dates")
            values = raw.copy()
            values.index = index
            values.columns = values.columns.astype(str)
            values = values.astype("float64")
            if values.size == 0 or not np.isfinite(values.to_numpy()).any():
                raise ValueError(f"{path} contains no finite values")
            self._external_daily_cache[field] = values.sort_index()
        values = self._external_daily_cache[field]
        if self._as_of is not None:
            values = values.loc[values.index <= self._as_of]
        result = values.reindex(index=calendar, columns=self.symbols).astype("float64")
        result.index.name = "date"
        result.columns.name = None
        return result

    def _get_market_cap_daily(self, *, start, end) -> pd.DataFrame:
        """Read observed, date-stamped USD market caps without forward filling."""

        path = self.market_cap_path
        raw = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        required = {"date", "instrument", "market_cap_usd"}
        if not required.issubset(raw.columns):
            raise ValueError(f"{path} is missing columns: {sorted(required - set(raw.columns))}")
        frame = raw.loc[:, ["date", "instrument", "market_cap_usd"]].copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="raise", utc=True).dt.tz_localize(None).dt.normalize()
        frame["instrument"] = frame["instrument"].astype(str)
        if frame.duplicated(["date", "instrument"]).any():
            raise ValueError(f"{path} has duplicate date/instrument rows")
        frame["market_cap_usd"] = pd.to_numeric(frame["market_cap_usd"], errors="raise")
        if (frame["market_cap_usd"].dropna() < 0).any():
            raise ValueError(f"{path} contains negative market caps")
        frame.loc[frame["market_cap_usd"] == 0, "market_cap_usd"] = np.nan
        calendar = self._calendar(start, end)
        if self._as_of is not None:
            frame = frame.loc[frame["date"] <= self._as_of]
        values = frame.pivot(index="date", columns="instrument", values="market_cap_usd")
        result = values.reindex(index=calendar, columns=self.symbols).astype("float64")
        result.index.name = "date"
        result.columns.name = None
        return result

    def _get_funding_daily(self, *, start, end) -> pd.DataFrame:
        """Daily mean funding rate as a date x instrument matrix.

        Sourced from research_panel_daily.funding_rate_mean (mean of the day's
        funding settlement events); symbols outside the panel stay NaN.
        """
        calendar = self._calendar(start, end)
        start_day, end_day = _requested_range(start, end, self._as_of)
        if end_day < start_day:
            panel = pd.DataFrame(columns=["date", "binance_symbol", "funding_rate_mean"])
        else:
            _require_hdf_query_columns(
                self.path, "research_panel_daily", {"date"}, {"date"}
            )
            panel = self._store.read(
                "research_panel_daily",
                where=_daily_where("date", start=start_day, end=end_day),
            )
        if panel.empty:
            result = pd.DataFrame(index=calendar, columns=self.symbols, dtype="float64")
        else:
            panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
            result = panel.pivot(
                index="date", columns="binance_symbol", values="funding_rate_mean"
            )
            result = result.reindex(index=calendar, columns=self.symbols)
        result.index.name = "date"
        result.columns.name = None
        return result

    def get_universe(self, *, start, end) -> pd.DataFrame:
        calendar = self._calendar(start, end)
        result = pd.DataFrame(False, index=calendar, columns=self.symbols, dtype=bool)
        memberships = load_membership_history(
            self.path,
            start,
            end,
            as_of=self._as_of,
        )
        for day, members in memberships.items():
            if day in result.index:
                result.loc[day, [symbol for symbol in self.symbols if symbol in members]] = True
        result.index.name = "date"
        result.columns.name = None
        return result

    def get_funding(self, *, start, end, symbols) -> pd.DataFrame:
        requested = _symbol_list(symbols)
        start_day, end_day = _requested_range(start, end, self._as_of)
        if end_day < start_day or not requested:
            return pd.DataFrame(columns=FUNDING_FIELDS)
        if self._as_of is None:
            events = self._store.read("funding_events")
        else:
            _require_hdf_query_columns(
                self.path, "funding_events", {"funding_time"}, {"funding_time"}
            )
            events = self._store.read(
                "funding_events", where=_event_where(start_day, end_day)
            )
        if events.empty:
            return pd.DataFrame(columns=FUNDING_FIELDS)
        required = {"funding_time", "symbol", "funding_rate", "mark_price", "rate_type"}
        missing = required - set(events.columns)
        if missing:
            raise ValueError(f"funding_events missing columns: {sorted(missing)}")
        events = annotate_funding_prices(events)
        events["funding_time"] = pd.to_datetime(events["funding_time"], errors="raise", utc=True)
        event_dates = events["funding_time"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
        events = events[
            event_dates.between(start_day, end_day)
            & events["symbol"].astype(str).isin(requested)
        ].copy()
        events = events.rename(columns={"symbol": "instrument"})
        return events.loc[:, FUNDING_FIELDS].sort_values(
            ["funding_time", "instrument"], kind="mergesort"
        ).reset_index(drop=True)

    def get_quality(self, *, start, end, symbols) -> pd.DataFrame:
        requested = _symbol_list(symbols)
        calendar = self._calendar(start, end)
        index = pd.MultiIndex.from_product(
            [calendar, requested], names=["date", "instrument"]
        )
        result = pd.DataFrame(index=index, columns=QUALITY_FIELDS)
        result["funding_coverage_status"] = "unknown"
        if len(calendar) == 0:
            return result
        if self._as_of is None:
            panel = self._store.read("research_panel_daily")
        else:
            _require_hdf_query_columns(
                self.path, "research_panel_daily", {"date"}, {"date"}
            )
            panel = self._store.read(
                "research_panel_daily",
                where=_daily_where("date", start=calendar[0], end=calendar[-1]),
            )
        if panel.empty or not {"date", "binance_symbol"}.issubset(panel.columns):
            return result
        panel = panel.copy()
        panel["date"] = pd.to_datetime(panel["date"], errors="raise", utc=True).dt.tz_localize(None).dt.normalize()
        panel["instrument"] = panel["binance_symbol"].astype(str)
        panel = panel[panel["date"].isin(calendar) & panel["instrument"].isin(requested)]
        if panel.empty:
            return result
        key_columns = ["date", "instrument"]
        if panel.duplicated(key_columns).any():
            raise ValueError("duplicate quality key: date/instrument")
        panel = panel.set_index(key_columns)
        for field in QUALITY_FIELDS:
            if field in panel.columns:
                result.loc[panel.index, field] = panel[field]

        # A position can survive one execution boundary after its last
        # membership day while it is being closed. The research panel only
        # contains active-universe rows, so use the prior complete panel row
        # plus the current raw event cadence for that exit day. The prior
        # day's event times must all reappear today (+-1s, matching the
        # pipeline's drift tolerance): extra events (a funding-cadence
        # increase mid-day) are observed data and resolvable, while a missing
        # prior-cadence event means an unobserved settlement and stays
        # unknown. This fallback never fills an active-universe gap and never
        # treats an empty event day as complete.
        accepted = {"complete", "not_applicable"}
        universe = self.get_universe(start=start, end=end)
        event_data = self.get_funding(start=start, end=end, symbols=requested)
        if not event_data.empty:
            event_data["_time"] = (
                pd.to_datetime(event_data["funding_time"], utc=True)
                .dt.tz_convert("UTC").dt.tz_localize(None)
            )
            event_data["_date"] = event_data["_time"].dt.normalize()
            event_times: dict[tuple[pd.Timestamp, str], list[pd.Timestamp]] = {}
            for (day, instrument), group in event_data.groupby(["_date", "instrument"]):
                event_times[(day, str(instrument))] = sorted(group["_time"].tolist())
            for (day, instrument), events in event_data.groupby(["_date", "instrument"]):
                key = (day, str(instrument))
                if key not in result.index or bool(universe.loc[day, str(instrument)]):
                    continue
                previous = (day - pd.Timedelta(days=1), str(instrument))
                if previous in panel.index:
                    previous_status = panel.loc[previous, "funding_coverage_status"]
                elif previous in result.index:
                    previous_status = result.loc[previous, "funding_coverage_status"]
                else:
                    continue
                previous_times = event_times.get(previous, [])
                actual_hours = [t - t.normalize() for t in events["_time"].tolist()]
                cadence_kept = bool(previous_times) and all(
                    any(
                        abs((a - a.normalize()) - b) <= pd.Timedelta(seconds=1)
                        for b in actual_hours
                    )
                    for a in previous_times
                )
                # Keep exit-tail validation consistent with the panel's
                # funding schedule builder. Binance may replace a cadence
                # during a UTC day; 3..24 observed settlements constitute a
                # complete daily template even when old hours disappear.
                complete_day_template = 3 <= len(events) <= 24
                valid_prices = events["mark_price_valid"].fillna(False).astype(bool).all()
                if (
                    previous_status in accepted
                    and (cadence_kept or complete_day_template)
                    and valid_prices
                ):
                    result.loc[key, "funding_coverage_status"] = "complete"
        return result


__all__ = ["DataProvider", "FUNDING_DAILY_FIELDS", "FUNDING_FIELDS", "MARKET_CAP_DAILY_FIELDS", "MARKET_FIELDS", "QUALITY_FIELDS", "EXTERNAL_DAILY_FIELDS"]
