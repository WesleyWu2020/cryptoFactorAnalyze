"""Calendar-safe access to the CryptoQuant HDF5 store for factor research."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Iterable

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
INTRADAY_FIELDS = tuple(field for field in MARKET_FIELDS if field != "close_time")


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
            return list(INTRADAY_FIELDS)
        if data_frequency != "daily":
            raise ValueError("data_frequency must be 'daily' or '5m'")
        return list(MARKET_FIELDS) + list(FUNDING_DAILY_FIELDS)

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
        pieces = []
        if len(days):
            cutoff = days[-1] + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
            for path in paths:
                if path.suffix != ".parquet":
                    continue
                bars = pd.read_parquet(path, columns=["date", "close_time", *fields], filters=[
                    ("date", ">=", days[0]), ("date", "<", days[-1] + pd.Timedelta(days=1)),
                ])
                bars["date"] = pd.to_datetime(bars["date"], utc=True).dt.tz_localize(None)
                bars["close_time"] = pd.to_datetime(bars["close_time"], utc=True).dt.tz_localize(None)
                bars = bars[bars.date.isin(index)].copy()
                if bars.date.duplicated().any():
                    raise ValueError(f"duplicate five-minute open timestamps: {path}")
                expected_close = bars.date + pd.Timedelta(minutes=5, milliseconds=-1)
                bars = bars[bars.close_time.eq(expected_close) & bars.close_time.le(cutoff)].copy()
                bars["instrument"] = path.parent.name
                for field in fields:
                    bars[field] = pd.to_numeric(bars[field], errors="raise").replace([np.inf, -np.inf], np.nan)
                    if field in {"open", "high", "low", "close"}:
                        bars[field] = bars[field].where(bars[field] > 0)
                pieces.append(bars)
        history = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
        result = {}
        for field in fields:
            if history.empty:
                matrix = pd.DataFrame(index=index, columns=self.symbols, dtype="float64")
            else:
                matrix = history.pivot(index="date", columns="instrument", values=field)
                matrix = matrix.reindex(index=index, columns=self.symbols).astype("float64")
            matrix.index.name, matrix.columns.name = "date", None
            result[field] = matrix
        exclusions = self.intraday_dir / "quality_exclusions.json"
        if exclusions.is_file():
            for entry in json.loads(exclusions.read_text(encoding="utf-8")):
                symbol, day = entry["symbol"], _normalized_day(entry["date"])
                if symbol in self.symbols and day in days:
                    for matrix in result.values():
                        matrix.loc[matrix.index.normalize() == day, symbol] = np.nan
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


__all__ = ["DataProvider", "FUNDING_DAILY_FIELDS", "FUNDING_FIELDS", "MARKET_FIELDS", "QUALITY_FIELDS"]
