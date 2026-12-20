"""5-minute store -> per (symbol, UTC day) mechanism statistics, with audit columns.

The core statistics are computed exactly as the registered v4 panel
(``dfq_v4.mech5m.build_panel``) so the recheck can first reproduce the original
numbers bit for bit. On top of that the panel carries the columns the quality
audit needs: how many zero-volume (placeholder / repair) bars the day has, its
duplicate and off-grid counts, and where the trough window actually ends.

Nothing here reads a partition on or after 2026-01-01. The factor value of a
UTC day uses only that day's own bars, so truncating the input at a cutoff
cannot change an earlier day; ``verify`` exercises that directly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import common

CORE_COLUMNS = ("date", "symbol", "imbalance_trough", "sell_pressure", "recovery_t",
                "recovery_uncond", "bars")
AUDIT_COLUMNS = ("zero_bars", "dup_bars", "offgrid_bars", "first_minute",
                 "trough_minute", "last_minute", "trough_window_end_minute")


def _month_range(start: str, end: str) -> list[str]:
    months = pd.period_range(pd.Timestamp(start).to_period("M"),
                             pd.Timestamp(end).to_period("M"), freq="M")
    return [str(m) for m in months]


def symbols() -> list[str]:
    return sorted(p.name for p in (common.STORE / "klines").iterdir() if p.is_dir())


def build_panel(start: str = common.WINDOW_2024[0], end: str = common.WINDOW_2024[1],
                *, rich: bool = True, symbols_subset: list[str] | None = None) -> pd.DataFrame:
    """Per (symbol, UTC day): the three mechanism statistics from the day's own bars.

    Parameters
    ----------
    start, end
        Inclusive UTC date bounds; ``end`` must stay before the sealed window.
    rich
        When true, also emit the audit columns (placeholder / duplicate / grid
        / window bookkeeping). The core columns are identical either way.
    symbols_subset
        Restrict the scan (used by the dynamic cutoff check to bound the work).
    """
    if pd.Timestamp(end) >= common.SEALED_START:
        raise RuntimeError("the 5m mechanism panel must stop before the sealed window")
    months = _month_range(start, end)
    names = symbols_subset if symbols_subset is not None else symbols()
    rows = []
    for month in months:
        for symbol in names:
            path = common.STORE / "klines" / symbol / f"{month}.parquet"
            if not path.is_file():
                continue
            frame = pd.read_parquet(path, columns=["date", "symbol", "high", "low", "close",
                                                   "volume", "quote_volume",
                                                   "taker_buy_quote_volume"])
            if frame.empty:
                continue
            times = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None)
            minute = times.dt.hour * 60 + times.dt.minute
            frame = frame.assign(_day=times.dt.normalize(), _minute=minute.to_numpy())
            # Duplicate timestamps are counted on the whole partition before the
            # volume filter, so a duplicated placeholder is still visible.
            dup_total = int(times.duplicated().sum())
            offgrid_total = int(((times.dt.minute % 5 != 0) | (times.dt.second != 0)).sum())
            for day, group in frame.groupby("_day"):
                raw_quotes = group["quote_volume"].to_numpy(dtype=float)
                zero_bars = int((~(raw_quotes > 0)).sum())
                group = group[group["quote_volume"] > 0].sort_values("_minute")
                if group.empty:
                    continue
                quote = group["quote_volume"].to_numpy(dtype=float)
                buy = group["taker_buy_quote_volume"].to_numpy(dtype=float)
                imbalance = np.clip(np.divide(buy, quote, out=np.full_like(quote, np.nan),
                                              where=quote > 0), 0.0, 1.0)
                low = group["low"].to_numpy(dtype=float)
                close = group["close"].to_numpy(dtype=float)
                minutes = group["_minute"].to_numpy(dtype=int)
                n = len(group)
                early = max(1, int(round(n * 2 / 3)))
                head = imbalance[:early]
                if not np.isfinite(head).any():
                    continue
                trough = int(np.nanargmin(head))
                after = low[trough:]
                last = close[-1]
                floor = float(np.nanmin(after)) if np.isfinite(after).any() else float("nan")
                if not np.isfinite(floor) or floor <= 0 or not np.isfinite(last):
                    continue
                day_low = float(np.nanmin(low)) if np.isfinite(low).any() else float("nan")
                row = {"date": day, "symbol": symbol,
                       "imbalance_trough": float(head[trough]),
                       "sell_pressure": 0.5 - float(head[trough]),
                       "recovery_t": last / floor - 1.0,
                       "recovery_uncond": (last / day_low - 1.0) if day_low and day_low > 0 else np.nan,
                       "bars": int(n)}
                if rich:
                    row.update({"zero_bars": zero_bars, "dup_bars": dup_total,
                                "offgrid_bars": offgrid_total,
                                "first_minute": int(minutes[0]),
                                "trough_minute": int(minutes[trough]),
                                "last_minute": int(minutes[-1]),
                                "trough_window_end_minute": int(minutes[early - 1])})
                rows.append(row)
        print(f"  {month}: {len(rows)} symbol-days", flush=True)
    panel = pd.DataFrame(rows)
    if not panel.empty:
        panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    return panel


def to_wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    wide = panel.pivot(index="date", columns="symbol", values=column)
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def align(frame: pd.DataFrame, like: pd.DataFrame) -> np.ndarray:
    """Reindex a wide panel to ``like``'s index/columns, as a float array."""
    return frame.reindex(index=like.index, columns=like.columns).to_numpy(dtype=float)


def quality_by_day(panel: pd.DataFrame) -> pd.DataFrame:
    """A boolean frame: the day's 5m bars are clean enough to call the value usable.

    A day is *not* quality-qualified if it has any zero-volume repair bar, any
    duplicate timestamp, or any bar off the 5-minute grid. Short listing days
    are kept as long as their own bars are internally clean; the mechanism
    already uses only the bars that exist.
    """
    if panel.empty:
        return pd.DataFrame(dtype=bool)
    clean = (panel["zero_bars"].eq(0) & panel["dup_bars"].eq(0)
             & panel["offgrid_bars"].eq(0)
             & panel["imbalance_trough"].notna() & panel["recovery_t"].notna())
    frame = panel.assign(clean=clean)
    wide = frame.pivot(index="date", columns="symbol", values="clean")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index().fillna(False).astype(bool)
