"""Frozen signed intraday shock recovery, using complete UTC days."""
import numpy as np
import pandas as pd

TYPE = "regular"
META = {"factor_name": "signed_shock_recovery_30m", "author": "local",
        "level": "daily", "category": "liquidity",
        "description": "Signed 30-minute recovery following a 5m aggressive-flow shock"}
FIELDS = ("open", "close", "quote_volume", "taker_buy_quote_volume", "trade_count")
SETTING = {"data_needed": list(FIELDS), "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 0, "preprocessing": "none",
           "params": {"first_bar": 6, "last_bar": 281, "response_bars": 6,
                      "volume_quantile": .8, "min_imbalance": .20}, "factor_direction": 1}


def shock_days(data_ctx):
    """Yield the frozen event and valid coin mask on each observed UTC day."""
    opening, close, amount, buy, count = (data_ctx[field] for field in FIELDS)
    index, coins = opening.index, opening.columns
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans or not coins.is_unique:
        raise ValueError("Expected timestamp rows and unique instrument columns")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Five-minute keys must be unique and in original chronological order")
    if any(not frame.index.equals(index) or not frame.columns.equals(coins)
           for frame in (close, amount, buy, count)):
        raise ValueError("Five-minute fields must share exact axes")
    utc = index.tz_convert("UTC").tz_localize(None) if index.tz is not None else index
    p = SETTING["params"]
    slots = np.arange(p["first_bar"], p["last_bar"] + 1)
    inputs = [frame.to_numpy(dtype=float) for frame in (opening, close, amount, buy, count)]
    days = utc.normalize()
    offsets = np.flatnonzero(np.r_[True, days[1:] != days[:-1], True]) if len(days) else []
    for start, stop in zip(offsets[:-1], offsets[1:]):
        day = days[start]
        if not utc[start:stop].equals(pd.date_range(day, periods=288, freq="5min").as_unit(utc.unit)):
            yield day, np.zeros(len(coins), dtype=bool), np.full(len(coins), -1), None
            continue
        o, c, q, b, n = (values[start:stop] for values in inputs)
        valid = np.logical_and.reduce([np.isfinite(x).all(axis=0) for x in (o, c, q, b, n)])
        valid &= ((o > 0) & (c > 0) & (q > 0) & (n > 0) & (b >= 0) & (b <= q)).all(axis=0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            buy_share = b / q
            flow = 2 * buy_share - 1
            move = np.log(c / o)
        # Compare shares at the inclusive boundaries without cancellation in 2*x-1.
        bound = p["min_imbalance"] / 2
        signed_pressure = (buy_share <= .5 - bound) | (buy_share >= .5 + bound)
        threshold = np.quantile(q, p["volume_quantile"], axis=0, method="linear")
        event = (valid & (q[slots] >= threshold) & signed_pressure[slots]
                 & (move[slots] != 0) & (np.sign(flow[slots]) == np.sign(move[slots])))
        k = np.where(event.any(axis=0), slots[event.argmax(axis=0)], -1)
        yield day, valid, k, (o, c, q, flow, move)


def response(kernel, event, *, before=False):
    """Apply the frozen response to a previously selected event."""
    opening, close, _, flow, move = kernel
    columns = np.flatnonzero(event >= 0)
    k = event[columns]
    window = SETTING["params"]["response_bars"]
    start, end = (k - window, k - 1) if before else (k + 1, k + window)
    sign = np.sign(flow[k, columns])
    ratio = np.log(close[end, columns] / opening[start, columns]) / np.abs(move[k, columns])
    return columns, -sign * np.clip(-sign * ratio, 0, 1)


def calc_factor(data_ctx):
    values, dates = [], []
    for day, valid, event, kernel in shock_days(data_ctx):
        row = np.where(valid, 0., np.nan)
        if kernel is not None:
            columns, score = response(kernel, event)
            row[columns] = score
        values.append(row)
        dates.append(day)
    return pd.DataFrame(values, index=pd.DatetimeIndex(dates, name="date"),
                        columns=data_ctx["open"].columns, dtype=float)
