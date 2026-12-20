import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = "1min"
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))

META = {
    "factor_name": "crypto_alpha_realized_kurtosis",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "realized_kurtosis",
    "category": "volatility",
}

SETTING = {
    "data_needed": ["close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _calc_chunk(close: pd.DataFrame) -> pd.DataFrame:
    signal_close = close.where(close > 0).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()

    day_index = signal_close.index.normalize()
    intraday_return = np.log(signal_close).groupby(day_index).diff()

    daily_kurt = intraday_return.groupby(day_index).apply(lambda x: x.kurt())
    factor_daily = daily_kurt.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean().shift(1)

    factor = factor_daily.reindex(close.index.normalize())
    factor.index = close.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx.get("close")
    if close is None:
        close = data_ctx.get("closes")
    if close is None:
        raise KeyError("calc_factor requires data_ctx['close'] or data_ctx['closes'].")

    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(close.loc[:, cols])

    return factor
