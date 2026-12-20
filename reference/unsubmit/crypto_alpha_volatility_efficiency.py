import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
EPS = 1e-12
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "32"))

META = {
    "factor_name": "crypto_alpha_volatility_efficiency",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volatility_efficiency",
    "category": "volatility",
}

SETTING = {
    "data_needed": ["close", "high", "low"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _calc_chunk(
    close_chunk: pd.DataFrame,
    high_chunk: pd.DataFrame,
    low_chunk: pd.DataFrame,
) -> pd.DataFrame:
    close_chunk = close_chunk.astype(np.float32, copy=False)
    high_chunk = high_chunk.astype(np.float32, copy=False)
    low_chunk = low_chunk.astype(np.float32, copy=False)

    close_chunk = close_chunk.where(close_chunk != 0)
    prev_close = close_chunk.shift(1)
    base_close = close_chunk.shift(WINDOW_BARS)

    roc = close_chunk / base_close - 1.0
    range_pct = ((high_chunk - low_chunk) / prev_close).rolling(
        WINDOW_BARS,
        min_periods=WINDOW_BARS,
    ).mean()

    vol_eff = roc / (range_pct + EPS)
    return vol_eff.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    high = data_ctx["high"]
    low = data_ctx["low"]

    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(
            close.loc[:, cols],
            high.loc[:, cols],
            low.loc[:, cols],
        )

    return factor
