"""crypto_alpha_001 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_001.py（原 1 分钟线版本）。
公式: raw = (ret_240min - ret_60min) * (volume / ma_240min(volume) - 1)，
      factor = -ewm(span=1440min)(raw)。5m 口径下 60min=12 根、240min=48 根、
      span=288 根。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar（23:55）的值作为日 D 因子值，
      只用 <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。
字段映射: close/volume 直接使用本地 5m klines 同名字段。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_001",
    "author": "root",
    "level": "daily",
    "category": "momentum",
    "description": "intraday momentum-volume interaction: -(ret_240m - ret_60m) "
                   "* (vol / vol_ma_240m - 1), ewm-smoothed, end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 3,
    "preprocessing": "none",
    "params": {
        "ret_short_bars": 12,
        "ret_long_bars": 48,
        "vol_ma_bars": 48,
        "vol_ma_min_periods": 12,
        "ewm_span_bars": 288,
        "ewm_min_periods": 48,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64")

    ret_short = close.pct_change(p["ret_short_bars"])
    ret_long = close.pct_change(p["ret_long_bars"])
    volume_ratio = volume / volume.rolling(
        p["vol_ma_bars"], min_periods=p["vol_ma_min_periods"]).mean()
    raw = (ret_long - ret_short) * (volume_ratio - 1.0)
    smoothed = (-raw).ewm(span=p["ewm_span_bars"], min_periods=p["ewm_min_periods"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = smoothed.groupby(smoothed.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
