"""crypto_alpha_004 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_004.py（原 1 分钟线版本）。
公式: mom = 0.5*ret_1440min + ret_4320min；vol = std_1440min(1min 收益率)；
      vol_support = ewm_1440min(volume) / ewm_10080min(volume)；
      raw = mom / (vol * sqrt(1440) + 1e-6) * vol_support；
      factor = ewm(span=1440min)(raw)。5m 口径下 240min=48 根、1440min=288 根、
      4320min=864 根、10080min=2016 根；sqrt(1440) 为 bar 数波动率缩放，
      5m 下同窗口为 sqrt(288)（单位换算，非调参）。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar（23:55）的值作为日 D 因子值，
      只用 <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。原版 warmup 10080
      分钟（7 天，最长链为 ewm span=10080min 的收敛窗口）
      → ceil(10080/1440)+2 = 9 自然日。
字段映射: close/volume 直接使用本地 5m klines 同名字段；tradable_mask 删除。
与原版的已知差异: 原版逐分钟输出，本版按日取末值；原版无整体取负，
      本版保持正向。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_004",
    "author": "cursor",
    "level": "daily",
    "category": "trend",
    "description": "volatility-scaled multi-horizon momentum with volume-support "
                   "tilt: (0.5*ret_1440m + ret_4320m) / (vol_1440m * sqrt(N) + eps) "
                   "* (ewm_1440m vol / ewm_10080m vol), ewm-smoothed, end-of-day "
                   "value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 9,
    "preprocessing": "none",
    "params": {
        "ret_short_bars": 288,
        "ret_long_bars": 864,
        "vol_window_bars": 288,
        "vol_window_min_periods": 48,
        "vol_ewm_fast_span": 288,
        "vol_ewm_fast_min_periods": 48,
        "vol_ewm_slow_span": 2016,
        "vol_ewm_slow_min_periods": 288,
        "out_ewm_span": 288,
        "out_ewm_min_periods": 48,
        "eps": 1e-6,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64")

    ret_short = close.pct_change(p["ret_short_bars"])
    ret_long = close.pct_change(p["ret_long_bars"])
    vol = close.pct_change().rolling(
        p["vol_window_bars"], min_periods=p["vol_window_min_periods"]).std()
    vol_support = (
        volume.ewm(span=p["vol_ewm_fast_span"],
                   min_periods=p["vol_ewm_fast_min_periods"]).mean()
        / volume.ewm(span=p["vol_ewm_slow_span"],
                     min_periods=p["vol_ewm_slow_min_periods"]).mean()
    )

    raw = (0.5 * ret_short + ret_long) / (vol * np.sqrt(p["vol_window_bars"]) + p["eps"])
    raw = raw * vol_support
    raw = raw.replace([np.inf, -np.inf], np.nan)
    smoothed = raw.ewm(span=p["out_ewm_span"],
                       min_periods=p["out_ewm_min_periods"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = smoothed.groupby(smoothed.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
