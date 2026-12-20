"""crypto_alpha_005 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_005.py（原 1 分钟线版本）。
公式: ret = ret_480min；vol_strength = ma_480min(volume) / (ma_4320min(volume)
      + 1e-12)；raw = -ret * vol_strength；
      factor = ewm(span=1440min, min_periods=480min)(raw)。5m 口径下
      480min=96 根（min_periods 120min→24 根）、4320min=864 根
      （min_periods 1440min→288 根）、span=288 根、min_periods=96 根。
      放量上涨 → 负值（做空），放量下跌 → 正值（做多）。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar（23:55）的值作为日 D 因子值，
      只用 <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。原版 warmup 4320
      分钟 → ceil(4320/1440)+2 = 5 自然日。
字段映射: close/volume 直接使用本地 5m klines 同名字段；tradable_mask 删除。
与原版的已知差异: 原版逐分钟输出，本版按日取末值；符号保持原版的整体取负。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_005",
    "author": "claude",
    "level": "daily",
    "category": "reversal",
    "description": "volume-weighted reversal: -ret_480m * (ma_480m vol / "
                   "ma_4320m vol), ewm(span=288 5m-bars) smoothed, end-of-day "
                   "value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 5,
    "preprocessing": "none",
    "params": {
        "ret_bars": 96,
        "vol_fast_bars": 96,
        "vol_fast_min_periods": 24,
        "vol_slow_bars": 864,
        "vol_slow_min_periods": 288,
        "ewm_span_bars": 288,
        "ewm_min_periods": 96,
        "eps": 1e-12,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64")

    ret = close.pct_change(p["ret_bars"])
    vol_fast = volume.rolling(p["vol_fast_bars"],
                              min_periods=p["vol_fast_min_periods"]).mean()
    vol_slow = volume.rolling(p["vol_slow_bars"],
                              min_periods=p["vol_slow_min_periods"]).mean()
    vol_strength = vol_fast / (vol_slow + p["eps"])

    raw = -ret * vol_strength
    raw = raw.replace([np.inf, -np.inf], np.nan)
    smoothed = raw.ewm(span=p["ewm_span_bars"],
                       min_periods=p["ewm_min_periods"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = smoothed.groupby(smoothed.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
