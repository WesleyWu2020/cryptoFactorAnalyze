"""crypto_alpha_volatility_efficiency — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volatility_efficiency.py（原 1 分钟线版本）。
公式: roc = close / close.shift(20d) - 1；range_pct = 20d 窗口内
      (high - low) / prev_close 的逐 bar 均值；factor = roc / (range_pct + eps)。
      5m 口径下 20d = 5760 根 bar，逐 bar 连续计算。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar（23:55）的值作为日 D 因子值，
      只用 <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。原版分钟版同样无额外
      shift（实时分钟因子），日频口径由框架执行延迟覆盖。
字段映射: close/high/low 直接使用本地 5m klines 同名字段；close==0 置 NaN
      （沿用原版）。
与原版的差异:
  - 原 FACTOR_CHUNK_SIZE=32 分块列循环已去除，整表向量化（语义不变）。
  - 计算精度 float64（原版 float32），数值差异在 1e-7 量级。
  - warmup_bars: 原 (20+1)*1440 分钟 = 21 天 -> ceil(30240/1440)+2 = 23 个自然日；
    最长链 = shift(5760 bars) 与 rolling(5760) 内 prev_close 再 1 根 = 20 天 + 1
    根 bar，23 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volatility_efficiency",
    "author": "wesleywu",
    "level": "daily",
    "category": "volatility",
    "description": "20d ROC divided by 20d mean per-bar relative range "
                   "((high-low)/prev_close), end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "high", "low"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {"window_days": 20, "eps": 1e-12},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    window_bars = p["window_days"] * 288  # 5m: 288 bars/day

    close = data_ctx["close"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")

    close = close.where(close != 0)
    prev_close = close.shift(1)
    base_close = close.shift(window_bars)

    roc = close / base_close - 1.0
    range_pct = ((high - low) / prev_close).rolling(
        window_bars,
        min_periods=window_bars,
    ).mean()

    vol_eff = roc / (range_pct + p["eps"])

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = vol_eff.groupby(vol_eff.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
