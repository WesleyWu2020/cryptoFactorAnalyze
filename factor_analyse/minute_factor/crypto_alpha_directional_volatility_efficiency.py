"""crypto_alpha_directional_volatility_efficiency — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_directional_volatility_efficiency.py
      （原 1 分钟线版本，numba 核已改写为向量化 rolling，口径一致）。
公式: up_vol = (high - open)/open、down_vol = (open - low)/open（open==0 或任一
      输入缺失则当根无效）；20d 窗口（5m 下 5760 根 bar）内 up/down 均值要求
      窗口内每根都有效；up_roc = (high - open.shift(20d))/open.shift(20d)，
      down_roc = (open.shift(20d) - low)/open.shift(20d)；
      signal = up_roc/(up_mean + eps) - down_roc/(down_mean + eps)，逐 bar 连续计算。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar（23:55）的值作为日 D 因子值，
      只用 <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。原版分钟版无额外 shift。
字段映射: open/high/low 直接使用本地 5m klines 同名字段。
与原版的差异:
  - @njit 环形缓冲区核改写为 pandas rolling(window, min_periods=window).mean()：
    原版 row r 的窗口恰为 r-W+1..r 共 W 根且要求 W 根全有效（up_count==W 且
    down_count==W；up/down 有效掩码相同），rolling min_periods=W 完全等价；
    base_open = open[r-W] 等价于 shift(W)。
  - 原 FACTOR_CHUNK_SIZE=32 分块列循环已去除，整表向量化（语义不变）。
  - 计算精度 float64（原版 float32 输入 + float64 累加），数值差异在 1e-7 量级。
  - warmup_bars: 原 (20+1)*1440 分钟 = 21 天 -> ceil(30240/1440)+2 = 23 个自然日；
    最长链 = shift(5760 bars) + 当根 = 20 天 + 1 根 bar，23 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_directional_volatility_efficiency",
    "author": "wesleywu",
    "level": "daily",
    "category": "volatility",
    "description": "20d up-ROC per unit mean up-move minus down-ROC per unit "
                   "mean down-move (directional volatility efficiency), "
                   "end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["open", "high", "low"],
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

    open_ = data_ctx["open"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")

    open_nz = open_.where(open_ != 0)
    up_vol = (high - open_nz) / open_nz
    down_vol = (open_nz - low) / open_nz

    # 原版要求窗口内 W 根全部有效（up_count==window 且 down_count==window）
    up_mean = up_vol.rolling(window_bars, min_periods=window_bars).mean()
    down_mean = down_vol.rolling(window_bars, min_periods=window_bars).mean()

    base_open = open_nz.shift(window_bars)
    up_roc = (high - base_open) / base_open
    down_roc = (base_open - low) / base_open

    signal = (up_roc / (up_mean + p["eps"])) - (down_roc / (down_mean + p["eps"]))

    days = pd.DatetimeIndex(open_.index.normalize().unique(), name="date")
    factor = signal.groupby(signal.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
