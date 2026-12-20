"""crypto_alpha_retail_friction_illiquidity — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_retail_friction_illiquidity.py（原 1 分钟线版本）。
公式: 每根 bar 的摩擦度 friction = |close/prev_close - 1| / (quote_volume + eps)
      * trade_count（要求 close 与 prev_close 均 > eps、quote_volume >= 0、
      trade_count >= 0，否则该 bar 缺失），20 日滚动窗口均值（窗口 5760 根
      5m bar 全部有效才有值）。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar 的值作为日 D 因子值，只用
      <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。
字段映射: close/quote_volume/trade_count 直接使用本地 5m klines 同名字段；
      tradable_mask 删除；原环境变量 FACTOR_CHUNK_SIZE=32 已固化进
      params.chunk_size。
已知差异: 原版 @njit 核改写为 pandas rolling 向量化，累加由 float32 改为
      float64（仅浮点舍入差异）；有效性口径与原版逐条一致；原版无取负，
      factor_direction=1。
warmup: 原 WARMUP_BARS=28801 分钟（窗口 28800 + prev_close 1 根）->
      ceil(28801/1440)+2=23 自然日；公式最长回看 = 5760 根 5m bar + 1 根
      shift = 20 天，23 天满足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_retail_friction_illiquidity",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "20d mean of per-bar friction |ret|/(quote_volume+eps)*trade_count, "
                   "end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "quote_volume", "trade_count"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {
        "window_bars": 5760,
        "eps": 1e-12,
        "chunk_size": 32,
    },
    "factor_direction": 1,
}


def _signal_chunk(close: pd.DataFrame, quote_volume: pd.DataFrame,
                  trade_count: pd.DataFrame, window: int, eps: float) -> pd.DataFrame:
    prev_close = close.shift(1)
    valid = (close > eps) & (prev_close > eps) & (quote_volume >= 0.0) & (trade_count >= 0.0)
    ret_abs = (close / prev_close - 1.0).abs()
    friction = (ret_abs / (quote_volume + eps) * trade_count).where(valid)
    return friction.rolling(window, min_periods=window).mean()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    window = int(p["window_bars"])
    eps = float(p["eps"])
    close = data_ctx["close"].astype("float64")
    quote_volume = data_ctx["quote_volume"].astype("float64")
    trade_count = data_ctx["trade_count"].astype("float64")

    n_cols = close.shape[1]
    chunk = max(int(p["chunk_size"]), 1)
    parts = []
    for c0 in range(0, n_cols, chunk):
        c1 = min(c0 + chunk, n_cols)
        parts.append(_signal_chunk(
            close.iloc[:, c0:c1], quote_volume.iloc[:, c0:c1],
            trade_count.iloc[:, c0:c1], window, eps))
    signal = pd.concat(parts, axis=1)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = signal.groupby(signal.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
