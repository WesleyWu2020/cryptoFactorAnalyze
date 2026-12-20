"""crypto_alpha_retail_fomo_ratio — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_retail_fomo_ratio.py（原 1 分钟线版本）。
公式: 20 日滚动窗口内，fomo_trade = trade_count 若 close > 前一根 close 否则 0
      （close 缺失视为条件不成立；trade_count 无效则该 bar 整体缺失），
      signal = sum(fomo_trade) / (sum(trade_count) + eps)，最终输出 -signal。
      要求窗口 5760 根（20*288）bar 的 trade_count 全部有效，且 sum(trade_count) > eps。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar 的值作为日 D 因子值，只用
      <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。
字段映射: close/trade_count 直接使用本地 5m klines 同名字段；tradable_mask
      删除；原环境变量 FACTOR_CHUNK_SIZE=32 已固化进 params.chunk_size。
已知差异: 原版 @njit 核改写为 pandas rolling 向量化，累加由 float32 改为
      float64（仅浮点舍入差异）；NaN/有效性口径与原版逐条一致；保留原版
      末尾取负（return -factor），factor_direction=1。
warmup: 原 WARMUP_BARS=28800 分钟=20 天 -> ceil(28800/1440)+2=22 自然日；
      公式最长回看 = 5760 根 5m bar + 1 根 shift = 20 天，22 天满足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_retail_fomo_ratio",
    "author": "wesleywu",
    "level": "daily",
    "category": "microstructure",
    "description": "negative 20d ratio of up-bar trade_count to total trade_count "
                   "(retail FOMO proxy), end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "trade_count"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 22,
    "preprocessing": "none",
    "params": {
        "window_bars": 5760,
        "eps": 1e-12,
        "chunk_size": 32,
    },
    "factor_direction": 1,
}


def _signal_chunk(close: pd.DataFrame, trade_count: pd.DataFrame,
                  window: int, eps: float) -> pd.DataFrame:
    total_trade = trade_count.where(trade_count >= 0.0)
    up = close > close.shift(1)
    fomo_trade = total_trade * up.astype("float64")

    total_sum = total_trade.rolling(window, min_periods=window).sum()
    fomo_sum = fomo_trade.rolling(window, min_periods=window).sum()

    signal = (fomo_sum / (total_sum + eps)).where(total_sum > eps)
    return signal


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    window = int(p["window_bars"])
    eps = float(p["eps"])
    close = data_ctx["close"].astype("float64")
    trade_count = data_ctx["trade_count"].astype("float64")

    n_cols = close.shape[1]
    chunk = max(int(p["chunk_size"]), 1)
    parts = []
    for c0 in range(0, n_cols, chunk):
        c1 = min(c0 + chunk, n_cols)
        parts.append(_signal_chunk(
            close.iloc[:, c0:c1], trade_count.iloc[:, c0:c1], window, eps))
    signal = pd.concat(parts, axis=1)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = (-signal).groupby(signal.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
