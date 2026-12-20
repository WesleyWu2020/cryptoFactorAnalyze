"""crypto_alpha_volatility_order_flow_efficiency — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volatility_order_flow_efficiency.py
      （原 1 分钟线版本）。
公式: 20 日滚动窗口（5760 根 5m bar）内三个全窗口均值:
      range_mean = mean((high-low)/prev_close)（prev_close > eps），
      trade_count_mean = mean(trade_count)（>= 0 有效），
      avg_trade_size_mean = mean(quote_volume/trade_count)（两者均 > 0 有效）；
      signal = (close/close[20日前] - 1) / (range_mean + eps)
               * (trade_count/(trade_count_mean+eps))
               / ((avg_trade_size/(avg_trade_size_mean+eps)) + eps)。
      护栏: close 与基准 close 均 > eps，三个均值 > eps，当期 avg_trade_size > eps，
      且窗口 5760 根全部有效。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar 的值作为日 D 因子值，只用
      <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。
字段映射: close/high/low/quote_volume/trade_count 直接使用本地 5m klines
      同名字段；tradable_mask 删除；原环境变量 FACTOR_CHUNK_SIZE=32 已固化进
      params.chunk_size。
已知差异: 原版 @njit 核改写为 pandas rolling 向量化，累加由 float32 改为
      float64（仅浮点舍入差异）；有效性/护栏口径与原版逐条一致；原版无取负，
      factor_direction=1。
warmup: 原 WARMUP_BARS=30240 分钟=21 天 -> ceil(30240/1440)+2=23 自然日；
      公式最长回看 = 基准 close 的 shift(5760) 与滚动窗口 [row-5759, row]
      重叠，最深为 5760 根 5m bar = 20 天，23 天满足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volatility_order_flow_efficiency",
    "author": "wesleywu",
    "level": "daily",
    "category": "microstructure",
    "description": "20d volatility-adjusted ROC times order-flow ratio "
                   "(trade_count vs avg trade size), end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "high", "low", "quote_volume", "trade_count"],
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


def _signal_chunk(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame,
                  quote_volume: pd.DataFrame, trade_count: pd.DataFrame,
                  window: int, eps: float) -> pd.DataFrame:
    prev_close = close.shift(1)
    range_pct = ((high - low) / prev_close).where(prev_close > eps)
    valid_trade = trade_count.where(trade_count >= 0.0)
    avg_trade_size = (quote_volume / trade_count).where(
        (quote_volume > 0.0) & (trade_count > 0.0))

    range_mean = range_pct.rolling(window, min_periods=window).mean()
    trade_mean = valid_trade.rolling(window, min_periods=window).mean()
    size_mean = avg_trade_size.rolling(window, min_periods=window).mean()

    base_close = close.shift(window)
    ok = (
        (close > eps) & (base_close > eps)
        & (range_mean > eps) & (trade_mean > eps) & (size_mean > eps)
        & (avg_trade_size > eps) & valid_trade.notna()
    )

    roc = close / base_close - 1.0
    vol_eff = roc / (range_mean + eps)
    trades_ratio = valid_trade / (trade_mean + eps)
    size_ratio = avg_trade_size / (size_mean + eps)
    order_flow = trades_ratio / (size_ratio + eps)
    return (vol_eff * order_flow).where(ok)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    window = int(p["window_bars"])
    eps = float(p["eps"])
    close = data_ctx["close"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    quote_volume = data_ctx["quote_volume"].astype("float64")
    trade_count = data_ctx["trade_count"].astype("float64")

    n_cols = close.shape[1]
    chunk = max(int(p["chunk_size"]), 1)
    parts = []
    for c0 in range(0, n_cols, chunk):
        c1 = min(c0 + chunk, n_cols)
        parts.append(_signal_chunk(
            close.iloc[:, c0:c1], high.iloc[:, c0:c1], low.iloc[:, c0:c1],
            quote_volume.iloc[:, c0:c1], trade_count.iloc[:, c0:c1], window, eps))
    signal = pd.concat(parts, axis=1)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = signal.groupby(signal.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
