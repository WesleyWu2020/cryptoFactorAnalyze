"""crypto_alpha_price_retail_correlation_divergence — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_price_retail_correlation_divergence.py
      （原 1 分钟线版本）。
公式: 20 日滚动窗口（5760 根 5m bar，要求窗内全部配对有效）内，
      corr_ret_trade = corr(close 收益率, trade_count 变化率)，
      corr_ret_quote = corr(close 收益率, quote_volume 变化率)，
      factor = corr_ret_trade - corr_ret_quote。
      单 bar 口径: ret = close/prev_close - 1（两者均 > eps）；
      trade_chg = trade_count/prev - 1（当期 >= 0 且 prev > eps）；
      quote_chg 同理；任一变量无效则该配对缺失；四个方差均须 > eps。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar 的值作为日 D 因子值，只用
      <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。
字段映射: close/trade_count/quote_volume 直接使用本地 5m klines 同名字段；
      tradable_mask 删除；原环境变量 FACTOR_CHUNK_SIZE=32 已固化进
      params.chunk_size。
已知差异: 原版 @njit 增量协方差核改写为 pandas rolling 求和 + 总体协方差
      公式（cov = E[xy] - E[x]E[y]，与原版一致，非样本 ddof=1），累加由
      float32 改为 float64（仅浮点舍入差异）；有效性/方差护栏口径一致；
      原版无取负，factor_direction=1。
warmup: 原 WARMUP_BARS=28801 分钟（窗口 28800 + 1 根滞后）->
      ceil(28801/1440)+2=23 自然日；公式最长回看 = 5760 根 5m bar + 1 根
      shift = 20 天，23 天满足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_price_retail_correlation_divergence",
    "author": "wesleywu",
    "level": "daily",
    "category": "microstructure",
    "description": "20d rolling corr(ret, trade_count chg) minus corr(ret, "
                   "quote_volume chg), end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "trade_count", "quote_volume"],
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


def _rolling_corr(x: pd.DataFrame, y: pd.DataFrame, window: int, eps: float) -> pd.DataFrame:
    pair_ok = np.isfinite(x) & np.isfinite(y)
    px = x.where(pair_ok)
    py = y.where(pair_ok)

    n = float(window)
    sum_x = px.rolling(window, min_periods=window).sum()
    sum_y = py.rolling(window, min_periods=window).sum()
    sum_x2 = (px * px).rolling(window, min_periods=window).sum()
    sum_y2 = (py * py).rolling(window, min_periods=window).sum()
    sum_xy = (px * py).rolling(window, min_periods=window).sum()

    mean_x = sum_x / n
    mean_y = sum_y / n
    cov = sum_xy / n - mean_x * mean_y
    var_x = sum_x2 / n - mean_x * mean_x
    var_y = sum_y2 / n - mean_y * mean_y

    corr = cov / np.sqrt(var_x * var_y)
    return corr.where((var_x > eps) & (var_y > eps))


def _signal_chunk(close: pd.DataFrame, trade_count: pd.DataFrame,
                  quote_volume: pd.DataFrame, window: int, eps: float) -> pd.DataFrame:
    prev_close = close.shift(1)
    ret = (close / prev_close - 1.0).where((close > eps) & (prev_close > eps))

    prev_trade = trade_count.shift(1)
    trade_chg = (trade_count / prev_trade - 1.0).where(
        (trade_count >= 0.0) & (prev_trade > eps))

    prev_quote = quote_volume.shift(1)
    quote_chg = (quote_volume / prev_quote - 1.0).where(
        (quote_volume >= 0.0) & (prev_quote > eps))

    corr_trade = _rolling_corr(ret, trade_chg, window, eps)
    corr_quote = _rolling_corr(ret, quote_chg, window, eps)
    return corr_trade - corr_quote


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    window = int(p["window_bars"])
    eps = float(p["eps"])
    close = data_ctx["close"].astype("float64")
    trade_count = data_ctx["trade_count"].astype("float64")
    quote_volume = data_ctx["quote_volume"].astype("float64")

    n_cols = close.shape[1]
    chunk = max(int(p["chunk_size"]), 1)
    parts = []
    for c0 in range(0, n_cols, chunk):
        c1 = min(c0 + chunk, n_cols)
        parts.append(_signal_chunk(
            close.iloc[:, c0:c1], trade_count.iloc[:, c0:c1],
            quote_volume.iloc[:, c0:c1], window, eps))
    signal = pd.concat(parts, axis=1)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = signal.groupby(signal.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
