"""crypto_alpha_retail_activity_divergence — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_retail_activity_divergence.py（原 1 分钟线版本）。
公式: 20 日滚动窗口内 trade_count 与 quote_volume 各自的全窗口均值
      （窗口内任一 bar 无效则该时点无值），对两个均值做截面 pct rank
      （average 法），factor = rank(trade_count_ma) - rank(quote_volume_ma)。
      5m 口径下窗口 = 20*288 = 5760 根。
可得性: 逐 5m bar 连续计算，取每日最后一根 bar 的值作为日 D 因子值，只用
      <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。截面 rank 按改造规则
      从分钟截面改为日频截面（axis=1）。
字段映射: trade_count/quote_volume 直接使用本地 5m klines 同名字段；
      tradable_mask 删除（引擎做宇宙掩码）；原环境变量 FACTOR_CHUNK_SIZE=32
      已固化进 params.chunk_size。
已知差异: 原版 @njit 核改写为 pandas rolling 向量化，累加由 float32 改为
      float64（仅浮点舍入差异）；无效值口径一致（NaN 或 <0 视为缺失，要求
      窗口 5760 根全部有效）；截面 rank 在日频输出上计算。
warmup: 原 WARMUP_BARS=28800 分钟=20 天 -> ceil(28800/1440)+2=22 自然日；
      公式最长回看 = 5760 根 5m bar = 20 天，22 天满足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_retail_activity_divergence",
    "author": "wesleywu",
    "level": "daily",
    "category": "microstructure",
    "description": "divergence between cross-sectional pct ranks of 20d rolling "
                   "mean trade_count and quote_volume, end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["trade_count", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 22,
    "preprocessing": "none",
    "params": {
        "window_bars": 5760,
        "chunk_size": 32,
    },
    "factor_direction": 1,
}


def _rolling_mean_chunk(values: pd.DataFrame, window: int) -> pd.DataFrame:
    valid = values.where(values >= 0.0)
    return valid.rolling(window, min_periods=window).mean()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    window = int(p["window_bars"])
    trade_count = data_ctx["trade_count"].astype("float64")
    quote_volume = data_ctx["quote_volume"].astype("float64")

    n_cols = trade_count.shape[1]
    chunk = max(int(p["chunk_size"]), 1)
    trade_ma_parts, quote_ma_parts = [], []
    for c0 in range(0, n_cols, chunk):
        c1 = min(c0 + chunk, n_cols)
        trade_ma_parts.append(_rolling_mean_chunk(trade_count.iloc[:, c0:c1], window))
        quote_ma_parts.append(_rolling_mean_chunk(quote_volume.iloc[:, c0:c1], window))
    trade_ma = pd.concat(trade_ma_parts, axis=1)
    quote_ma = pd.concat(quote_ma_parts, axis=1)

    days = pd.DatetimeIndex(trade_count.index.normalize().unique(), name="date")
    trade_daily = trade_ma.groupby(trade_ma.index.normalize()).last().reindex(days)
    quote_daily = quote_ma.groupby(quote_ma.index.normalize()).last().reindex(days)

    trade_rank = trade_daily.replace([np.inf, -np.inf], np.nan).rank(
        axis=1, pct=True, method="average")
    quote_rank = quote_daily.replace([np.inf, -np.inf], np.nan).rank(
        axis=1, pct=True, method="average")
    factor = trade_rank - quote_rank
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
