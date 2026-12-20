"""crypto_alpha_bias_neutralized_zscore — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_bias_neutralized_zscore.py（原 1 分钟线版本）。
公式: raw = -(close - WMA) / std，其中 WMA 为 (20,40,60,90,120) 日均线按
      exp(-0.3*i) 归一化加权的指数加权多周期均线（全部窗口有效才出值），
      std 为 120 日滚动标准差（min_periods=1 日）；随后对每个截面将 raw 对
      log1p(dollar_volume) 做横截面回归取残差，最终输出 = -残差。
可得性: 逐 5m bar 连续计算（rolling 窗口仅含 <= t 数据），取每日最后一根
      bar（23:55）的中性化残差作为日 D 因子值；框架 D+1 开盘执行，无未来函数。
字段映射: dollar_volume → quote_volume（同为美元成交额口径）；tradable_mask
      删除（引擎后置做宇宙掩码）；原环境变量 FACTOR_CHUNK_SIZE 仅为分块参数，
      本版去除分块直接向量化。
warmup: 原 120*1440 分钟 = 120 自然日 → 120 + 2 = 122；公式最长链即 120 日
      MA/std 窗口（std 的 min_periods=288 根 5m bar = 1 日，不构成更长约束）。
与原版的已知差异: (1) 中性化在每个 5m 截面上进行后再取日末值，与"日末截面
      中性化"数值等价（逐行操作可交换）；(2) 原版 float32 存储转换去除，
      全程 float64；(3) 横截面基于 ctx 全部列（引擎随后再按宇宙掩码）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_bias_neutralized_zscore",
    "author": "wesleywu",
    "level": "daily",
    "category": "reversal",
    "description": "dollar-volume-neutralized bias z-score: -(close - exp-weighted "
                   "20/40/60/90/120d MA)/120d std, cross-sectional residual vs "
                   "log1p(quote_volume), end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 122,
    "preprocessing": "none",
    "params": {
        "ma_windows_days": (20, 40, 60, 90, 120),
        "ma_weight_decay": 0.3,
        "std_window_days": 120,
        "std_min_bars": 288,
        "bars_per_day": 288,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    qv = data_ctx["quote_volume"].astype("float64")

    bars_per_day = p["bars_per_day"]
    ma_windows = tuple(days * bars_per_day for days in p["ma_windows_days"])
    weights = np.exp(-p["ma_weight_decay"] * np.arange(len(ma_windows)))
    weights /= weights.sum()

    # 指数加权多周期均线：仅在所有 MA 窗口都有效时输出（等价于原版
    # weighted_sum / valid_weight_sum 且 valid.all 的口径，因为权重和为 1）。
    weighted = np.zeros(close.shape)
    valid_all = np.ones(close.shape, dtype=bool)
    for window, weight in zip(ma_windows, weights):
        ma = close.rolling(window, min_periods=window).mean().to_numpy(
            dtype=np.float64, copy=False)
        ok = np.isfinite(ma)
        valid_all &= ok
        weighted += np.where(ok, ma * weight, 0.0)
    mean = pd.DataFrame(
        np.where(valid_all, weighted, np.nan),
        index=close.index,
        columns=close.columns,
    )

    std = close.rolling(
        p["std_window_days"] * bars_per_day,
        min_periods=p["std_min_bars"],
    ).std().replace(0, np.nan)
    raw = -(close - mean) / std

    # 逐 5m 截面对 log1p(quote_volume) 回归取残差并取负
    x = np.log1p(qv.clip(lower=0))
    mean_x = x.mean(axis=1)
    mean_y = raw.mean(axis=1)
    dev_x = x.sub(mean_x, axis=0)
    dev_y = raw.sub(mean_y, axis=0)
    cov_xy = (dev_x * dev_y).mean(axis=1)
    var_x = (dev_x ** 2).mean(axis=1).replace(0, np.nan)
    beta = cov_xy / var_x
    neutralized = -dev_y.sub(dev_x.mul(beta, axis=0))

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = neutralized.groupby(neutralized.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
