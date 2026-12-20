"""crypto_alpha_price_ridge_minute_return — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_price_ridge_minute_return.py（原 1 分钟线版本）。
公式: 逐 bar 收益 ret = close.pct_change()（close<=0 置 NaN）；
      amplitude=(high-low)/close，jump = amplitude > 当日 amplitude 样本
      std(ddof=1) * 1.0；price_ridge = jump 且相邻 bar 至少一侧同为 jump 且
      与两侧 bar 价格区间完全分离（gap）；日度值 = 当日 ridge bar 收益之和；
      factor = -20 日滚动和。
可得性: UTC 日 D 指标用日 D 全天 288 根 bar，输出日 = 数据日 D，框架 D+1
      开盘执行，无未来函数。原版的 rolling(W).shift(1) 分钟级可用性写法由
      框架执行延迟天然覆盖，故去除（保留 rolling(W)，按数据日定日）；日内
      邻居比较用 numpy 切片实现（日度口径下日内回看合规，不用 shift(-k)）。
字段映射: high/low/close 直接使用本地 5m klines 同名字段；tradable_mask 删除；
      原环境变量 FACTOR_* 默认值已固化进 params；ThreadPoolExecutor/gc 分块
      按改造规则移除（纯 numpy 向量化）。
warmup: 原 (20+1)*1440 分钟 → ceil(21)+2 = 23 自然日；rolling(20, full) 首个
      有效值需 20 个日度值，23 日覆盖。
已知差异: 5m 口径下当日 std/ridge 判定与 bar 收益基于 288 根 bar（原 1440
      根），属预期差异；全程 float64（原版部分 float32）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_price_ridge_minute_return",
    "author": "wesleywu",
    "level": "daily",
    "category": "price_structure",
    "description": "negative 20d rolling sum of daily summed bar returns at "
                   "price-ridge bars (amplitude > 1x intraday std, gapped vs "
                   "neighbors), from 5m bars",
}

SETTING = {
    "data_needed": ["high", "low", "close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {"window_days": 20, "jump_std_mult": 1.0},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    close = data_ctx["close"].astype("float64")

    day_index = close.index.normalize()

    safe_close = close.where(np.isfinite(close) & (close > 0))
    returns = safe_close.pct_change()

    high_arr = high.to_numpy(dtype="float64")
    low_arr = low.to_numpy(dtype="float64")
    close_arr = close.to_numpy(dtype="float64")
    valid_arr = (
        np.isfinite(high_arr) & np.isfinite(low_arr) & np.isfinite(close_arr)
        & (high_arr > 0) & (low_arr > 0) & (close_arr > 0)
        & (high_arr >= low_arr)
    )
    valid = pd.DataFrame(valid_arr, index=close.index, columns=close.columns)
    amplitude = ((high - low) / close).where(valid)
    amp_std = amplitude.groupby(day_index).transform("std")
    jump = amplitude.gt(amp_std * p["jump_std_mult"]).to_numpy(dtype=bool)

    codes = pd.factorize(day_index)[0]
    prev_same = np.empty(len(codes), dtype=bool)
    next_same = np.empty(len(codes), dtype=bool)
    prev_same[0] = False
    next_same[-1] = False
    prev_same[1:] = codes[1:] == codes[:-1]
    next_same[:-1] = codes[:-1] == codes[1:]
    prev_same_2d = prev_same[:, None]
    next_same_2d = next_same[:, None]

    n_cols = jump.shape[1]
    false_row = np.zeros((1, n_cols), dtype=bool)
    nan_row = np.full((1, n_cols), np.nan)
    prev_jump = np.vstack([false_row, jump[:-1]]) & prev_same_2d
    next_jump = np.vstack([jump[1:], false_row]) & next_same_2d
    prev_valid = np.vstack([false_row, valid_arr[:-1]]) & prev_same_2d
    next_valid = np.vstack([valid_arr[1:], false_row]) & next_same_2d
    prev_high = np.vstack([nan_row, high_arr[:-1]])
    next_high = np.vstack([high_arr[1:], nan_row])
    prev_low = np.vstack([nan_row, low_arr[:-1]])
    next_low = np.vstack([low_arr[1:], nan_row])

    gap = prev_valid & next_valid & ((prev_high < next_low) | (next_high < prev_low))
    price_ridge = jump & (prev_jump | next_jump) & gap

    ridge = pd.DataFrame(price_ridge, index=close.index, columns=close.columns)
    ridge_return = returns.where(ridge, 0.0)
    daily_return = ridge_return.groupby(day_index).sum()
    daily_valid = valid.groupby(day_index).sum()
    daily_return = daily_return.where(daily_valid > 0)
    factor_daily = -daily_return.rolling(
        p["window_days"], min_periods=p["window_days"]).sum()

    days = pd.DatetimeIndex(day_index.unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
