"""crypto_alpha_price_ridge_interval_skew — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_price_ridge_interval_skew.py（原 1 分钟线版本）。
公式: amplitude=(high-low)/close，jump = amplitude > 当日 amplitude 样本
      std(ddof=1) * 1.0；price_ridge = jump 且相邻 bar 至少一侧同为 jump 且
      与两侧 bar 价格区间完全分离（gap）；日度值 = 当日相邻同天 ridge 间隔
      （bar 数差）的样本偏度（>=2 个间隔即 >=3 个 ridge 才出值，间隔方差
      <=1e-12 时记 0）；factor = -20 日滚动均值。
可得性: UTC 日 D 指标用日 D 全天 288 根 bar，输出日 = 数据日 D，框架 D+1
      开盘执行，无未来函数。原版的 rolling(W).shift(1) 分钟级可用性写法由
      框架执行延迟天然覆盖，故去除（保留 rolling(W)，按数据日定日）；日内
      邻居比较与 ridge 间隔用 numpy 切片实现（日度口径下日内回看合规，
      不用 shift(-k)）。
字段映射: high/low/close 直接使用本地 5m klines 同名字段；tradable_mask 删除；
      原环境变量 FACTOR_* 默认值已固化进 params；ThreadPoolExecutor/gc 分块
      按改造规则移除（逐列纯 numpy 循环，口径不变）。
warmup: 原 (20+1)*1440 分钟 → ceil(21)+2 = 23 自然日；rolling(20, full) 首个
      有效值需 20 个日度值，23 日覆盖。
已知差异: 5m 口径下 ridge 判定基于 288 根 bar（原 1440 根），间隔以 5 分钟
      bar 为单位（原 1 分钟）；偏度对间隔的线性缩放不变、1e-12 方差阈值
      两侧分支行为一致（间隔恒定时方差同为 0），故公式口径一致、数值随
      数据频率变化属预期差异；全程 float64（原版部分 float32）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_price_ridge_interval_skew",
    "author": "wesleywu",
    "level": "daily",
    "category": "price_structure",
    "description": "negative 20d rolling mean of daily skewness of intervals "
                   "between same-day price-ridge bars (amplitude > 1x intraday "
                   "std, gapped vs neighbors), from 5m bars",
}

SETTING = {
    "data_needed": ["high", "low", "close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {"window_days": 20, "jump_std_mult": 1.0, "var_eps": 1e-12},
    "factor_direction": 1,
}


def _daily_interval_skew_column(
    ridge: np.ndarray, codes: np.ndarray, n_days: int, var_eps: float
) -> np.ndarray:
    """Per-day skew of intervals between consecutive same-day ridge bars."""
    out = np.full(n_days, np.nan, dtype="float64")
    ridge_idx = np.flatnonzero(ridge)
    if len(ridge_idx) < 3:
        return out
    ridge_codes = codes[ridge_idx]
    same_day = ridge_codes[1:] == ridge_codes[:-1]
    if not same_day.any():
        return out
    intervals = np.diff(ridge_idx).astype("float64")[same_day]
    interval_days = ridge_codes[1:][same_day]

    cnt = np.bincount(interval_days, minlength=n_days).astype("float64")
    enough = cnt >= 2
    if not enough.any():
        return out
    s1 = np.bincount(interval_days, weights=intervals, minlength=n_days)
    s2 = np.bincount(interval_days, weights=intervals ** 2, minlength=n_days)
    s3 = np.bincount(interval_days, weights=intervals ** 3, minlength=n_days)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt
        variance = s2 / cnt - mean ** 2
        m3 = s3 / cnt - 3.0 * mean * (s2 / cnt) + 2.0 * mean ** 3
        skew = np.where(
            enough & (variance > var_eps),
            m3 / variance ** 1.5,
            np.where(enough & (variance <= var_eps), 0.0, np.nan),
        )
    out[:] = skew
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    close = data_ctx["close"].astype("float64")

    day_index = close.index.normalize()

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

    days = pd.DatetimeIndex(day_index.unique(), name="date")
    codes = pd.factorize(day_index)[0]
    n_days = len(days)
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

    daily_skew = pd.DataFrame(
        np.nan, index=days, columns=close.columns, dtype="float64")
    for j, col in enumerate(close.columns):
        daily_skew.iloc[:, j] = _daily_interval_skew_column(
            price_ridge[:, j], codes, n_days, p["var_eps"])

    factor_daily = -daily_skew.rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
