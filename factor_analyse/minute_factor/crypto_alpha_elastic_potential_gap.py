"""crypto_alpha_elastic_potential_gap — 本地 5m 数据版（numba → numpy 移植）。

来源: reference/unsubmit/crypto_alpha_elastic_potential_gap.py（原 1 分钟线版本，
      A 股研报"弹力势差"的加密适配版；本版以原版实际执行的 @njit 内核语义为准
      移植，原版未被调用的 pandas 回退实现不采用）。
公式: 日内在 3min K 线上用 ±13 根局部低/高点配对划分上涨趋势段，累计
      上涨趋势总收益 up_ret 与总成交额 up_force；弹性系数 = up_ret / up_force，
      用其过去 20 日均值（shift(1)，仅参考已完成的昨日及之前）乘当日 up_force
      得预期收益，gap = up_ret - 预期收益；对 gap 做日频截面 z-score（ddof=0，
      截面标的数 >= 5），最终因子 = -z 的 20 日滚动 std。
可得性: 日 D 指标用日 D（UTC）全天数据，输出日 = D；框架 D+1 开盘执行。
      日内局部极值的中心 ±13 根窗口属于"日内回看"，日度口径下不构成未来函数
      （README 规则 4，用 numpy 切片实现）；原版最终输出的 shift(1) 为分钟级
      可用性写法，去除（smooth_coeff 的 shift(1) 是公式本身的先验参考，保留）。
字段映射: dollar_volume → quote_volume（资金推动力，同为美元成交额口径）；
      tradable_mask 删除（引擎后置做宇宙掩码）；原环境变量默认值全部固化进
      params（TARGET_TZ=UTC、USE_SESSION_ONLY=0 → 全日 1440 分钟 UTC 日，
      时区/session 机制随之移除）。
与原版的已知差异: (1) SIGNAL_FREQ 原默认 "3min"（1m 聚合为 3min K 线），
      本地 5m 数据下退化为直接使用 5m K 线（resample 语义为恒等），趋势段
      粒度变粗，半径 13 根 5m bar ≈ ±65 分钟（原版 ±39 分钟）；(2) numba 内核
      改写为 numpy 向量化极值检测 + 逐币种前缀和配对循环，数值语义一致；
      (3) 不再做 float32 存储转换；(4) 截面 z-score 基于 ctx 全部列。
warmup: 原 (2*20+3)*1440 分钟 = 43 自然日 → 43 + 2 = 45；公式最长链 =
      20 日弹性系数均值 + 1 日 shift + 20 日 z 波动率窗口 - 1 = 40 自然日。
"""
import warnings

import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_elastic_potential_gap",
    "author": "chatgpt",
    "level": "daily",
    "category": "price_volume_tension",
    "description": "elastic potential gap: -20d rolling std of cross-sectional z of "
                   "(uptrend return - 20d smoothed elasticity * uptrend volume), "
                   "intraday trend pairing on 5m bars",
}

SETTING = {
    "data_needed": ["close", "high", "low", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 45,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "trend_radius": 13,
        "min_trend_bars": 2,
        "min_cs_assets": 5,
    },
    "factor_direction": 1,
}


def _extreme_flags_matrix(arr: np.ndarray, radius: int, want_min: bool) -> np.ndarray:
    """日内 ±radius 局部极值标记（NaN 填充边界 = 原版"边缘用可得 bar"口径）。

    arr 中无效位置须预先置 NaN；nanmin/nanmax 跳过 NaN，与原版 numba 内核
    "窗口内跳过无效 bar" 的语义一致；候选 bar 自身为 NaN 时标记 False。
    """
    n = arr.shape[0]
    flags = np.zeros(arr.shape, dtype=bool)
    if n == 0:
        return flags
    radius = max(int(radius), 0)
    width = 2 * radius + 1
    padded = np.pad(arr, ((radius, radius), (0, 0)), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        extreme = np.nanmin(windows, axis=2) if want_min else np.nanmax(windows, axis=2)
    return np.isfinite(arr) & (arr == extreme)


def _uptrend_totals_one_day(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    force: np.ndarray,
    valid: np.ndarray,
    local_low: np.ndarray,
    local_high: np.ndarray,
    min_trend_bars: int,
) -> tuple[float, float]:
    """单币种单日上涨趋势总收益 / 总成交额（原版 numba 内核语义）。

    上涨趋势起点为局部低点，终点为其后首个满足的局部高点；若更高点前出现
    更低的局部低点则重置起点。段收益为相邻有效 bar 的 log 收益之和，段成交
    额为有效 bar 的 force 之和；均要求 > 0 才计入。
    """
    n = len(close)
    if n < max(min_trend_bars, 2):
        return np.nan, np.nan

    valid_price = (
        valid & np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & (close > 0)
    )
    valid_force = valid & np.isfinite(force) & (force > 0)
    if valid_price.sum() < max(min_trend_bars, 2) or valid_force.sum() < 1:
        return np.nan, np.nan

    # 逐 bar 贡献 + 前缀和，段求和 O(1)（无效 bar 贡献为 0，与 numba 内核一致：
    # 收益贡献要求相邻两根 bar 均 valid，成交额贡献要求本 bar valid 且 force>0）
    log_ret = np.zeros(n)
    both_valid = valid[1:] & valid[:-1]
    log_ret[1:] = np.where(both_valid, np.log(close[1:]) - np.log(close[:-1]), 0.0)
    force_contrib = np.where(valid_force, force, 0.0)
    cum_ret = np.cumsum(log_ret)
    cum_force = np.cumsum(force_contrib)

    total_ret = 0.0
    total_force = 0.0
    start = -1
    for i in range(n):
        if start < 0:
            if local_low[i]:
                start = i
            continue
        if (
            local_low[i]
            and np.isfinite(low[i])
            and np.isfinite(low[start])
            and low[i] <= low[start]
        ):
            start = i
            continue
        if local_high[i] and i > start:
            if high[i] > low[start] and close[i] > close[start]:
                ret_sum = cum_ret[i] - cum_ret[start]
                force_sum = cum_force[i] - cum_force[start]
                if ret_sum > 0.0 and force_sum > 0.0:
                    total_ret += ret_sum
                    total_force += force_sum
            start = -1

    if total_force <= 0.0:
        return np.nan, np.nan
    return total_ret, total_force


def _daily_uptrend_totals(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    force: pd.DataFrame,
    valid: pd.DataFrame,
    radius: int,
    min_trend_bars: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按 UTC 日块计算所有币种的上涨趋势总量（日块互不重叠）。"""
    day_labels = close.index.normalize()
    days = pd.DatetimeIndex(day_labels.unique(), name="date")
    codes = days.get_indexer(day_labels)
    breaks = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(codes)]

    high_v = high.to_numpy(dtype=np.float64, copy=False)
    low_v = low.to_numpy(dtype=np.float64, copy=False)
    close_v = close.to_numpy(dtype=np.float64, copy=False)
    force_v = force.to_numpy(dtype=np.float64, copy=False)
    valid_v = valid.to_numpy(dtype=np.bool_, copy=False)

    n_cols = close.shape[1]
    up_ret = np.full((len(days), n_cols), np.nan)
    up_force = np.full((len(days), n_cols), np.nan)

    for day_i, (s, e) in enumerate(zip(starts, ends)):
        low_masked = np.where(valid_v[s:e] & np.isfinite(low_v[s:e]), low_v[s:e], np.nan)
        high_masked = np.where(valid_v[s:e] & np.isfinite(high_v[s:e]), high_v[s:e], np.nan)
        local_low = _extreme_flags_matrix(low_masked, radius, want_min=True)
        local_high = _extreme_flags_matrix(high_masked, radius, want_min=False)
        for col in range(n_cols):
            ret_sum, force_sum = _uptrend_totals_one_day(
                high_v[s:e, col],
                low_v[s:e, col],
                close_v[s:e, col],
                force_v[s:e, col],
                valid_v[s:e, col],
                local_low[:, col],
                local_high[:, col],
                min_trend_bars,
            )
            up_ret[day_i, col] = ret_sum
            up_force[day_i, col] = force_sum

    return (
        pd.DataFrame(up_ret, index=days, columns=close.columns),
        pd.DataFrame(up_force, index=days, columns=close.columns),
    )


def _cs_zscore(frame: pd.DataFrame, min_assets: int) -> pd.DataFrame:
    count = frame.count(axis=1)
    mean = frame.mean(axis=1, skipna=True)
    std = frame.std(axis=1, skipna=True, ddof=0).replace(0, np.nan)
    z = frame.sub(mean, axis=0).div(std, axis=0)
    return z.where(count >= min_assets)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    force = data_ctx["quote_volume"].astype("float64").clip(lower=0)

    valid = (
        close.notna() & high.notna() & low.notna() & (close > 0) & (force > 0)
    )

    up_ret_daily, up_force_daily = _daily_uptrend_totals(
        high, low, close, force, valid,
        p["trend_radius"], p["min_trend_bars"],
    )

    elastic_coeff = up_ret_daily.div(up_force_daily.where(up_force_daily > 0))
    smooth_coeff = elastic_coeff.rolling(
        p["window_days"], min_periods=p["window_days"]).mean().shift(1)
    expected_ret = smooth_coeff * up_force_daily
    expected_gap = up_ret_daily - expected_ret

    daily_z = _cs_zscore(expected_gap, p["min_cs_assets"])
    factor_daily = -daily_z.rolling(
        p["window_days"], min_periods=p["window_days"]).std()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
