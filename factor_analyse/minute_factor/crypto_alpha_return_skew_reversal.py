"""crypto_alpha_return_skew_reversal — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_return_skew_reversal.py（原 1 分钟线版本，
      含 @njit 核，本地无 numba，按相同数值口径改写为 pandas/numpy 滚动矩）。
公式: 简单收益 r = close/prev_close - 1（close<=eps 或 prev<=eps 记缺失），
      在 W = 20d × 288 根 5m bar 的滚动窗口（要求窗口内全部有效，等价原版
      valid_count == WINDOW_BARS）上取总体矩 m1/m2/m3，
      skew = (m3 - 3*m1*m2 + 2*m1^3) / (m2 - m1^2)^1.5（var <= eps 记缺失），
      signal = -skew；逐 bar 连续信号取每日最后一根 bar（23:55）为日 D 因子值。
可得性: 日 D 值只用 <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。原版无
      日度 shift（逐分钟出值），日频化按"日内连续信号取每日末 bar"规则定日。
字段映射: close 直接使用本地 5m klines 同名字段；tradable_mask 依规则删除。
已知差异: 窗口为 20d×288=5760 根 5m bar（原版 20d×1440=28800 根 1m bar，
      覆盖的日历长度相同）；numpy float64 替代原版 float32 环形缓冲累加，
      数值口径一致仅精度不同；分块/numba 移除，整表向量化。
warmup: 原 WINDOW_BARS+1 = 28801 分钟 → ceil(28801/1440)+2 = 23 天（5m 口径
      需 5761 根 close bar ≈ 20 天 + 1 bar，23 天充足）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_return_skew_reversal",
    "author": "wesleywu",
    "level": "daily",
    "category": "reversal",
    "description": "negative rolling 20d skewness of 5m simple returns "
                   "(full-window population moments), end-of-day value",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {"window_days": 20, "bars_per_day": 288, "eps": 1e-12},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    window_bars = p["window_days"] * p["bars_per_day"]
    eps = p["eps"]

    prev_close = close.shift(1)
    valid = close.notna() & prev_close.notna() & (close > eps) & (prev_close > eps)
    ret = (close / prev_close - 1.0).where(valid)

    roll = ret.rolling(window_bars, min_periods=window_bars)
    mean_ret = roll.mean()
    mean_ret_sq = (ret * ret).rolling(window_bars, min_periods=window_bars).mean()
    mean_ret_cube = (ret ** 3).rolling(window_bars, min_periods=window_bars).mean()

    variance = mean_ret_sq - mean_ret * mean_ret
    third_central_moment = (
        mean_ret_cube
        - 3.0 * mean_ret * mean_ret_sq
        + 2.0 * mean_ret * mean_ret * mean_ret
    )
    denom = variance.where(variance > eps) ** 1.5
    signal = -(third_central_moment / denom)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = signal.groupby(signal.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
