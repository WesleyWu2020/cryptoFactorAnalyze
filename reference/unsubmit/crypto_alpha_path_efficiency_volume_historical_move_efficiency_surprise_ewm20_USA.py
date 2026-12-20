import numpy as np
import pandas as pd

TYPE = "regular"

WINDOW_DAYS = 20
SMOOTH_DAYS = 20
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
TARGET_TZ = "America/New_York"
SESSION_START = "08:30"
SESSION_END = "12:00"

META = {
    "factor_name": "crypto_alpha_path_efficiency_volume_historical_move_efficiency_surprise_ewm20_USA",
    "author": "root",
    "level": "minutes",
    "tag": "usa_session_path_efficiency_volume_historical_move_efficiency_surprise_ewm20",
    "category": "path",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _to_et_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is None:
        return index.tz_localize("UTC").tz_convert(TARGET_TZ)
    return index.tz_convert(TARGET_TZ)


def rolling_corr_2d_nan_safe(X: np.ndarray, Y: np.ndarray, window: int, min_periods: int = 10) -> np.ndarray:
    """
    【核心修复】纯 NumPy 向量化、NaN 免疫的 2D 滚动相关系数算子
    """
    # 1. 提取两张表的交集有效掩码
    valid_mask = (~np.isnan(X)) & (~np.isnan(Y))
    
    # 2. 将无效值(NaN)替换为 0.0，使 cumsum 可以平滑安全滑动，不产生 NaN 传染
    X_clean = np.where(valid_mask, X, 0.0).astype(np.float32)
    Y_clean = np.where(valid_mask, Y, 0.0).astype(np.float32)
    mask_clean = valid_mask.astype(np.float32)
    
    def rolling_sum(arr):
        cum = np.cumsum(np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float32), arr]), axis=0)
        return (cum[window:] - cum[:-window]).astype(np.float32)
    
    # 3. 基于代数恒等式，计算有效观测样本下的各项滚动统计量
    n = rolling_sum(mask_clean)  # 滚动有效天数
    sum_x = rolling_sum(X_clean)
    sum_y = rolling_sum(Y_clean)
    sum_x2 = rolling_sum(X_clean**2)
    sum_y2 = rolling_sum(Y_clean**2)
    sum_xy = rolling_sum(X_clean * Y_clean)
    
    # 4. 严谨计算协方差与方差
    cov = sum_xy - (sum_x * sum_y) / n
    var_x = sum_x2 - (sum_x**2) / n
    var_y = sum_y2 - (sum_y**2) / n
    
    # 5. 防御性处理：防止截断误差或纯零列导致分母为 0
    var_x[var_x <= 1e-12] = np.nan
    var_y[var_y <= 1e-12] = np.nan
    
    corr = cov / np.sqrt(var_x * var_y)
    
    # 6. 约束最小有效观测天数限制，不足则置空
    corr[n < min_periods] = np.nan
    return np.clip(corr, -1.0, 1.0)


def get_shifted_rolling_corr(X: np.ndarray, Y: np.ndarray, window: int) -> np.ndarray:
    """
    计算滚动相关性并无缝后移 1 天，坚决消灭前瞻偏差
    """
    N, M = X.shape
    out = np.full((N, M), np.nan, dtype=np.float32)
    if N <= window:
        return out
    
    # 核心对齐：利用昨日及以前的 W 天数据计算相关性
    corr_core = rolling_corr_2d_nan_safe(X[:-1], Y[:-1], window)
    out[window:] = corr_core
    return out


def cs_zscore_numpy(arr: np.ndarray) -> np.ndarray:
    """纯 NumPy 横截面标准化"""
    mean = np.nanmean(arr, axis=1, keepdims=True)
    std = np.nanstd(arr, axis=1, keepdims=True)
    std[std <= 1e-12] = np.nan
    return (arr - mean) / std


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close_df = data_ctx["close"]
    volume_df = data_ctx["volume"]
    
    # 1. 转换为美东时间轴
    et_times = _to_et_index(close_df.index)
    full_dates = et_times.normalize()
    
    unique_dates, inverse_mapping = np.unique(full_dates, return_inverse=True)
    num_days = len(unique_dates)
    num_assets = close_df.shape[1]
    
    # 2. 定位美东时区日内核心交易时段
    total_mins = et_times.hour * 60 + et_times.minute
    session_mask = (total_mins >= 510) & (total_mins < 720)
    
    if not np.any(session_mask):
        return pd.DataFrame(np.nan, index=close_df.index, columns=close_df.columns, dtype=np.float32)
        
    close_vals = close_df.values.astype(np.float32)
    # 对成交量中的 NaN 和负值进行安全的清洗填充
    volume_vals = np.nan_to_num(np.clip(volume_df.values.astype(np.float32), 0, None), nan=0.0)
    
    close_session = close_vals[session_mask]
    volume_session = volume_vals[session_mask]
    session_date_indices = inverse_mapping[session_mask]
    
    # 3. 利用 reduceat 算子秒级定位每日首尾分钟切片位置
    change_idx = np.where(session_date_indices[1:] != session_date_indices[:-1])[0] + 1
    first_indices = np.insert(change_idx, 0, 0)
    last_indices = np.append(change_idx - 1, len(session_date_indices) - 1)
    
    block_date_indices = session_date_indices[first_indices]
    
    # 4. 快速提取日内特征块
    open_session_blocks = close_session[first_indices]
    close_session_blocks = close_session[last_indices]
    iv_session_blocks = np.add.reduceat(volume_session, first_indices, axis=0)

    previous_close = np.vstack([np.full((1, num_assets), np.nan, dtype=np.float32), close_session[:-1]])
    minute_abs_return = np.abs(close_session / previous_close - 1.0)
    minute_abs_return[first_indices] = 0.0
    path_length_blocks = np.add.reduceat(np.nan_to_num(minute_abs_return, nan=0.0, posinf=0.0, neginf=0.0), first_indices, axis=0)
    
    # 5. 回填至全局连续日频矩阵
    open_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    close_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    iv_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    path_length_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    
    open_daily[block_date_indices] = open_session_blocks
    close_daily[block_date_indices] = close_session_blocks
    iv_daily[block_date_indices] = iv_session_blocks
    path_length_daily[block_date_indices] = path_length_blocks
    
    # 6. 构建会话方向、路径效率与历史成交量异常
    with np.errstate(all="ignore"):
        directional_return = close_daily / open_daily - 1.0
        path_efficiency = np.clip(np.abs(directional_return) / path_length_daily, 0.0, 1.0)
        log_volume = pd.DataFrame(np.log1p(iv_daily))
        prior_volume = log_volume.shift(1)
        prior_mean = prior_volume.rolling(WINDOW_DAYS, min_periods=10).mean()
        prior_std = prior_volume.rolling(WINDOW_DAYS, min_periods=10).std(ddof=0)
        volume_surprise = ((log_volume - prior_mean) / prior_std).to_numpy(dtype=np.float32)
        volume_confirmation = 1.0 + np.clip(volume_surprise, 0.0, 3.0)
        abs_return = np.abs(directional_return)
        prior_move_median = (
            pd.DataFrame(abs_return).shift(1).rolling(WINDOW_DAYS, min_periods=10).median().to_numpy(dtype=np.float32)
        )
        prior_efficiency_median = (
            pd.DataFrame(path_efficiency).shift(1).rolling(WINDOW_DAYS, min_periods=10).median().to_numpy(dtype=np.float32)
        )
        move_surprise = np.divide(
            abs_return, prior_move_median, out=np.full_like(abs_return, np.nan), where=prior_move_median > 1e-8
        )
        efficiency_surprise = np.divide(
            path_efficiency, prior_efficiency_median, out=np.full_like(path_efficiency, np.nan), where=prior_efficiency_median > 1e-8
        )
        raw_daily = np.clip(move_surprise, 0.0, 5.0) * np.clip(efficiency_surprise, 0.0, 5.0) * volume_confirmation
        ranked_daily = cs_zscore_numpy(raw_daily)
        signal_daily = pd.DataFrame(ranked_daily).ewm(span=SMOOTH_DAYS, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)
    
    # 8. 高级索引广播回全量分钟级时轴，并根据 Alpha 反转偏好取负号输出
    final_vals = signal_daily[inverse_mapping]
    available_mask = total_mins >= 720
    final_vals[~available_mask] = np.nan
    final_vals[np.isinf(final_vals)] = np.nan
    
    return pd.DataFrame(final_vals, index=close_df.index, columns=close_df.columns, dtype=np.float32)