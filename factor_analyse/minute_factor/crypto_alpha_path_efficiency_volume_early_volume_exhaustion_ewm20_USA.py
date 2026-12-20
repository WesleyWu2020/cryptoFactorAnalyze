"""crypto_alpha_path_efficiency_volume_early_volume_exhaustion_ewm20_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_path_efficiency_volume_magnitude_USA.py（原 1 分钟线版本）。
公式: 美东 session(08:30–12:00 ET, 左闭) 内 directional_return = session_close/session_open - 1，
      path_efficiency = |dir_ret| / Σ|bar_ret|，volume_confirmation = 1 + clip(
      (log1p(session_volume) - 前20日均值)/前20日std(ddof=0), 0, 3)（先 shift(1) 取先验）；
      raw = |dir_ret| × path_efficiency × volume_confirmation × early_volume_share，
      其中 early_volume_share = 1 - late(10:00–12:00 ET) 成交量占比；日频截面
      z-score 后 ewm(span=20, adjust=False) 平滑。
可得性: session 指标按其最后一根贡献 bar 的 UTC 日定日（该美东日内 session 落在同一
      UTC 日），框架 D+1 开盘执行，无未来函数。原版分钟级的 available_mask
      (total_mins >= 720) 与广播写法是分钟回测的可用性处理，日频框架下由
      "D+1 执行"天然覆盖，故去除；日度链上的 shift(1) 为先验窗口（历史数据），保留。
      注：原版注释提到"取负号输出"但代码实际未取负，此处按代码口径复刻（不取负）。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原 universe=tradable_mask
      删除（引擎后置掩码）；WINDOW_DAYS=20 / SMOOTH_DAYS=20 / min_periods=10 固化进 params。
warmup: 原 (20+1)×1440 分钟 = 21 天 → ceil(21×1440/1440) + 2 = 23 自然日；
      最长链为 shift(1) + rolling(20) = 21 个 session 日，ewm min_periods=1 不增加需求。
已知差异: 1m→5m 使 session 内 bar 数 210→42，path_length 为 5m 收益绝对值之和
      （路径长度口径随采样频率变化，属预期差异）；rolling_corr_2d_nan_safe /
      get_shifted_rolling_corr 按批任务要求原样内联，本因子未调用。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_path_efficiency_volume_early_volume_exhaustion_ewm20_USA",
    "author": "root",
    "level": "daily",
    "category": "path",
    "description": "US-session return magnitude x path efficiency x volume-surprise "
                   "confirmation x early-volume share, daily cs z-score, 20d ewm, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "context_eligible": True,
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "smooth_days": 20,
        "prior_min_periods": 10,
        "target_tz": "America/New_York",
        "session_start": "08:30",
        "session_end": "12:00",
    },
    "factor_direction": 1,
}


def _to_et_index(index: pd.DatetimeIndex, target_tz: str) -> pd.DatetimeIndex:
    if index.tz is None:
        return index.tz_localize("UTC").tz_convert(target_tz)
    return index.tz_convert(target_tz)


def _hhmm_to_minutes(value: str) -> int:
    hour, minute = value.split(":")
    return int(hour) * 60 + int(minute)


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


def cs_zscore_numpy(arr: np.ndarray, eligible: np.ndarray | None = None) -> np.ndarray:
    """Cross-sectional z-score, restricted to the point-in-time eligible pool."""
    arr = np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(arr)
    if eligible is not None:
        valid &= np.asarray(eligible, dtype=bool)
    values = np.where(valid, arr, np.nan)
    mean = np.nanmean(values, axis=1, keepdims=True)
    std = np.nanstd(values, axis=1, keepdims=True)
    std[std <= 1e-12] = np.nan
    return np.where(valid, (arr - mean) / std, np.nan)

def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close_df = data_ctx["close"]
    volume_df = data_ctx["volume"]
    columns = close_df.columns

    days = pd.DatetimeIndex(close_df.index.normalize().unique(), name="date")

    # 1. 转换为美东时间轴
    et_times = _to_et_index(close_df.index, p["target_tz"])
    full_dates = et_times.normalize()
    codes, unique_dates = pd.factorize(full_dates, sort=True)
    num_days = len(unique_dates)
    num_assets = close_df.shape[1]

    # 2. 定位美东时区日内核心交易时段
    total_mins = et_times.hour * 60 + et_times.minute
    session_mask = (total_mins >= _hhmm_to_minutes(p["session_start"])) & (
        total_mins < _hhmm_to_minutes(p["session_end"]))

    if not np.any(session_mask):
        empty = pd.DataFrame(np.nan, index=days, columns=columns)
        empty.index.name, empty.columns.name = "date", None
        return empty

    close_vals = close_df.to_numpy(dtype=np.float32)
    # 对成交量中的 NaN 和负值进行安全的清洗填充
    volume_vals = np.nan_to_num(np.clip(volume_df.to_numpy(dtype=np.float32), 0, None), nan=0.0)

    close_session = close_vals[session_mask]
    volume_session = volume_vals[session_mask]
    session_date_indices = codes[session_mask]

    # 3. 利用 reduceat 算子秒级定位每日首尾 bar 切片位置
    change_idx = np.where(session_date_indices[1:] != session_date_indices[:-1])[0] + 1
    first_indices = np.insert(change_idx, 0, 0)
    last_indices = np.append(change_idx - 1, len(session_date_indices) - 1)

    block_date_indices = session_date_indices[first_indices]

    # 4. 快速提取日内特征块
    open_session_blocks = close_session[first_indices]
    close_session_blocks = close_session[last_indices]
    iv_session_blocks = np.add.reduceat(volume_session, first_indices, axis=0)

    previous_close = np.vstack([np.full((1, num_assets), np.nan, dtype=np.float32), close_session[:-1]])
    bar_abs_return = np.abs(close_session / previous_close - 1.0)
    bar_abs_return[first_indices] = 0.0
    path_length_blocks = np.add.reduceat(
        np.nan_to_num(bar_abs_return, nan=0.0, posinf=0.0, neginf=0.0), first_indices, axis=0)
    session_minutes = total_mins[session_mask].to_numpy()
    late_volume_session = volume_session * (session_minutes[:, None] >= 600)
    late_iv_session_blocks = np.add.reduceat(late_volume_session, first_indices, axis=0)

    # 5. 回填至全局连续日频矩阵（按美东 session 日行）
    open_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    close_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    iv_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    path_length_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)

    open_daily[block_date_indices] = open_session_blocks
    close_daily[block_date_indices] = close_session_blocks
    iv_daily[block_date_indices] = iv_session_blocks
    path_length_daily[block_date_indices] = path_length_blocks
    late_iv_daily = np.full((num_days, num_assets), np.nan, dtype=np.float32)
    late_iv_daily[block_date_indices] = late_iv_session_blocks

    # 6. 构建会话方向、路径效率与历史成交量异常
    with np.errstate(all="ignore"):
        directional_return = close_daily / open_daily - 1.0
        path_efficiency = np.clip(np.abs(directional_return) / path_length_daily, 0.0, 1.0)
        log_volume = pd.DataFrame(np.log1p(iv_daily), index=unique_dates, columns=columns)
        prior_volume = log_volume.shift(1)
        prior_mean = prior_volume.rolling(p["window_days"], min_periods=p["prior_min_periods"]).mean()
        prior_std = prior_volume.rolling(p["window_days"], min_periods=p["prior_min_periods"]).std(ddof=0)
        volume_surprise = ((log_volume - prior_mean) / prior_std).to_numpy(dtype=np.float32)
        volume_confirmation = 1.0 + np.clip(volume_surprise, 0.0, 3.0)
        late_volume_share = np.divide(
            late_iv_daily,
            iv_daily,
            out=np.full_like(iv_daily, np.nan),
            where=iv_daily > 1e-8,
        )
        raw_daily = (np.abs(directional_return) * path_efficiency * volume_confirmation
                     * (1.0 - np.clip(late_volume_share, 0.0, 1.0)))
        eligible_daily = None
        if "__eligible__" in data_ctx:
            eligible_session = data_ctx["__eligible__"].to_numpy(dtype=bool, copy=False)[session_mask]
            eligible_daily = np.zeros((num_days, num_assets), dtype=bool)
            eligible_daily[block_date_indices] = eligible_session[first_indices]
        ranked_daily = cs_zscore_numpy(raw_daily, eligible_daily)
        signal_daily = pd.DataFrame(ranked_daily, index=unique_dates, columns=columns).ewm(
            span=p["smooth_days"], adjust=False, min_periods=1).mean()

    # 7. 重新定日：每个 session 日的指标归到其最后一根贡献 bar 所在的 UTC 日
    session_times = et_times[session_mask]
    last_bar_utc = (
        session_times.to_series().groupby(full_dates[session_mask]).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    signal_daily.index = pd.DatetimeIndex(last_bar_utc.reindex(unique_dates).to_numpy())
    factor_daily = signal_daily.groupby(level=0).last()

    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
