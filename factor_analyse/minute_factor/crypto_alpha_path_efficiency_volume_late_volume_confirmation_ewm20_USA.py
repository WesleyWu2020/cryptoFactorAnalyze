"""crypto_alpha_path_efficiency_volume_late_volume_confirmation_ewm20_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_path_efficiency_volume_late_volume_confirmation_ewm20_USA.py
      （原 1 分钟线版本）。
公式: 美东 session(08:30–12:00 ET) 内 directional_return = 末根/首根 close - 1，
      path_efficiency = |dir_ret| / Σ|bar 收益|，volume_confirmation = 1+clip(
      log 成交量相对前 20 日均值/方差的 z, 0, 3)；raw = |dir_ret| × path_efficiency
      × volume_confirmation × clip(晚段(10:00–12:00 ET) 成交量占比, 0, 1)；
      日频截面 cs_zscore 后 ewm(span=20)。
可得性: session 指标按最后一根贡献 bar（11:55 ET）所在 UTC 日定日（该 session
      落在同一 UTC 日），框架 D+1 开盘执行，无未来函数。原版把信号广播到分钟并
      限当日 12:00 ET 后可见；日频框架的 D+1 执行比其更保守，故去除分钟级
      broadcast 与 available 掩码。日频 shift(1)+rolling 只引用 ≤D-1 的已完成
      日度序列。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原版无环境变量，
      模块常量（WINDOW_DAYS=20、SMOOTH_DAYS=20、session 边界、晚段起点 10:00 ET）
      已固化进 params。
已知差异: 路径长度由 5m bar 收益聚合（原版 1m），数值口径随 bar 尺寸变化；
      全程 float64（原版 float32）；截面标准化从分钟截面改为日频截面（语义不变）。
warmup: 原 warmup = 21×1440 分钟 = 21 自然日 → 21+2 = 23；最长回看链为
      shift(1)+rolling(20, min_periods=10)，第 11 个 session 日起有值，23 日充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_path_efficiency_volume_late_volume_confirmation_ewm20_USA",
    "author": "root",
    "level": "daily",
    "category": "path",
    "description": "US-session (08:30-12:00 ET) path-efficiency move weighted by volume "
                   "surprise and late-session (10:00-12:00 ET) volume share, "
                   "daily cs-zscore + ewm20, from 5m bars",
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
        "min_periods": 10,
        "target_tz": "America/New_York",
        "session_start": "08:30",
        "session_end": "12:00",
        "late_start": "10:00",
    },
    "factor_direction": 1,
}


def _hhmm_to_minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _session_daily_blocks(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    p: dict,
    eligible: pd.DataFrame | None = None,
) -> dict | None:
    """Slice the ET session and aggregate per-session-day blocks (float64).

    Each session day is re-dated to the UTC day of its last contributing bar
    (08:30-12:00 ET always lands on the same UTC date).
    """
    et_times = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    unique_dates, inverse = np.unique(et_times.normalize(), return_inverse=True)
    num_days, num_assets = len(unique_dates), close.shape[1]

    total_mins = et_times.hour * 60 + et_times.minute
    session_mask = (total_mins >= _hhmm_to_minutes(p["session_start"])) & (
        total_mins < _hhmm_to_minutes(p["session_end"]))
    if not np.any(session_mask):
        return None

    close_vals = close.to_numpy(dtype=np.float64)
    volume_vals = np.nan_to_num(
        np.clip(volume.to_numpy(dtype=np.float64), 0.0, None), nan=0.0)
    close_session = close_vals[session_mask]
    volume_session = volume_vals[session_mask]
    session_dates = inverse[session_mask]

    change_idx = np.where(session_dates[1:] != session_dates[:-1])[0] + 1
    first_idx = np.insert(change_idx, 0, 0)
    last_idx = np.append(change_idx - 1, len(session_dates) - 1)
    block_days = session_dates[first_idx]
    eligible_daily = None
    if eligible is not None:
        eligible_session = eligible.to_numpy(dtype=bool, copy=False)[session_mask]
        eligible_daily = np.zeros((num_days, num_assets), dtype=bool)
        eligible_daily[block_days] = eligible_session[first_idx]

    prev_close = np.vstack([np.full((1, num_assets), np.nan), close_session[:-1]])
    bar_abs_return = np.abs(close_session / prev_close - 1.0)
    bar_abs_return[first_idx] = 0.0
    clean_abs_return = np.nan_to_num(bar_abs_return, nan=0.0, posinf=0.0, neginf=0.0)

    open_daily = np.full((num_days, num_assets), np.nan)
    close_daily = np.full((num_days, num_assets), np.nan)
    iv_daily = np.full((num_days, num_assets), np.nan)
    path_length_daily = np.full((num_days, num_assets), np.nan)
    open_daily[block_days] = close_session[first_idx]
    close_daily[block_days] = close_session[last_idx]
    iv_daily[block_days] = np.add.reduceat(volume_session, first_idx, axis=0)
    path_length_daily[block_days] = np.add.reduceat(clean_abs_return, first_idx, axis=0)

    # Signal arrays are indexed on every observed ET calendar day, including
    # days without session bars (which remain all-NaN). Map that complete axis
    # to UTC dates so the value matrix and output index have identical length.
    block_utc_days = (
        pd.DatetimeIndex(unique_dates).tz_convert("UTC")
        .tz_localize(None).normalize())
    return {
        "open": open_daily,
        "close": close_daily,
        "iv": iv_daily,
        "path_length": path_length_daily,
        "eligible": eligible_daily,
        "block_days": block_days,
        "first_idx": first_idx,
        "volume_session": volume_session,
        "session_minutes": total_mins[session_mask].to_numpy(),
        "clean_abs_return": clean_abs_return,
        "block_utc_days": block_utc_days,
    }


def _volume_confirmation(iv_daily: np.ndarray, window_days: int, min_periods: int) -> np.ndarray:
    """1 + clip(z-score of log session volume vs prior-window stats, 0, 3).

    Prior stats use shift(1): only completed days <= D-1 enter.
    """
    log_volume = pd.DataFrame(np.log1p(iv_daily))
    prior_volume = log_volume.shift(1)
    prior_mean = prior_volume.rolling(window_days, min_periods=min_periods).mean()
    prior_std = prior_volume.rolling(window_days, min_periods=min_periods).std(ddof=0)
    surprise = ((log_volume - prior_mean) / prior_std).to_numpy(dtype=np.float64)
    return 1.0 + np.clip(surprise, 0.0, 3.0)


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


def _ewm_smooth(daily: np.ndarray, span: int) -> np.ndarray:
    return (pd.DataFrame(daily)
            .ewm(span=span, adjust=False, min_periods=1).mean()
            .to_numpy(dtype=np.float64))


def _all_nan_frame(days: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    factor = pd.DataFrame(np.nan, index=days, columns=columns)
    factor.index.name, factor.columns.name = "date", None
    return factor


def _to_daily_frame(signal_daily: np.ndarray, block_utc_days: pd.DatetimeIndex,
                    days: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    frame = pd.DataFrame(signal_daily, index=block_utc_days, columns=columns)
    factor = frame.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"]
    volume = data_ctx["volume"]
    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")

    blocks = _session_daily_blocks(close, volume, p, data_ctx.get("__eligible__"))
    if blocks is None:
        return _all_nan_frame(days, close.columns)

    with np.errstate(all="ignore"):
        directional_return = blocks["close"] / blocks["open"] - 1.0
        path_efficiency = np.clip(
            np.abs(directional_return) / blocks["path_length"], 0.0, 1.0)
        volume_confirmation = _volume_confirmation(
            blocks["iv"], p["window_days"], p["min_periods"])
        late_volume = blocks["volume_session"] * (
            blocks["session_minutes"][:, None] >= _hhmm_to_minutes(p["late_start"]))
        late_iv_daily = np.full_like(blocks["iv"], np.nan)
        late_iv_daily[blocks["block_days"]] = np.add.reduceat(
            late_volume, blocks["first_idx"], axis=0)
        late_share = np.divide(
            late_iv_daily, blocks["iv"],
            out=np.full_like(blocks["iv"], np.nan), where=blocks["iv"] > 1e-8)
        raw_daily = (np.abs(directional_return) * path_efficiency
                     * volume_confirmation * np.clip(late_share, 0.0, 1.0))
        ranked_daily = cs_zscore_numpy(raw_daily, blocks["eligible"])
        signal_daily = _ewm_smooth(ranked_daily, p["smooth_days"])

    return _to_daily_frame(signal_daily, blocks["block_utc_days"], days, close.columns)
