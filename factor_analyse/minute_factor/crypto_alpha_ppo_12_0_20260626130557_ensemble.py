"""crypto_alpha_ppo_12_0_20260626130557_ensemble — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_ppo_12_0_20260626130557_ensemble.py
      （PPO 手工集成，原 level="days" 已为日频口径）。
公式: factor = 0.5*cum_return - 0.5*logvolume_intraday_std_20d
             + 0.25*price_peak_minutes_30d
      cum_return = 日收益(clip[-0.5,5]) 的累乘（NaN 按 1.0 处理）；
      logvolume_intraday_std_20d = 日内 log(volume) 截面 std(ddof=0) 的 20 日均值；
      price_peak_minutes_30d = -(日内振幅突增孤立 bar 计数的 30 日滚动和)。
可得性: 全部为日 D 全天数据聚合的日度指标，输出日 = 数据最后一日 D；
      框架 D+1 开盘执行。原版各分量末尾的 shift(1) 是分钟级回测的可用性
      写法，日频框架下由执行延迟天然覆盖，故去除（README 规则 1）。
      日内峰值检测用 numpy 相邻切片（允许日内回看，日 D 出值、D+1 执行）。
字段映射: close/high/low/volume 直接使用本地 5m klines 同名字段；
      原版 tradable_mask 按要求删除，仅保留 NaN 传播（原版在 tradable_mask
      缺失时的回退路径本就不加掩码）。
已知差异: 日内统计基于 288 根 5m bar（原版 1440 根 1m bar），峰值计数与
      log-volume std 的日内粒度随之变粗；输出 dtype 为 float64（原版 float32）。
warmup 计算: 原 WARMUP_BARS=(30+1)*1440 分钟 → ceil(31) + 2 = 33 自然日；
      最长链路 price_peak_minutes_30d 需 30 个日度值，33 日足够。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_ppo_12_0_20260626130557_ensemble",
    "author": "wesleywu",
    "level": "daily",
    "category": "ensemble",
    "description": "PPO hand-tuned ensemble: 0.5*cum_return - 0.5*logvolume "
                   "intraday std 20d + 0.25*(-30d sum of intraday price-peak "
                   "minutes), daily aggregates from 5m bars",
}

SETTING = {
    "data_needed": ["close", "high", "low", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 33,
    "preprocessing": "none",
    "params": {
        "eps": 1e-12,
        "ret_clip": (-0.5, 5.0),
        "logvolume_window_days": 20,
        "price_peak_window_days": 30,
        "weights": (0.5, -0.5, 0.25),
    },
    "factor_direction": 1,
}


def _calc_daily_cum_return(close: pd.DataFrame, p: dict) -> pd.DataFrame:
    daily_close = close.groupby(close.index.normalize()).last()
    daily_ret = daily_close / daily_close.shift(1) - 1.0
    daily_ret = daily_ret.clip(lower=p["ret_clip"][0], upper=p["ret_clip"][1])
    ret_arr = daily_ret.to_numpy(dtype=np.float64, copy=False)
    cum_return = np.cumprod(
        np.where(np.isfinite(ret_arr), 1.0 + ret_arr, 1.0),
        axis=0,
    )
    return pd.DataFrame(cum_return, index=daily_close.index, columns=daily_close.columns)


def _calc_daily_logvolume_intraday_std(volume: pd.DataFrame, p: dict) -> pd.DataFrame:
    log_volume = np.log(volume.where(volume > 0.0))
    day = volume.index.normalize()
    intraday_std = log_volume.groupby(day).std(ddof=0)
    window = p["logvolume_window_days"]
    return intraday_std.rolling(window, min_periods=window).mean()


def _rowwise_price_peak_minutes(
    high_block: np.ndarray,
    low_block: np.ndarray,
    close_block: np.ndarray,
    eps: float,
) -> np.ndarray:
    amplitude = (high_block - low_block) / (close_block + eps)
    valid = np.isfinite(amplitude) & np.isfinite(close_block) & (close_block > 0.0) & (high_block >= low_block)
    amplitude = np.where(valid, amplitude, np.nan)

    amp_valid = np.isfinite(amplitude)
    count = amp_valid.sum(axis=0)
    safe = np.where(amp_valid, amplitude, 0.0)
    mean = safe.sum(axis=0) / np.maximum(count, 1)
    centered = np.where(amp_valid, amplitude - mean, 0.0)
    std = np.sqrt((centered * centered).sum(axis=0) / np.maximum(count, 1))

    jump = amplitude > std[None, :]
    prev_jump = np.zeros_like(jump, dtype=bool)
    next_jump = np.zeros_like(jump, dtype=bool)
    prev_jump[1:] = jump[:-1]
    next_jump[:-1] = jump[1:]
    peak = jump & ~(prev_jump & next_jump)
    peak = np.where(amp_valid, peak, False)
    return peak.astype(np.float64).sum(axis=0)


def _calc_daily_price_peak_minutes(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    p: dict,
) -> pd.DataFrame:
    day = close.index.normalize()
    unique_days = pd.Index(day.unique())
    positions = pd.Series(np.arange(len(day), dtype=np.int64), index=close.index)

    daily_counts = np.full((len(unique_days), len(close.columns)), np.nan, dtype=np.float64)
    for row, (_, pos) in enumerate(positions.groupby(day, sort=True)):
        idx = pos.to_numpy(dtype=np.int64, copy=False)
        daily_counts[row] = _rowwise_price_peak_minutes(
            high.iloc[idx].to_numpy(dtype=np.float64, copy=False),
            low.iloc[idx].to_numpy(dtype=np.float64, copy=False),
            close.iloc[idx].to_numpy(dtype=np.float64, copy=False),
            p["eps"],
        )

    counts = pd.DataFrame(daily_counts, index=unique_days, columns=close.columns)
    window = p["price_peak_window_days"]
    return -counts.rolling(window, min_periods=window).sum()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    volume = data_ctx["volume"].astype("float64")

    cum_return = _calc_daily_cum_return(close, p)
    logvolume_intraday_std_20d = _calc_daily_logvolume_intraday_std(volume, p)
    price_peak_minutes_30d = _calc_daily_price_peak_minutes(high, low, close, p)

    daily_index = cum_return.index
    columns = cum_return.columns
    logvolume_intraday_std_20d = logvolume_intraday_std_20d.reindex(index=daily_index, columns=columns)
    price_peak_minutes_30d = price_peak_minutes_30d.reindex(index=daily_index, columns=columns)

    w_cum, w_logvol, w_peak = p["weights"]
    factor_daily = (
        w_cum * cum_return
        + w_logvol * logvolume_intraday_std_20d
        + w_peak * price_peak_minutes_30d
    )

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
