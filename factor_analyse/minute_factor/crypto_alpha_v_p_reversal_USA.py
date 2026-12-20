"""crypto_alpha_v_p_reversal_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_v_p_reversal_USA.py（原 1 分钟线版本）。
公式: 美东 session(09:30–16:00 ET, 左闭) 内 15min bin：按当日价格十分位
      （np.nanquantile）把成交量分 10 箱，箱计数做端点加倍 + 三点平滑，
      poc_group = argmax(平滑量)+1，close_group = 当日末价所在箱+1；
      day_return = 末价/首价 - 1，day_return<0 → (poc-close+1)*day_return，
      >0 → (close-poc+1)*day_return，=0 → 0；factor = 30 个 session 日滚动均值。
可得性: session 最后一根 bar 为 15:45 ET（同一 UTC 日），按 README 规则 3
      重新定日为最后一根贡献 bar 所在的 UTC 日（日内 session 落同一 UTC 日）；
      框架 D+1 开盘执行，无未来函数。原版 rolling(W).mean().shift(1) 的
      分钟级广播写法去除 shift。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原环境变量
      FACTOR_CHUNK_SIZE 固化删除；原版逐列 numpy 循环原样保留（无 numba），
      dtype 由 float32 改 float64。
warmup: 原 (30+1)*1440 分钟 → 31+2 = 33 自然日（滚动 30 个 session 日 +
      前置 1 日 ≤ 33）。
已知差异: 输出日频宽表（原版广播到分钟）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_v_p_reversal_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "behavior",
    "description": "volume-profile point-of-control vs close price-bin reversal "
                   "signal weighted by day return (09:30-16:00 ET, 15m bins, "
                   "10 quantile bins), 30-day rolling mean, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 33,
    "preprocessing": "none",
    "params": {
        "window_days": 30,
        "signal_freq": "15min",
        "n_bins": 10,
        "target_tz": "America/New_York",
        "session_start": "09:30",
        "session_end": "16:00",
    },
    "factor_direction": 1,
}


def _daily_reversal_value(
    price_values: np.ndarray,
    volume_values: np.ndarray,
    bin_edges: np.ndarray,
    n_bins: int,
) -> float:
    valid = np.isfinite(price_values) & np.isfinite(volume_values)
    if valid.sum() < 2:
        return np.nan

    price_valid = price_values[valid]
    volume_valid = volume_values[valid]
    quantile_edges = np.nanquantile(price_valid, bin_edges)
    if not np.all(np.isfinite(quantile_edges)):
        return np.nan

    bin_ids = np.searchsorted(quantile_edges[1:-1], price_valid, side="right")
    volume_by_bin = np.bincount(
        bin_ids, weights=volume_valid, minlength=n_bins,
    ).astype(np.float64, copy=False)

    smoothed_volume = volume_by_bin.copy()
    if n_bins > 1:
        smoothed_volume[0] = volume_by_bin[0] * 2.0 + volume_by_bin[1]
        smoothed_volume[-1] = volume_by_bin[-1] * 2.0 + volume_by_bin[-2]
    if n_bins > 2:
        smoothed_volume[1:-1] = volume_by_bin[:-2] + volume_by_bin[1:-1] + volume_by_bin[2:]

    poc_group = int(np.argmax(smoothed_volume)) + 1
    close_group = int(np.searchsorted(quantile_edges[1:-1], price_valid[-1], side="right")) + 1

    first_price = price_valid[0]
    if first_price <= 0:
        return np.nan

    day_return = (price_valid[-1] / first_price) - 1.0
    if day_return < 0.0:
        return float((poc_group - close_group + 1) * day_return)
    if day_return > 0.0:
        return float((close_group - poc_group + 1) * day_return)
    return 0.0


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    n_bins = p["n_bins"]
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64").clip(lower=0)

    close_et = close.copy()
    close_et.index = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    volume_et = volume.copy()
    volume_et.index = close_et.index

    signal_close = close_et.resample(
        p["signal_freq"], origin="epoch", label="left", closed="left",
    ).last().between_time(p["session_start"], p["session_end"], inclusive="left")
    signal_volume = volume_et.resample(
        p["signal_freq"], origin="epoch", label="left", closed="left",
    ).sum().between_time(p["session_start"], p["session_end"], inclusive="left")

    day_index = signal_close.index.normalize()
    unique_days = day_index.unique()
    day_positions = [np.flatnonzero(day_index == day) for day in unique_days]

    metric_daily = pd.DataFrame(
        np.nan, index=unique_days, columns=signal_close.columns, dtype="float64")
    for col in signal_close.columns:
        close_values = signal_close[col].to_numpy(dtype="float64", copy=False)
        volume_values = signal_volume[col].to_numpy(dtype="float64", copy=False)
        daily_result = np.full(len(unique_days), np.nan, dtype="float64")
        for i, positions in enumerate(day_positions):
            daily_result[i] = _daily_reversal_value(
                close_values[positions], volume_values[positions], bin_edges, n_bins)
        metric_daily[col] = daily_result
    metric_daily = metric_daily.replace([np.inf, -np.inf], np.nan)

    last_bar_utc = (
        signal_close.index.to_series().groupby(day_index).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    metric_daily = metric_daily.groupby(last_bar_utc).last()
    factor_daily = metric_daily.rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
