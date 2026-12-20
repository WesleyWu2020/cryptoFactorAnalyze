"""crypto_alpha_sig_up_p_v_ratio_stability_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_sig_up_p_v_ratio_stability_USA.py
      （原 1 分钟线版本）。
公式: 与 crypto_alpha_sig_up_p_v_ratio_USA 相同的日度指标（显著上涨 bin 的
      ret std × 显著 bin 均量 / 全日均量），取 10 个 ET 日滚动方差。
可得性: ET 自然日 D 的指标使用至 D 23:xx ET（UTC D+1 凌晨）的数据，按
      README 规则 3 重新定日为最后一根贡献 bar 所在的 UTC 日；框架 D+1
      开盘执行，无未来函数。原版 rolling(W).var().shift(1) 的分钟级广播
      写法去除 shift。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原环境变量
      FACTOR_CHUNK_SIZE 固化删除（整表向量化）；dtype 由 float32 改 float64。
warmup: 原 (10+1)*1440 分钟 → 11+2 = 13 自然日（滚动 10 个 ET 日 + 首日
      pct_change 前置 1 日 ≤ 13）。
已知差异:
  - 原版 SIGNAL_FREQ="3min" 低于 5m 数据原生分辨率：机械重采样会制造
    人为空 bin（close 为 NaN、volume 为 0）污染 mean/std 与均量口径，故
    改用原生 "5min" 以保持"逐 bar 收益/成交量"的统计语义（分辨率适配，
    非调参）。
  - 输出日频宽表（原版广播到分钟）；信号日较原版晚一个 UTC 日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_sig_up_p_v_ratio_stability_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "behavior",
    "description": "10-day rolling variance of the significant-up-bar "
                   "price-volume ratio metric (ET-day stats on 5m bins), "
                   "from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 13,
    "preprocessing": "none",
    "params": {
        "window_days": 10,
        "signal_freq": "5min",
        "target_tz": "America/New_York",
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64").clip(lower=0)

    close_et = close.copy()
    close_et.index = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    volume_et = volume.copy()
    volume_et.index = close_et.index

    signal_close = close_et.resample(
        p["signal_freq"], origin="epoch", label="left", closed="left").last()
    signal_volume = volume_et.resample(
        p["signal_freq"], origin="epoch", label="left", closed="left").sum()

    signal_close = signal_close.where(signal_close != 0)
    ret = signal_close.pct_change()
    day_index = signal_close.index.normalize()

    daily_ret_mean = ret.groupby(day_index).transform("mean")
    daily_ret_std = ret.groupby(day_index).transform("std")
    sig_mask = (ret > 0.0) & (ret > (daily_ret_mean + daily_ret_std))

    sig_ret_std_daily = ret.where(sig_mask).groupby(day_index).std()
    daily_avg_volume = signal_volume.groupby(day_index).mean()
    sig_avg_volume_daily = signal_volume.where(sig_mask).groupby(day_index).mean()
    sig_volume_ratio_daily = sig_avg_volume_daily / daily_avg_volume.replace(0, np.nan)

    metric_daily = (sig_ret_std_daily * sig_volume_ratio_daily).replace(
        [np.inf, -np.inf], np.nan)

    last_bar_utc = (
        signal_close.index.to_series().groupby(day_index).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    metric_daily = metric_daily.groupby(last_bar_utc).last()
    factor_daily = metric_daily.rolling(
        p["window_days"], min_periods=p["window_days"]).var()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
