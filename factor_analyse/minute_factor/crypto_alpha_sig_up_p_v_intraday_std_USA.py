"""crypto_alpha_sig_up_p_v_intraday_std_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_sig_up_p_v_intraday_std_USA.py
      （原 1 分钟线版本）。
公式: 5min bin 收益按美东（ET）自然日聚合：显著上涨 bin = ret > 0 且
      ret > 当日 mean(ret)+std(ret)；
      daily = cs_rank_pct(std(ret[sig])) * cs_rank_pct(std(volume[sig]) /
      mean(volume_all))（截面百分位秩按日频截面，README 规则 5）；
      factor = 20 个 ET 日滚动均值。
可得性: ET 自然日 D 的指标使用至 D 23:xx ET（UTC D+1 凌晨）的数据，按
      README 规则 3 重新定日为最后一根贡献 bar 所在的 UTC 日；框架 D+1
      开盘执行，无未来函数。原版 rolling(W).mean().shift(1) 的分钟级广播
      写法去除 shift。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原环境变量
      FACTOR_CHUNK_SIZE 固化删除（整表向量化）；dtype 由 float32 改 float64。
warmup: 原 (20+1)*1440 分钟 → 21+2 = 23 自然日（滚动 20 个 ET 日 + 首日
      pct_change 前置 1 日 ≤ 23）。
已知差异: 输出日频宽表（原版广播到分钟）；信号日较原版晚一个 UTC 日；
      截面秩由分钟截面改为日频截面（原版秩亦在 ET 日度指标上计算，语义一致）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_sig_up_p_v_intraday_std_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "behavior",
    "description": "cross-sectional pct-rank product of significant-up-bar "
                   "return std and sig-bar volume std / day mean volume "
                   "(ET-day stats on 5m bins), 20-day rolling mean, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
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
    sig_volume_std_daily = signal_volume.where(sig_mask).groupby(day_index).std()
    daily_avg_volume = signal_volume.groupby(day_index).mean().replace(0, np.nan)

    sig_ret_std_rank = sig_ret_std_daily.rank(axis=1, pct=True)
    sig_volume_ratio_rank = (sig_volume_std_daily / daily_avg_volume).rank(axis=1, pct=True)

    metric_daily = (sig_ret_std_rank * sig_volume_ratio_rank).replace(
        [np.inf, -np.inf], np.nan)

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
