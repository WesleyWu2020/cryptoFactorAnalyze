"""crypto_alpha_logvolume_intraday_std — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_logvolume_intraday_std.py（原 1 分钟线版本）。
      注意：原版文件名与内容不符——该文件实际计算的是 60 日 Amihud 非流动性
      因子（非 logvolume 日内 std），此处按原版实际公式忠实复刻。
公式: 15 分钟 bin（origin="epoch" 对齐）内 volume 求和、close 取末值；
      amihud_15min = |ret_15min| / (volume_15min + 1e-12)；按 UTC 日求均值，
      取 log（仅 >0），取负号后做 60 日滚动均值（min_periods=60）。
可得性: 日 D 指标用日 D 全天 15m bin，输出日期即日 D；框架 D+1 开盘执行。
      原版的 rolling(60).mean().shift(1) 广播到分钟是分钟级回测的可用性
      写法，由框架执行延迟天然覆盖，故去除。无未来函数。
字段映射: volume/close 直接使用本地 5m klines 同名字段。原环境变量
      FACTOR_CHUNK_SIZE（默认 8）对应的分块逻辑去掉（全宽表向量化）。
已知差异: 15m bin 由 5m bar 聚合（原版由 1m bar 聚合），bin 网格一致；
      float32→float64，数值差异可忽略。
warmup: ceil((60+1)*1440/1440) + 2 = 63 自然日（最长回看链 = 1 根 15m
      pct_change + 60d 日级滚动窗）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_logvolume_intraday_std",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "negative 60d mean of daily mean log Amihud illiquidity "
                   "(|ret_15min| / (volume_15min + eps)), from 5m bars "
                   "(original file computes Amihud despite its name)",
}

SETTING = {
    "data_needed": ["volume", "close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 63,
    "preprocessing": "none",
    "params": {"window_days": 60, "signal_freq": "15min", "eps": 1e-12},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    volume = data_ctx["volume"].astype("float64").clip(lower=0)
    close = data_ctx["close"].astype("float64")

    signal_volume = volume.resample(
        p["signal_freq"], origin="epoch", label="left", closed="left").sum()
    signal_close = close.resample(
        p["signal_freq"], origin="epoch", label="left", closed="left").last()
    ret_15min = signal_close.pct_change(fill_method=None)

    amihud_15min = ret_15min.abs() / (signal_volume + p["eps"])
    amihud_daily = amihud_15min.groupby(amihud_15min.index.normalize()).mean()
    log_amihud_daily = np.log(amihud_daily.where(amihud_daily > 0))

    factor_daily = (-log_amihud_daily).rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(volume.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
