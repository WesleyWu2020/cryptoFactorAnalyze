"""crypto_alpha_us_volume_weighted_momentum_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_us_volume_weighted_momentum_USA.py（原 1 分钟线版本）。
公式: 美东 session(09:30–16:00 ET, 双闭) 内 log(close_last / close_first)，
      乘以 session 成交量占全天(ET 日)成交量的比例，取 20 个 session 日滚动均值。
可得性: 指标的分母使用 ET 日 D 全天成交量，最后一根贡献 bar 为 ET 日 D 23:55
      (= UTC 日 D+1 03:55/04:55)，故输出定日到 UTC 日 D+1（README 规则 3 的
      保守处理），框架 D+1 开盘执行，无未来函数。原版 rolling 后的 shift(1) 是
      分钟级回测的可用性写法，日频框架下由 "D+1 执行" 天然覆盖，故去除。
字段映射: close/volume 直接使用本地 5m klines 同名字段。
已知差异: 原版 float32 + 分块列循环改为全宽表 float64 向量化（FACTOR_CHUNK_SIZE
      环境变量随分块一并移除）；5m 口径下 16:00 ET bar 覆盖 16:00–16:05
      （原版 1m 为 16:00–16:01）；原版未显式定日（分钟广播），本版按最后一根
      贡献 bar 定日，比原版口径晚一个 UTC 日，属于必须的保守处理。
warmup: 原 (20+1)*1440 分钟 → ceil/1440 + 2 = 23 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_us_volume_weighted_momentum_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "momentum",
    "description": "20-session-day mean of US-session (09:30-16:00 ET) log return "
                   "weighted by session share of full-day volume, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "target_tz": "America/New_York",
        "us_start_minute": 9 * 60 + 30,
        "us_end_minute": 16 * 60,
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

    day_index = close_et.index.normalize()
    minute_of_day = close_et.index.hour * 60 + close_et.index.minute
    us_mask = np.asarray(
        (minute_of_day >= p["us_start_minute"]) & (minute_of_day <= p["us_end_minute"])
    )

    session_close = close_et.loc[us_mask]
    session_day = day_index[us_mask]
    session_start = session_close.groupby(session_day).first().where(lambda x: x > 0)
    session_end = session_close.groupby(session_day).last().where(lambda x: x > 0)
    us_return = np.log(session_end / session_start).replace([np.inf, -np.inf], np.nan)

    us_volume = volume_et.loc[us_mask].groupby(session_day).sum()
    all_volume = volume_et.groupby(day_index).sum()
    volume_ratio = us_volume / all_volume.replace(0, np.nan)
    signal = us_return * volume_ratio

    # 指标用到 ET 日全天成交量，最后一根贡献 bar 是 ET 日 23:55（UTC 次日）。
    last_bar_utc = (
        close_et.index.to_series().groupby(day_index).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    signal_daily = signal.groupby(last_bar_utc).last()
    factor_daily = signal_daily.rolling(p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
