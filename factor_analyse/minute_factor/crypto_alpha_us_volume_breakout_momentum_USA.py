"""crypto_alpha_us_volume_breakout_momentum_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_us_volume_breakout_momentum_USA.py（原 1 分钟线版本）。
公式: 美东 session(09:30–16:00 ET, 双闭) 内 log(close_last / close_first)，
      乘以 session 成交量的 20 日 z-score（(vol - ma20) / std20, std 用 ddof=1），
      再取 20 个 session 日滚动均值。
可得性: 指标只用 session 内的 bar，最后一根贡献 bar 为 16:00 ET（与 ET 日同
      UTC 日），按该 UTC 日定日；框架 D+1 开盘执行，无未来函数。原版 rolling
      后的 shift(1) 是分钟级回测的可用性写法，日频框架下由 "D+1 执行" 天然
      覆盖，故去除。
字段映射: close/volume 直接使用本地 5m klines 同名字段。
已知差异: 原版 float32 + 分块列循环改为全宽表 float64 向量化（FACTOR_CHUNK_SIZE
      环境变量随分块一并移除）；5m 口径下 16:00 ET bar 覆盖 16:00–16:05
      （原版 1m 为 16:00–16:01）。
warmup: 原 (20+1)*1440 分钟不足：z-score 需 20 个 session 日、信号滚动再需
      20 个，首个有效值在第 39 个 session 日 → 39 + 2 = 41 自然日（按规则写足）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_us_volume_breakout_momentum_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "momentum",
    "description": "20-session-day mean of US-session (09:30-16:00 ET) log return "
                   "scaled by 20d z-score of session volume, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 41,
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
    window = p["window_days"]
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
    volume_mean = us_volume.rolling(window, min_periods=window).mean()
    volume_std = us_volume.rolling(window, min_periods=window).std()
    volume_z = (us_volume - volume_mean) / volume_std.replace(0, np.nan)
    signal = us_return * volume_z

    last_bar_utc = (
        session_close.index.to_series().groupby(session_day).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    signal_daily = signal.groupby(last_bar_utc).last()
    factor_daily = signal_daily.rolling(window, min_periods=window).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
