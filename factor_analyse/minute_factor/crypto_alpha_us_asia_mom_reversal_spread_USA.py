"""crypto_alpha_us_asia_mom_reversal_spread_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_us_asia_mom_reversal_spread_USA.py（原 1 分钟线版本）。
公式: signal_d = us_ret_d - asia_ret_d，其中 us_ret 为美东 session(09:30–16:00 ET,
      双闭) log(close_last/close_first)，asia_ret 为跨午夜 Asia session
      (19:00–03:00 ET, 双闭；以 session 早晨部分所在的 ET 日作为 label) 的同口径
      收益。label d 的 Asia session 运行于 ET 日 d-1 19:00 至 ET 日 d 03:00，
      与 US session 日 d 按 label 对齐相减；取 20 个 session 日滚动均值。
可得性: label d 的 Asia session 结束于 03:00 ET 日 d = 07:00/08:00 UTC 日 d，
      US session 日 d 结束于 16:00 ET = 20:00/21:00 UTC 日 d，两者均在 UTC 日 d
      内完成；输出按两者最后一根贡献 bar 的 UTC 日（= UTC 日 d）定日，框架
      D+1 开盘执行，无未来函数。原版 rolling 后的 shift(1) 是分钟级回测的
      可用性写法，日频框架下由 "D+1 执行" 天然覆盖，故去除。
字段映射: close 直接使用本地 5m klines 同名字段。
已知差异: 原版 float32 + 分块列循环改为全宽表 float64 向量化（FACTOR_CHUNK_SIZE
      环境变量随分块一并移除）；5m 口径下 session 端点 bar 覆盖 5 分钟
      （原版 1m 为 1 分钟）。
warmup: 原 (20+1)*1440 分钟 → ceil/1440 + 2 = 23 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_us_asia_mom_reversal_spread_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "momentum",
    "description": "20-session-day mean of US-session (09:30-16:00 ET) minus Asia-session "
                   "(19:00-03:00 ET, cross-midnight) log return spread, from 5m bars",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "target_tz": "America/New_York",
        "us_session_start": "09:30",
        "us_session_end": "16:00",
        "asia_start_minute": 19 * 60,
        "asia_end_minute": 3 * 60,
    },
    "factor_direction": 1,
}


def _to_et(close: pd.DataFrame, p: dict) -> pd.DataFrame:
    close_et = close.copy()
    close_et.index = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    return close_et.where(close_et > 0)


def _last_bar_utc_day(session: pd.DataFrame, labels) -> pd.Series:
    """UTC day of each session day's last contributing bar."""
    return (
        session.index.to_series().groupby(labels).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )


def _us_session_return(close_et: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, pd.Series]:
    session = close_et.between_time(p["us_session_start"], p["us_session_end"], inclusive="both")
    session_day = session.index.normalize()
    session_start = session.groupby(session_day).first()
    session_end = session.groupby(session_day).last()
    ret = np.log(session_end / session_start).replace([np.inf, -np.inf], np.nan)
    return ret, _last_bar_utc_day(session, session_day)


def _asia_session_return(close_et: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, pd.Series]:
    minute_of_day = close_et.index.hour * 60 + close_et.index.minute
    mask = np.asarray(
        (minute_of_day >= p["asia_start_minute"]) | (minute_of_day <= p["asia_end_minute"])
    )
    session = close_et.loc[mask]

    # 跨午夜 session 以早晨部分所在的 ET 日为 label（晚间部分 +1 天）。
    label = session.index.normalize().to_series(index=session.index)
    evening = minute_of_day[mask] >= p["asia_start_minute"]
    label.loc[evening] = label.loc[evening] + pd.Timedelta(days=1)

    session_start = session.groupby(label).first()
    session_end = session.groupby(label).last()
    ret = np.log(session_end / session_start).replace([np.inf, -np.inf], np.nan)
    return ret, _last_bar_utc_day(session, label)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    close_et = _to_et(close, p)

    us_return, us_last_utc = _us_session_return(close_et, p)
    asia_return, asia_last_utc = _asia_session_return(close_et, p)
    signal = us_return - asia_return

    last_utc = pd.concat(
        [us_last_utc.rename("_us"), asia_last_utc.rename("_asia")], axis=1
    ).max(axis=1)
    signal_daily = signal.groupby(last_utc).last()
    factor_daily = signal_daily.rolling(p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
