"""crypto_alpha_us_up_asia_down_consistency_USA — 本地 5m 数据版（含未来函数修复）。

来源: reference/unsubmit/crypto_alpha_us_up_asia_down_consistency_USA.py（原 1 分钟线版本）。
公式: signal_d = 1[(us_ret_d > 0) & (asia_ret_d < 0)]，其中 us_ret 为美东
      session(08:30–16:00 ET, 双闭) log(close_last/close_first)，asia_ret 为跨午夜
      Asia session(19:00–03:00 ET, 双闭；以早晨部分所在 ET 日为 label) 的同口径
      收益；取 30 个 session 日滚动均值（"US 涨 + Asia 跌"一致性的频率）。
未来函数修复: 原版第 85 行 `(us_return > 0) & (asia_return.shift(-1) < 0)` 把
      US session 日 d 与 label d+1 的 Asia session（运行于 ET 日 d 19:00 至
      ET 日 d+1 03:00，结束于 UTC 日 d+1 早晨）配对——相对日 d 收盘属于真实
      未来数据。修复：去掉 shift(-1)，改为与 label d 的 Asia session 配对
      （运行于 ET 日 d-1 19:00 至 ET 日 d 03:00，结束于 07:00/08:00 UTC 日 d），
      两者均在 UTC 日 d 内完整可得。
可得性: 输出按两个 session 最后一根贡献 bar 的 UTC 日（= UTC 日 d）定日，
      框架 D+1 开盘执行。原版 rolling 后的 shift(1) 是分钟级回测的可用性
      写法，日频框架下由 "D+1 执行" 天然覆盖，故去除。
字段映射: close 直接使用本地 5m klines 同名字段。
已知差异: 除上述未来函数修复外，原版 float32 + 分块列循环改为全宽表 float64
      向量化（FACTOR_CHUNK_SIZE 环境变量随分块一并移除）；5m 口径下 session
      端点 bar 覆盖 5 分钟（原版 1m 为 1 分钟）；缺失 session 的日子按原版
      口径计 0（NaN 比较为 False）。
warmup: 原 (30+1)*1440 分钟 → ceil/1440 + 2 = 33 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_us_up_asia_down_consistency_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "behavior",
    "description": "30-session-day frequency of up US-session (08:30-16:00 ET) paired "
                   "with down Asia-session (19:00-03:00 ET, completed same UTC day), "
                   "from 5m bars",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 33,
    "preprocessing": "none",
    "params": {
        "window_days": 30,
        "target_tz": "America/New_York",
        "us_session_start": "08:30",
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
    # 修复：label 对齐即"US session 日 d × 同一 UTC 日内已完成的 Asia session"，
    # 不再使用原版的 asia_return.shift(-1)。
    signal = ((us_return > 0) & (asia_return < 0)).astype("float64")

    last_utc = pd.concat(
        [us_last_utc.rename("_us"), asia_last_utc.rename("_asia")], axis=1
    ).max(axis=1)
    signal_daily = signal.groupby(last_utc).last()
    factor_daily = signal_daily.rolling(p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
