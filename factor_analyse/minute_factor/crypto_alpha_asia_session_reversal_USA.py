"""crypto_alpha_asia_session_reversal_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_asia_session_reversal_USA.py（原 1 分钟线版本）。
公式: Asia session（19:00–03:00 ET，两端含端点；session 日 = ET 自然日，晚间
      (>=19:00 ET) bar 归次日）内 log(session_last_close / session_first_close)
      取负，20 个 session 日滚动均值。
可得性: 跨午夜 session；指标输出日 = 该 session 最后一根贡献 bar 所在的 UTC 日
      （正常为 session 结束晨段 ET 03:00 对应的 UTC 当日），框架 D+1 开盘执行，
      无未来函数。原版 rolling(20).mean().shift(1) 的 shift(1) 是分钟级回测的
      可用性写法，由框架执行延迟天然覆盖，故去除（README 规则 1/3）。
字段映射: close 直接使用本地 5m klines 同名字段；tradable_mask 删除（引擎后置
      宇宙掩码）；FACTOR_CHUNK_SIZE 分块仅为内存优化，改为整表向量化，数值口径一致。
warmup: 原 (20+1)*1440 分钟 → ceil(21)+2 = 23 个自然日；滚动需 20 个 session 日，
      首个 session 跨 2 个自然日，23 天充足。
已知差异: 中间精度 float32 → float64；其余口径（session 掩码含 03:00 端点、
      close<=0 置 NaN 后取 first/last、滚动 min_periods=20）与原版一致。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_asia_session_reversal_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "reversal",
    "description": "negative Asia-session (19:00-03:00 ET) log return, "
                   "20-session-day rolling mean, from 5m bars",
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
        "asia_start_minute": 19 * 60,
        "asia_end_minute": 3 * 60,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    close_et = close.copy()
    close_et.index = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    close_et = close_et.where(close_et > 0)

    minute_of_day = close_et.index.hour * 60 + close_et.index.minute
    asia_mask = (minute_of_day >= p["asia_start_minute"]) | (
        minute_of_day <= p["asia_end_minute"])
    session_close = close_et.loc[asia_mask]

    session_ts = session_close.index
    evening = (session_ts.hour * 60 + session_ts.minute) >= p["asia_start_minute"]
    session_day = pd.Series(
        session_ts.normalize() + pd.to_timedelta(evening.astype("int64"), unit="D"),
        index=session_ts,
    )

    grouped = session_close.groupby(session_day)
    session_return = np.log(grouped.last() / grouped.first())
    session_return = session_return.replace([np.inf, -np.inf], np.nan)
    signal_daily = -session_return

    # 跨午夜 session 重新定日：输出日 = 最后一根贡献 bar 的 UTC 日（README 规则 3）。
    last_bar_utc = (
        session_ts.to_series().groupby(session_day).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    # Cutoff replays end at 23:55 UTC, which can contain only the evening
    # portion of the next ET session. Keep a session only after its 03:00 ET
    # closing bar exists, so a partial overnight session cannot overwrite the
    # preceding completed session on the same UTC date.
    last_session_bar = session_ts.to_series().groupby(session_day).max()
    session_closed = (
        last_session_bar.dt.hour * 60 + last_session_bar.dt.minute
    ) == p["asia_end_minute"]
    signal_daily = signal_daily.loc[session_closed]
    last_bar_utc = last_bar_utc.loc[session_closed]
    redated = signal_daily.copy()
    redated.index = last_bar_utc.to_numpy()
    redated = redated[~redated.index.duplicated(keep="last")]
    factor_daily = redated.rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
