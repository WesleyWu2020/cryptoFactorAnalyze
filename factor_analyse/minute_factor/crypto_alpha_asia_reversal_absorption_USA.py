"""crypto_alpha_asia_reversal_absorption_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_asia_reversal_absorption_USA.py（原 1 分钟线版本）。
公式: Asia session（19:00–03:00 ET，两端含端点；session 日 = ET 自然日，晚间 bar 归
      次日）log 收益取负，乘以该 session 成交量占对应 ET 自然日全天成交量的比例：
      signal = -log(last/first) * (asia_vol / full_day_vol)，20 个 session 日滚动均值。
可得性: 分母用 ET 自然日全天成交量，最后一根贡献 bar 为 ET 当日 23:55（UTC 次日
      03:55/04:55），故输出日 = 该 bar 所在 UTC 日（较 session 结束日晚一个 UTC 日，
      README 规则 3 的保守处理）；框架 D+1 开盘执行，无未来函数。原版
      rolling(20).mean().shift(1) 的 shift(1) 为分钟级可用性写法，故去除。
字段映射: close/volume 直接使用本地 5m klines 同名字段；tradable_mask 删除；
      FACTOR_CHUNK_SIZE 分块改为整表向量化。
warmup: 原 (20+1)*1440 分钟 → ceil(21)+2 = 23 个自然日；滚动需 20 个 session 日，
      23 天充足。
已知差异: 中间精度 float32 → float64；输出日比原版分钟口径的可见日晚约 4 小时
      （原版 shift(1) 后自 ET 次日 00:00 可用，本版按"最后贡献 bar 的 UTC 日"定日），
      属规则 3 要求的保守对齐，不改变截面取值。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_asia_reversal_absorption_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "reversal",
    "description": "negative Asia-session (19:00-03:00 ET) log return weighted by "
                   "Asia/full-ET-day volume share, 20-session-day rolling mean, "
                   "from 5m bars",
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
        "asia_start_minute": 19 * 60,
        "asia_end_minute": 3 * 60,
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
    asia_mask = (minute_of_day >= p["asia_start_minute"]) | (
        minute_of_day <= p["asia_end_minute"])

    session_ts = close_et.index[asia_mask]
    evening = (session_ts.hour * 60 + session_ts.minute) >= p["asia_start_minute"]
    session_day = pd.Series(
        day_index[asia_mask] + pd.to_timedelta(evening.astype("int64"), unit="D"),
        index=session_ts,
    )

    session_close = close_et.loc[asia_mask]
    grouped_close = session_close.groupby(session_day)
    session_start = grouped_close.first().where(lambda x: x > 0)
    session_end = grouped_close.last().where(lambda x: x > 0)
    asia_return = np.log(session_end / session_start)
    asia_return = asia_return.replace([np.inf, -np.inf], np.nan)
    asia_volume = volume_et.loc[asia_mask].groupby(session_day).sum()

    all_volume = volume_et.groupby(day_index).sum()
    volume_ratio = asia_volume / all_volume.replace(0, np.nan)
    signal_daily = ((-asia_return) * volume_ratio).sort_index()

    # 重新定日（README 规则 3）：每个 session 日的指标，其最后一根贡献 bar 为
    # max(session 末 bar, 对应 ET 自然日全天末 bar)，输出日 = 该 bar 的 UTC 日。
    last_session_bar = session_ts.to_series().groupby(session_day).max()
    last_day_bar = close_et.index.to_series().groupby(day_index).max()
    # A cutoff at 23:55 UTC may leave the ET calendar day ending at 23:55 ET
    # incomplete. That partial full-day denominator must not be redated onto
    # the cutoff UTC date or overwrite the last completed signal.
    session_closed = (
        last_session_bar.dt.hour * 60 + last_session_bar.dt.minute
    ) == p["asia_end_minute"]
    day_closed = (
        last_day_bar.dt.hour * 60 + last_day_bar.dt.minute
    ) == (23 * 60 + 55)
    completed = session_closed.reindex(signal_daily.index, fill_value=False)
    completed &= day_closed.reindex(signal_daily.index, fill_value=False)
    signal_daily = signal_daily.loc[completed]
    last_contrib = pd.concat(
        [last_session_bar.reindex(signal_daily.index),
         last_day_bar.reindex(signal_daily.index)],
        axis=1,
    ).max(axis=1)
    out_day = (
        last_contrib.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    redated = signal_daily.copy()
    redated.index = out_day.to_numpy()
    redated = redated[~redated.index.duplicated(keep="last")]
    factor_daily = redated.rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
