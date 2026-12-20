"""crypto_alpha_structured_reversal_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_structured_reversal_USA.py（原 1 分钟线版本）。
公式: ET session（默认 09:30–12:00 ET，左闭）内逐 bar log 收益（按 ET 自然日分组
      diff，每日首根为 NaN），以 bar 成交量 / ET 自然日全天成交量加权，日内求和
      得 structured_return，取负后做 20 个 session 日滚动均值。
可得性: 默认 use_full_day_volume=True，分母用 ET 全天成交量，最后一根贡献 bar 为
      ET 当日 23:55（UTC 次日 03:55/04:55），输出日 = 该 bar 所在 UTC 日（较 session
      日晚一个 UTC 日，README 规则 3 的保守处理）；框架 D+1 开盘执行，无未来函数。
      原版 rolling(20).mean().shift(1) 的 shift(1) 为分钟级可用性写法，故去除。
字段映射: close/volume 直接使用本地 5m klines 同名字段；tradable_mask 删除；
      FACTOR_CHUNK_SIZE 分块改为整表向量化。
warmup: 原 (20+1)*1440 分钟 → ceil(21)+2 = 23 个自然日；滚动需 20 个 session 日，
      23 天充足。
已知差异: (1) 原 FACTOR_SIGNAL_FREQ="1min" 重采样在 5m 数据上退化为原生 5m 网格
      （最细可得频率），公式语义不变；(2) 原版 sum(min_count=30) 的 30 是 1 分钟 bar
      数，按单位换算为 30/5=6 根 5m bar（非调参，保持"至少 30 分钟覆盖"的原意）；
      (3) 中间精度 float32 → float64；(4) FACTOR_USE_ET_SESSION_ONLY /
      FACTOR_USE_FULL_DAY_VOLUME 默认模式（1/1）已固化，两个分支均保留实现。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_structured_reversal_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "reversal",
    "description": "negative volume-weighted intraday log return over the "
                   "09:30-12:00 ET session (weights vs full-ET-day volume), "
                   "20-session-day rolling mean, from 5m bars",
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
        "session_start": "09:30",
        "session_end": "12:00",
        "use_et_session_only": True,
        "use_full_day_volume": True,
        "min_minutes_per_session": 30,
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

    if p["use_full_day_volume"]:
        daily_volume = volume_et.groupby(day_index).sum()
    else:
        session_volume_total = volume_et.between_time(
            p["session_start"], p["session_end"], inclusive="left")
        daily_volume = session_volume_total.groupby(
            session_volume_total.index.normalize()).sum()

    if p["use_et_session_only"]:
        signal_close = close_et.between_time(
            p["session_start"], p["session_end"], inclusive="left")
        signal_volume = volume_et.between_time(
            p["session_start"], p["session_end"], inclusive="left")
    else:
        signal_close, signal_volume = close_et, volume_et

    session_day = signal_close.index.normalize()
    with np.errstate(divide="ignore", invalid="ignore"):
        log_close = np.log(signal_close.where(signal_close > 0))
    bar_return = log_close - log_close.groupby(session_day).shift(1)
    volume_weight = signal_volume / daily_volume.reindex(session_day).to_numpy()
    weighted_return = bar_return * volume_weight
    # 原版 min_count=30 为 1 分钟 bar 数；换算为 5m bar 数（30 分钟 = 6 根）。
    min_count = max(1, p["min_minutes_per_session"] // 5)
    structured_return = weighted_return.groupby(session_day).sum(min_count=min_count)
    signal_daily = (-structured_return).sort_index()

    # 重新定日（README 规则 3）：输出日 = 最后一根贡献 bar 的 UTC 日。
    if p["use_full_day_volume"]:
        last_contrib = (
            close_et.index.to_series().groupby(day_index).max()
            .reindex(signal_daily.index)
        )
    else:
        last_contrib = (
            signal_close.index.to_series().groupby(session_day).max()
            .reindex(signal_daily.index)
        )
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
