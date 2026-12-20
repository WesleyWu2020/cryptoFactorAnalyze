"""crypto_alpha_us_session_momentum_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_us_session_momentum_USA.py（原 1 分钟线版本）。
公式: 美东 session(09:30–16:00 ET, 双闭) 内 log(close_last / close_first)，
      取 10 个 session 日的滚动均值。
可得性: session 指标按"最后一根贡献 bar 所在的 UTC 日"定日（美东日内 session
      结束于 16:00 ET = 20:00/21:00 UTC，与 ET 日同日），框架 D+1 开盘执行，
      无未来函数。原版 rolling 后的 shift(1) 是分钟级回测的可用性写法，日频
      框架下由 "D+1 执行" 天然覆盖，故去除。
字段映射: close 直接使用本地 5m klines 同名字段。
已知差异: 原版 float32 + 分块列循环改为全宽表 float64 向量化（FACTOR_CHUNK_SIZE
      环境变量随分块一并移除）；5m 口径下 16:00 ET bar 覆盖 16:00–16:05
      （原版 1m 为 16:00–16:01），session 端点含义有 bar 宽度级差异。
warmup: 原 (10+1)*1440 分钟 → ceil/1440 + 2 = 13 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_us_session_momentum_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "momentum",
    "description": "10-session-day mean of US-session (09:30-16:00 ET) log return, from 5m bars",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 13,
    "preprocessing": "none",
    "params": {
        "window_days": 10,
        "target_tz": "America/New_York",
        "session_start": "09:30",
        "session_end": "16:00",
    },
    "factor_direction": 1,
}


def _us_session_return(close: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Per-ET-day US-session log return, plus the UTC day of its last bar."""
    close_et = close.copy()
    close_et.index = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    close_et = close_et.where(close_et > 0)
    session = close_et.between_time(p["session_start"], p["session_end"], inclusive="both")
    session_day = session.index.normalize()
    session_start = session.groupby(session_day).first()
    session_end = session.groupby(session_day).last()
    ret = np.log(session_end / session_start).replace([np.inf, -np.inf], np.nan)
    last_bar_utc = (
        session.index.to_series().groupby(session_day).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    return ret, last_bar_utc


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")

    ret, last_bar_utc = _us_session_return(close, p)
    ret_daily = ret.groupby(last_bar_utc).last()
    factor_daily = ret_daily.rolling(p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
