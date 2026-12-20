"""crypto_alpha_volume_ratio_stability_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_ratio_stability_USA.py（原 1 分钟线版本）。
公式: 美东 session(09:30–16:00 ET, 左闭) 内 active 时段(09:30–10:00 ET) 成交量
      占比 = sum(active volume) / sum(session volume)，按 session 日聚合后取
      20 个 session 日滚动方差。
可得性: session 指标在其最后一根贡献 bar 所在的 UTC 日定日（美东日内 session
      即当日），框架 D+1 开盘执行，无未来函数。原版 rolling(...).var().shift(1)
      的 shift(1) 是分钟级回测的可用性写法，日频框架下由 D+1 执行天然覆盖，故去除。
字段映射: volume 直接使用本地 5m klines 同名字段；原 FACTOR_CHUNK_SIZE 环境
      变量随分块逻辑一并移除（直接向量化全宽表）。
与原版的已知差异: 比值分子分母同为窗口内成交量求和，1m→5m 聚合口径不变；
      warmup = ceil((20+1)*1440/1440) + 2 = 23 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_ratio_stability_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "20-session-day rolling variance of US-session early-volume share "
                   "(09:30-10:00 ET / 09:30-16:00 ET), from 5m bars",
}

SETTING = {
    "data_needed": ["volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "target_tz": "America/New_York",
        "active_start": "09:30",
        "active_end": "10:00",
        "session_start": "09:30",
        "session_end": "16:00",
    },
    "factor_direction": 1,
}


def _session_daily_ratio(volume_et: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Per-ET-day active/session volume ratio re-dated to its last bar's UTC day."""
    session = volume_et.between_time(p["session_start"], p["session_end"], inclusive="left")
    active = session.between_time(p["active_start"], p["active_end"], inclusive="left")
    total = session.groupby(session.index.normalize()).sum()
    active_sum = active.groupby(active.index.normalize()).sum().reindex(total.index, fill_value=0.0)
    ratio = (active_sum / total.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    last_bar_utc = (
        session.index.to_series().groupby(session.index.normalize()).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    return ratio.groupby(last_bar_utc).last()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    volume = data_ctx["volume"].astype("float64").clip(lower=0)
    volume_et = volume.copy()
    volume_et.index = volume.index.tz_localize("UTC").tz_convert(p["target_tz"])

    ratio_daily = _session_daily_ratio(volume_et, p)
    factor_daily = ratio_daily.rolling(p["window_days"], min_periods=p["window_days"]).var()

    days = pd.DatetimeIndex(volume.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
