"""crypto_alpha_volume_intraday_std_1_stability_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_intraday_std_1_stability_USA.py
      （原 1 分钟线版本）。
公式: 每个美东日 normalized_std = std(volume, 09:30–10:30 ET, ddof=1) /
      sum(volume, 09:30–16:00 ET)（均左闭），factor = rolling(30 个 session 日).var()。
可得性: 指标在其最后一根贡献 bar（15:55 ET，同一 UTC 日）所在的 UTC 日定日，
      框架 D+1 开盘执行，无未来函数。原版 rolling(...).var().shift(1) 的
      shift(1) 是分钟级回测的可用性写法，日频框架下由 D+1 执行天然覆盖，故去除。
字段映射: volume 直接使用本地 5m klines 同名字段；原 FACTOR_CHUNK_SIZE 环境
      变量随分块逻辑一并移除。
与原版的已知差异: std 的样本数由 1m 的 60 根变为 5m 的 12 根（ddof=1 口径
      不变，数值分布与原版不同，属数据粒度固有的差异）；分母为窗口求和，
      聚合口径不变。warmup = ceil((30+1)*1440/1440) + 2 = 33 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_intraday_std_1_stability_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "30-session-day rolling variance of 09:30-10:30 ET 5m-volume std "
                   "normalized by 09:30-16:00 ET session volume, from 5m bars",
}

SETTING = {
    "data_needed": ["volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 33,
    "preprocessing": "none",
    "params": {
        "window_days": 30,
        "target_tz": "America/New_York",
        "active_start": "09:30",
        "active_end": "10:30",
        "session_start": "09:30",
        "session_end": "16:00",
    },
    "factor_direction": 1,
}


def _session_daily_normalized_std(volume_et: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Per-ET-day active-window volume std over session volume, re-dated to UTC day."""
    session = volume_et.between_time(p["session_start"], p["session_end"], inclusive="left")
    active = session.between_time(p["active_start"], p["active_end"], inclusive="left")
    total = session.groupby(session.index.normalize()).sum()
    active_std = active.groupby(active.index.normalize()).std().reindex(total.index)
    normed = (active_std / total.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    last_bar_utc = (
        session.index.to_series().groupby(session.index.normalize()).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    return normed.groupby(last_bar_utc).last()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    volume = data_ctx["volume"].astype("float64").clip(lower=0)
    volume_et = volume.copy()
    volume_et.index = volume.index.tz_localize("UTC").tz_convert(p["target_tz"])

    std_daily = _session_daily_normalized_std(volume_et, p)
    factor_daily = std_daily.rolling(p["window_days"], min_periods=p["window_days"]).var()

    days = pd.DatetimeIndex(volume.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
