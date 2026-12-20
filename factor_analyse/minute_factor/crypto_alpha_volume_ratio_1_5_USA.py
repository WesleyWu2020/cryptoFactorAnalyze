"""crypto_alpha_volume_ratio_1_5_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_ratio_1_5_USA.py（原 1 分钟线版本，
      含 @njit 核）。
公式: 每个美东日 ratio = sum(volume, 09:30–10:00 ET) / sum(volume, 10:00–10:30 ET)
      （均左闭），factor = -rolling(20 个 session 日).mean()；保留原版最终输出
      的整体取负，factor_direction=1。
可得性: 指标在其最后一根贡献 bar（10:25 ET，同一 UTC 日）所在的 UTC 日定日，
      框架 D+1 开盘执行，无未来函数。原版 rolling(...).mean().shift(1) 的
      shift(1) 是分钟级回测的可用性写法，日频框架下由 D+1 执行天然覆盖，故去除。
字段映射: volume 直接使用本地 5m klines 同名字段；原 FACTOR_CHUNK_SIZE 环境
      变量随分块逻辑一并移除。
与原版的已知差异: @njit 逐行核改写为向量化 groupby-sum，数值口径一致
      （NaN 跳过、负值截 0、分母为 0 → NaN）；分子分母同为窗口求和，1m→5m
      聚合口径不变。warmup = ceil((20+1)*1440/1440) + 2 = 23 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_ratio_1_5_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "negative 20-session-day rolling mean of the 09:30-10:00 ET vs "
                   "10:00-10:30 ET volume ratio, from 5m bars",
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
        "first_start": "09:30",
        "first_end": "10:00",
        "second_start": "10:00",
        "second_end": "10:30",
    },
    "factor_direction": 1,
}


def _dual_window_daily_ratio(volume_et: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Per-ET-day first/second window volume ratio re-dated to UTC day of last bar."""
    first = volume_et.between_time(p["first_start"], p["first_end"], inclusive="left")
    second = volume_et.between_time(p["second_start"], p["second_end"], inclusive="left")
    first_sum = first.groupby(first.index.normalize()).sum()
    second_sum = second.groupby(second.index.normalize()).sum()
    all_days = first_sum.index.union(second_sum.index)
    first_sum = first_sum.reindex(all_days, fill_value=0.0)
    second_sum = second_sum.reindex(all_days, fill_value=0.0)
    ratio = (first_sum / second_sum.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    contributing = pd.concat([first, second])
    last_bar_utc = (
        contributing.index.to_series().groupby(contributing.index.normalize()).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    return ratio.groupby(last_bar_utc).last()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    volume = data_ctx["volume"].astype("float64").clip(lower=0)
    volume_et = volume.copy()
    volume_et.index = volume.index.tz_localize("UTC").tz_convert(p["target_tz"])

    ratio_daily = _dual_window_daily_ratio(volume_et, p)
    factor_daily = -ratio_daily.rolling(p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(volume.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
