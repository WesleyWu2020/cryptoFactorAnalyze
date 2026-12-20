"""crypto_alpha_volume_ratio_USA_ASIA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_ratio_USA_ASIA.py（原 1 分钟线版本）。
      原版 META.factor_name 误写为 "crypto_alpha_volume_ratio_1_5_USA"（与另一
      文件撞名），本版按文件名修正。
公式: 每个美东日 ratio = sum(volume, 09:30–09:45 ET) /
      sum(volume, 09:30–09:45 Asia/Shanghai)（均左闭；Asia 窗口 tz_convert 到
      ET 后按 ET 日归组），factor = rolling(10 个 session 日).mean()。
可得性: Asia 09:30–09:45 CST = UTC 01:30–01:45，归组到 ET 日 L 时其实落在
      UTC 日 L+1 凌晨。按 README 规则 3 重新定日：输出日 = 该指标最后一根贡献
      bar 所在的 UTC 日（即 Asia 窗口结束后的 UTC 日，比 ET 日标签晚一天），
      框架再 D+1 开盘执行，无未来函数。原版 rolling(...).mean().shift(1) 的
      shift(1) 是分钟级回测的可用性写法，已由重新定日 + 框架执行延迟覆盖，故去除。
字段映射: volume 直接使用本地 5m klines 同名字段；原 FACTOR_CHUNK_SIZE 环境
      变量随分块逻辑一并移除。
与原版的已知差异: 分子分母同为窗口求和，1m→5m 聚合口径不变；原版对 union
      日 reindex 不填 0（缺失日记 NaN），保持一致；输出日较原版 ET 日标签
      保守后移一个 UTC 日（规则 3 的必须处理）。
      warmup = ceil((10+1)*1440/1440) + 2 = 13 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_ratio_USA_ASIA",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "10-session-day rolling mean of the 09:30-09:45 ET vs 09:30-09:45 "
                   "Asia/Shanghai volume ratio, from 5m bars",
}

SETTING = {
    "data_needed": ["volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 13,
    "preprocessing": "none",
    "params": {
        "window_days": 10,
        "et_tz": "America/New_York",
        "asia_tz": "Asia/Shanghai",
        "et_start": "09:30",
        "et_end": "09:45",
        "asia_start": "09:30",
        "asia_end": "09:45",
    },
    "factor_direction": 1,
}


def _dual_session_daily_ratio(volume: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Per-ET-day US/Asia opening volume ratio re-dated to UTC day of last bar."""
    volume_et = volume.copy()
    volume_et.index = volume.index.tz_localize("UTC").tz_convert(p["et_tz"])
    volume_asia = volume.copy()
    volume_asia.index = volume.index.tz_localize("UTC").tz_convert(p["asia_tz"])

    first = volume_et.between_time(p["et_start"], p["et_end"], inclusive="left")
    first_sum = first.groupby(first.index.normalize()).sum()

    asia = volume_asia.between_time(p["asia_start"], p["asia_end"], inclusive="left")
    asia_et = asia.copy()
    asia_et.index = asia.index.tz_convert(p["et_tz"])
    second_sum = asia_et.groupby(asia_et.index.normalize()).sum()

    all_days = first_sum.index.union(second_sum.index)
    first_sum = first_sum.reindex(all_days)
    second_sum = second_sum.reindex(all_days)
    ratio = (first_sum / second_sum.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    contributing = pd.concat([first, asia_et])
    last_bar_utc = (
        contributing.index.to_series().groupby(contributing.index.normalize()).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    return ratio.groupby(last_bar_utc).last()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    volume = data_ctx["volume"].astype("float64").clip(lower=0)

    ratio_daily = _dual_session_daily_ratio(volume, p)
    factor_daily = ratio_daily.rolling(p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(volume.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
