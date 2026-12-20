"""crypto_alpha_volume_ratio_1_5_stability_USA — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_ratio_1_5_stability_USA.py
      （原 1 分钟线版本）。
公式: 每个美东日 ratio = sum(volume, 09:30–10:00 ET) / sum(volume, 10:30–11:00 ET)
      （均左闭）；raw = rolling(30 个 session 日).var()；对 log1p(raw) 做日频
      截面 rank(−0.5 中心化) 得 rank_daily，factor = (rank−0.30)+ − (−rank−0.30)+
      + 0.15*rank（尾部门槛 0.30、基础权重 0.15 均为原版默认值，固化进 params）。
可得性: 指标在其最后一根贡献 bar（10:55 ET，同一 UTC 日）所在的 UTC 日定日，
      框架 D+1 开盘执行，无未来函数。原版 rolling(...).var().shift(1) 的
      shift(1) 是分钟级回测的可用性写法，日频框架下由 D+1 执行天然覆盖，故去除。
      截面 rank 从分钟截面改为日频截面（axis=1），语义不变。
字段映射: volume 直接使用本地 5m klines 同名字段；原 FACTOR_CHUNK_SIZE 环境
      变量随分块逻辑一并移除。
与原版的已知差异: 分子分母同为窗口求和，1m→5m 聚合口径不变；输出内部已做
      截面 rank（preprocessing 保持 "none"）。warmup = ceil((30+1)*1440/1440)
      + 2 = 33 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_ratio_1_5_stability_USA",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "cs-ranked 30-session-day rolling variance of the 09:30-10:00 ET vs "
                   "10:30-11:00 ET volume ratio, tail-threshold shaped, from 5m bars",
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
        "first_start": "09:30",
        "first_end": "10:00",
        "second_start": "10:30",
        "second_end": "11:00",
        "tail_threshold": 0.30,
        "base_signal_weight": 0.15,
    },
    "factor_direction": 1,
}


def _cs_rank_scale(frame: pd.DataFrame) -> pd.DataFrame:
    rank = frame.rank(axis=1, pct=True, method="average")
    return rank - 0.5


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
    raw_daily = ratio_daily.rolling(p["window_days"], min_periods=p["window_days"]).var()
    rank_daily = _cs_rank_scale(np.log1p(raw_daily.clip(lower=0)))
    pos_tail = (rank_daily - p["tail_threshold"]).clip(lower=0.0)
    neg_tail = (-rank_daily - p["tail_threshold"]).clip(lower=0.0)
    factor_daily = pos_tail - neg_tail + p["base_signal_weight"] * rank_daily

    days = pd.DatetimeIndex(volume.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
