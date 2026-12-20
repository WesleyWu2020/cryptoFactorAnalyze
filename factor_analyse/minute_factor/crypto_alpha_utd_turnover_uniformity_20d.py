"""crypto_alpha_utd_turnover_uniformity_20d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_utd_turnover_uniformity_20d.py（原 1 分钟线
      版本，round-2 口径：已移除 size 中性化，输出带符号原始值 -UTD_raw）。
公式: TurnVol_daily = 当日有效 bar 成交量的时序 std（ddof=1，原版为分钟成交量
      std；流通股本常数在 std/mean 中约掉，故用成交量等价）；UTD_raw =
      std(20d TurnVol_daily) / mean(20d TurnVol_daily)（min_periods=15 天）；
      factor = -UTD_raw（premium 方向先验：高 UTD = 负溢价）。
可得性: 日 D 输出用 <= 日 D 的日级序列（20d 滚动窗右端 = 日 D），输出日期
      即日 D；框架 D+1 开盘执行。原版的 -utd_raw.shift(1) 广播到分钟是分钟级
      回测的可用性写法，由框架执行延迟天然覆盖，故去除。无未来函数。
字段映射: 原版 data_needed 仅 ["volume"]（round-2 已删除基于 turnover 的
      size 中性化），本地直接用 5m klines 的 volume 同名字段，无 turnover
      字段需要映射。原 CHUNK_COLS 分块与 float32 累加（reduceat）改为全宽表
      groupby.std（float64），数值差异可忽略。
已知差异: 当日有效 bar 数下限由原版 240 个有效分钟换算为 48 个有效 5m bar
      （240min / 5min），不足则当日 TurnVol_daily 记 NaN（与原版等价的
      覆盖率门槛）。
warmup: ceil((20+5)*1440/1440) + 2 = 27 自然日（最长回看链 = 20d 日级滚动窗）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_utd_turnover_uniformity_20d",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "negative 20d CV (std/mean) of daily intraday volume std "
                   "(two-stage turnover-distribution uniformity), from 5m bars",
}

SETTING = {
    "data_needed": ["volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 27,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "min_periods_days": 15,
        "min_bars_per_day": 48,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    volume = data_ctx["volume"].astype("float64")

    day_key = volume.index.normalize()
    grouped = volume.groupby(day_key)
    tv_daily = grouped.std()  # ddof=1，同原版
    valid_bars = grouped.count()
    tv_daily = tv_daily.where(valid_bars >= p["min_bars_per_day"])

    roll_mean = tv_daily.rolling(p["window_days"], min_periods=p["min_periods_days"]).mean()
    roll_std = tv_daily.rolling(p["window_days"], min_periods=p["min_periods_days"]).std()
    utd_raw = roll_std / roll_mean.replace(0, np.nan)
    utd_raw = utd_raw.replace([np.inf, -np.inf], np.nan)

    signal = -utd_raw

    days = pd.DatetimeIndex(volume.index.normalize().unique(), name="date")
    factor = signal.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
