"""crypto_alpha_volume_instability_signed_20d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_instability_signed_20d.py（原 1 分钟线版本）。
公式: x = log1p(close*volume)（volume=0 记 NaN）；按当根 bar 收益符号把 x 拆成
      x_up（ret>0）/ x_down（ret<0）两个 NaN 掩码序列，各自做 20d 滚动 CV
      （std/|mean|，5m 口径 5760 根，min_periods=288 根=1 天，滚动统计自动跳过
      NaN），factor = log(cv_up) - log(cv_down)。
可得性: 原版为逐 bar 连续信号（滚动窗右端 = 当前 bar，只用 <= t 数据，原版
      无 shift）；日频口径取每日最后一根 bar（23:55）的值作为日 D 因子值，
      只用 <= 日 D 的数据；框架 D+1 开盘执行，无未来函数。
字段映射: close/volume 直接使用本地 5m klines 同名字段。原 CHUNK_SIZE 分块与
      float32 精度去掉（全宽表 float64 向量化，数值差异可忽略）。
已知差异: 滚动窗在 5m 网格上等比缩小（20d=5760 根 vs 原 28800 根）；收益符号
      由 5m bar 收益判定（原版为 1m bar 收益），up/down 拆分粒度变粗。
warmup: ceil(20*1440/1440) + 2 = 22 自然日（最长回看链 = 1 根 pct_change
      + 20d 滚动窗）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_instability_signed_20d",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "log ratio of up-bar vs down-bar 20d rolling CV of "
                   "log1p(close*volume), split by 5m bar return sign, "
                   "end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 22,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "bars_per_day": 288,
        "min_bars": 288,
    },
    "factor_direction": 1,
}


def _rolling_cv(x: pd.DataFrame, window_bars: int, min_bars: int) -> pd.DataFrame:
    roll = x.rolling(window_bars, min_periods=min_bars)
    rolling_mean = roll.mean().abs().replace(0, np.nan)
    return roll.std() / rolling_mean


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].replace(0, np.nan).astype("float64")

    window_bars = p["window_days"] * p["bars_per_day"]
    x = np.log1p(close * volume)
    bar_ret = close.pct_change()
    x_up = x.where(bar_ret > 0)
    x_down = x.where(bar_ret < 0)

    cv_up = _rolling_cv(x_up, window_bars, p["min_bars"])
    cv_down = _rolling_cv(x_down, window_bars, p["min_bars"])

    raw = np.log(cv_up) - np.log(cv_down)
    raw = raw.replace([np.inf, -np.inf], np.nan)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = raw.groupby(raw.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
