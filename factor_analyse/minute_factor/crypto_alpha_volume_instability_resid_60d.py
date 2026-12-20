"""crypto_alpha_volume_instability_resid_60d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_instability_resid_60d.py（原 1 分钟线版本，
      20d 版的窗口参数变体）。
公式: x = log1p(close*volume)（volume=0 记 NaN）；cv = x 的 60d 滚动 std/|mean|
      （5m 口径 17280 根，min_periods=864 根=3 天）；volp = (high-low)/close 的
      60d 滚动均值（同窗口同 min_periods）；取每日最后一根 bar 的值后，逐日截面
      对 cv/volp 的 pct-rank 做 rank-rank OLS 取残差（每日独立估计，min_n=30，
      beta 分母带 max(..., 1e-18) 保护，同原版 60d）。
可得性: 日 D 残差只用 <= 日 D 23:55 的数据，输出日期即日 D；框架 D+1 开盘执行。
      原版的 `_cs_resid(...).shift(1)` 广播到分钟是分钟级回测的可用性写法，
      由框架执行延迟天然覆盖，故去除。无未来函数。
字段映射: close/volume/high/low 直接使用本地 5m klines 同名字段（原版即用
      close*volume 计算分钟成交额代理，不涉及 turnover 字段）。原 CHUNK_SIZE
      分块与 float32 精度去掉（全宽表 float64 向量化，数值差异可忽略）。
已知差异: 滚动窗在 5m 网格上等比缩小（60d=17280 根 vs 原 86400 根），统计
      口径从 1m 采样变为 5m 采样。
warmup: ceil(60*1440/1440) + 2 = 62 自然日（最长回看链 = 60d 滚动窗）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_instability_resid_60d",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "daily cross-sectional rank-rank OLS residual of 60d rolling "
                   "intraday dollar-volume CV (log1p(close*volume)) on 60d mean "
                   "(high-low)/close volatility proxy, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume", "high", "low"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 62,
    "preprocessing": "none",
    "params": {
        "window_days": 60,
        "bars_per_day": 288,
        "min_bars": 864,
        "resid_min_n": 30,
    },
    "factor_direction": 1,
}


def _cs_resid(f: pd.DataFrame, v: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """逐日截面 rank-rank OLS 残差: f ~ v, 每日独立估计, 无未来函数。"""
    fr = f.rank(axis=1, pct=True)
    vr = v.rank(axis=1, pct=True)
    fvals = fr.to_numpy(dtype="float64")
    vvals = vr.to_numpy(dtype="float64")
    ovals = np.full(fvals.shape, np.nan)
    for i in range(len(f.index)):
        a = fvals[i]
        b = vvals[i]
        m = ~(np.isnan(a) | np.isnan(b))
        if m.sum() < min_n:
            continue
        x = b[m] - b[m].mean()
        y = a[m] - a[m].mean()
        beta = float((x * y).sum() / max((x * x).sum(), 1e-18))
        ovals[i, m] = y - beta * x
    return pd.DataFrame(ovals, index=f.index, columns=f.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].replace(0, np.nan).astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")

    window_bars = p["window_days"] * p["bars_per_day"]
    x = np.log1p(close * volume)
    rng = ((high - low) / close).replace([np.inf, -np.inf], np.nan)

    roll = x.rolling(window_bars, min_periods=p["min_bars"])
    cv = roll.std() / roll.mean().abs().replace(0, np.nan)
    volp = rng.rolling(window_bars, min_periods=p["min_bars"]).mean()

    day_key = close.index.normalize()
    cv_daily = cv.groupby(day_key).last()
    volp_daily = volp.groupby(day_key).last()
    resid_daily = _cs_resid(cv_daily, volp_daily, p["resid_min_n"])

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = resid_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
