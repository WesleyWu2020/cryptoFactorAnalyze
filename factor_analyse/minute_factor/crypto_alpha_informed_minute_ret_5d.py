"""crypto_alpha_informed_minute_ret_5d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_informed_minute_ret_5d.py（原 1 分钟线版本；
      原 ITER_NOTE 记录其 RankIC=-0.015 方向被否定判 STATISTICAL_REJECT，
      仅作口径复刻，不做参数调整）。
公式: 对每日每币，取当日 quote_volume top 20%(>=80 分位) 的 5m bar 的日内对数
      收益和 smart_lr（当日第一根 bar 无前收盘，丢弃），再取 5d 滚动均值
      (min_periods=3)；全天成交额为 0 则 NaN。
可得性: 日 D 输出只用日 D 全天 5m bar（日内收益不跨日），输出日期为 D；框架
      D+1 开盘执行，无未来函数。原版末尾的 shift(1) 是分钟级回测可用性写法，
      由框架执行延迟天然覆盖，故去除。
字段映射: close 直接使用本地 5m klines 同名字段；原 turnover 即 USDT 成交额，
      映射为本地 quote_volume；原环境变量 FACTOR_CHUNK_SIZE(默认 8) 固化进
      params。完整日定义为 288 根 5m bar（原 1440 根 1m bar），top-20% bar
      数由 ~288 根降为 ~58 根，为已知采样粒度差异。
warmup: 原 (5+2)*1440min = 7 自然日 -> ceil(7)+2 = 9 天；最长依赖链为 5 日
      滚动(min_periods=3)，9 天充足。
"""
import warnings

import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_informed_minute_ret_5d",
    "author": "wesleywu",
    "level": "daily",
    "category": "pvc",
    "description": "sum of intraday log returns on top-20% quote-volume bars "
                   "(informed-trading footprint), 5d rolling mean, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 9,
    "preprocessing": "none",
    "params": {
        "bars_per_day": 288,
        "top_pct": 80,
        "smooth_days": 5,
        "smooth_min_periods": 3,
        "chunk_size": 8,
    },
    "factor_direction": 1,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _daily_smart_chunk(close: pd.DataFrame, turnover: pd.DataFrame, p: dict) -> pd.DataFrame:
    """日内 top-20% 成交额 bar 的对数收益和（smart_lr），日频 (D, K)。"""
    idx = close.index
    day = idx.normalize()
    # 只保留完整日（本地 5m 网格每日恒为 288 根，此过滤为防御性保留）
    bars_per_day = p["bars_per_day"]
    counts = day.value_counts().sort_index()
    full_days = counts[counts == bars_per_day].index
    keep = day.isin(full_days)
    close = close.loc[keep]
    turnover = turnover.loc[keep]
    day_index = full_days
    n_days = len(day_index)
    usable = n_days * bars_per_day

    C = close.values[:usable].reshape(n_days, bars_per_day, -1).astype(np.float32)
    A = turnover.values[:usable].reshape(n_days, bars_per_day, -1).astype(np.float32)

    # 日内 bar 对数收益（bar 1..287；当日第一根 bar 无前收盘，丢弃）
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(C[:, 1:, :] / C[:, :-1, :]).astype(np.float32)
    a = A[:, 1:, :]

    a_valid = np.isfinite(a) & (a > 0)
    valid = np.isfinite(lr) & a_valid
    lr = np.where(valid, lr, 0.0)

    # 每（日, 币）成交额 80 分位阈值；全天无成交 -> NaN
    a_pos = np.where(a_valid, a, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        thr = np.nanpercentile(a_pos, p["top_pct"], axis=1)  # (D, N)
    a_sum = np.where(np.isfinite(a), a, 0.0).sum(axis=1)

    informed = valid & (a >= thr[:, None, :])
    smart = np.where(informed, lr, 0.0).sum(axis=1)  # (D, N)
    smart = np.where(a_sum > 0, smart, np.nan)

    return pd.DataFrame(smart, index=day_index, columns=close.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    turnover = data_ctx["quote_volume"].astype("float64")

    parts = []
    for cols in _chunk_columns(list(close.columns), p["chunk_size"]):
        parts.append(_daily_smart_chunk(close.loc[:, cols], turnover.loc[:, cols], p))
    daily = pd.concat(parts, axis=1)[close.columns]

    fac_daily = daily.rolling(p["smooth_days"], min_periods=p["smooth_min_periods"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = fac_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
