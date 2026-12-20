"""crypto_alpha_trend_money_net_support_5d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_trend_money_net_support_5d.py（原 1 分钟线
      版本，iter2 最终口径：5 日分位窗/90% 分位/SMOOTH_DAYS=20；仅作口径复刻，
      不做参数调整）。
公式: 趋势资金 bar = 当日 volume > 过去 5 日(不含当日) 5m bar volume 的 90% 分位；
      以趋势资金 bar 收盘价均值为界，下方 bar 的 volume 和=支撑量、上方=阻力量，
      ns = (支撑量-阻力量)/(支撑量+阻力量)；20d 平滑后截面 rank(pct) - 0.5。
可得性: 日 D 输出用日 D 全天 5m bar 与过去 5 日历史窗口，输出日期为 D；框架
      D+1 开盘执行，无未来函数。原版末尾的 shift(1) 是分钟级回测可用性写法，
      由框架执行延迟天然覆盖，故去除。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原环境变量
      FACTOR_CHUNK_SIZE(默认 8) 固化进 params。5m 口径下分位窗为 5*288 根
      bar（原 5*1440 根 1m bar），为已知采样粒度差异。
warmup: 原 (5+20+10)*1440min = 35 自然日 -> ceil(35)+2 = 37 天；最长依赖链为
      5 日分位窗 + 20 日平滑 = 25 日，37 天充足。
"""
import warnings

import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_trend_money_net_support_5d",
    "author": "wesleywu",
    "level": "daily",
    "category": "pvc",
    "description": "trend-money (top-decile-volume bars vs trailing 5d 90pct) net "
                   "support volume share, 20d smoothed cross-sectional rank, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 37,
    "preprocessing": "none",
    "params": {
        "q_window_days": 5,
        "q_quantile": 0.90,
        "smooth_days": 20,
        "chunk_size": 8,
        "eps": 1e-12,
    },
    "factor_direction": 1,
}


def _chunk_columns(columns: list, chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _day_grid(index: pd.DatetimeIndex):
    """把 5m bar index 映射到 (day_code, bar_pos_in_day) 整数网格。"""
    day = index.normalize()
    day_codes, day_uniques = pd.factorize(day)
    counts = np.bincount(day_codes)
    bar_pos = np.concatenate([np.arange(c) for c in counts]) if len(counts) else np.array([], dtype=int)
    return day_codes, bar_pos, day_uniques, len(day_uniques), int(counts.max()) if len(counts) else 0


def _net_support_stats(close_arr: np.ndarray, vol_arr: np.ndarray,
                       q_window_days: int, q_quantile: float, eps: float) -> np.ndarray:
    """close_arr/vol_arr: (D, M, K) 5m 价/量。返回每日净支撑量因子 (D, K)。"""
    D, M, K = vol_arr.shape

    thr = np.full((D, 1, K), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        # 未上市币种的窗口全 NaN，nanquantile 会抛 All-NaN 警告，属预期行为
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in range(q_window_days, D):
            win = vol_arr[d - q_window_days:d].reshape(q_window_days * M, K)
            thr[d, 0, :] = np.nanquantile(win, q_quantile, axis=0)

    trend_mask = vol_arr > thr  # NaN 比较 -> False
    trend_close = np.where(trend_mask, close_arr, np.nan)

    # 趋势资金 bar 收盘价均值（简单平均，与原版一致）
    t_cnt = trend_mask.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_close = np.nansum(trend_close, axis=1) / np.maximum(t_cnt, 1)
    mean_close = np.where(t_cnt > 0, mean_close, np.nan)

    below = trend_mask & (close_arr < mean_close[:, None, :])
    above = trend_mask & (close_arr > mean_close[:, None, :])
    support = np.where(below, vol_arr, 0.0).sum(axis=1)
    resist = np.where(above, vol_arr, 0.0).sum(axis=1)

    total = support + resist
    out = np.full((D, K), np.nan, dtype=np.float64)
    valid = total > eps
    out[valid] = (support[valid] - resist[valid]) / total[valid]
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64")
    idx = close.index
    columns = list(close.columns)

    day_codes, bar_pos, day_uniques, D, M = _day_grid(idx)

    ns_daily = np.full((D, len(columns)), np.nan, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(columns)}
    for cols in _chunk_columns(columns, p["chunk_size"]):
        K = len(cols)
        C = np.full((D, M, K), np.nan, dtype=np.float32)
        V = np.full((D, M, K), np.nan, dtype=np.float32)
        C[day_codes, bar_pos, :] = close[cols].values
        V[day_codes, bar_pos, :] = volume[cols].values
        ns = _net_support_stats(C, V, p["q_window_days"], p["q_quantile"], p["eps"])
        j = [col_pos[c] for c in cols]
        ns_daily[:, j] = ns
        del C, V, ns

    daily = pd.DataFrame(ns_daily, index=day_uniques, columns=columns)

    smoothed = daily.rolling(p["smooth_days"], min_periods=p["smooth_days"]).mean()
    ranked = smoothed.rank(axis=1, pct=True) - 0.5

    days = pd.DatetimeIndex(idx.normalize().unique(), name="date")
    factor = ranked.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
