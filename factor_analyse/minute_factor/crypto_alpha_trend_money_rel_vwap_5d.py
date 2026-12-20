"""crypto_alpha_trend_money_rel_vwap_5d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_trend_money_rel_vwap_5d.py（原 1 分钟线版本，
      iter3 最终口径：SMOOTH_DAYS=5 + 滞回十分位输出(buf=0.05)；仅作口径复刻，
      不做参数调整）。
公式: 趋势资金 bar = 当日 volume > 过去 5 日(不含当日) 5m bar volume 的 90% 分位；
      rel = -log(趋势资金 VWAP / 全日 VWAP)，VWAP = sum(quote_volume)/sum(volume)；
      5d 平滑 -> 截面 rank(pct) -> 滞回十分位（rank 越出 [b/10-buf, (b+1)/10+buf)
      才换箱，箱内代表值 (b+0.5)/10-0.5）。
可得性: 日 D 输出用日 D 全天 5m bar 与过去 5 日历史窗口；滞回递推逐日只用
      <=D 的 rank，无未来函数。输出日期为 D，框架 D+1 开盘执行；原版末尾的
      shift(1) 是分钟级回测可用性写法，由框架执行延迟天然覆盖，故去除。
字段映射: volume 直接使用本地 5m klines 同名字段；原 turnover 即 USDT 成交额，
      映射为本地 quote_volume；原环境变量 FACTOR_CHUNK_SIZE(默认 8) 固化进
      params。5m 口径下分位窗为 5*288 根 bar（原 5*1440 根 1m bar），为已知
      采样粒度差异。
warmup: 原 (5+5+10)*1440min = 20 自然日 -> ceil(20)+2 = 22 天；最长依赖链为
      5 日分位窗 + 5 日平滑 = 10 日，22 天充足。
"""
import warnings

import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_trend_money_rel_vwap_5d",
    "author": "wesleywu",
    "level": "daily",
    "category": "pvc",
    "description": "trend-money (top-decile-volume bars vs trailing 5d 90pct) "
                   "relative VWAP -log ratio, 5d smoothed rank with sticky-decile "
                   "hysteresis output, from 5m bars",
}

SETTING = {
    "data_needed": ["volume", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 22,
    "preprocessing": "none",
    "params": {
        "q_window_days": 5,
        "q_quantile": 0.90,
        "smooth_days": 5,
        "n_buckets": 10,
        "hysteresis_buf": 0.05,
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


def _trend_minute_stats(vol_arr: np.ndarray, to_arr: np.ndarray,
                        q_window_days: int, q_quantile: float, eps: float) -> np.ndarray:
    """vol_arr/to_arr: (D, M, K) 5m 量/额。返回每日趋势资金相对均价 (D, K)。"""
    D, M, K = vol_arr.shape
    rel = np.full((D, K), np.nan, dtype=np.float64)

    # 全日 VWAP（分母>0 才有效）
    all_den = np.nansum(vol_arr, axis=1)
    all_num = np.nansum(to_arr, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        all_vwap = np.where(all_den > eps, all_num / np.maximum(all_den, eps), np.nan)

    thr = np.full((D, 1, K), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        # 未上市币种的窗口全 NaN，nanquantile 会抛 All-NaN 警告，属预期行为
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in range(q_window_days, D):
            win = vol_arr[d - q_window_days:d].reshape(q_window_days * M, K)
            thr[d, 0, :] = np.nanquantile(win, q_quantile, axis=0)

    trend_mask = vol_arr > thr  # NaN 比较 -> False
    trend_vol = np.where(trend_mask, vol_arr, 0.0)
    trend_to = np.where(trend_mask, to_arr, 0.0)
    t_den = trend_vol.sum(axis=1)
    t_num = trend_to.sum(axis=1)
    valid = (t_den > eps) & np.isfinite(all_vwap) & (all_vwap > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        trend_vwap = t_num / np.maximum(t_den, eps)
        ratio = trend_vwap / all_vwap
        rel_out = -np.log(ratio)
    rel[valid] = rel_out[valid]
    return rel


def _sticky_decile(rank_arr: np.ndarray, nb: int, buf: float) -> np.ndarray:
    """滞回十分位：rank 跨入相邻分位边界 ±buf 之外才换箱，否则保持原箱。

    rank_arr: (D, K)，取值 [0,1]，NaN 表示当日无信号（保持原箱，不触发调仓）。
    返回箱内代表值 (bucket+0.5)/nb - 0.5，(D, K)，全程无未来函数（逐日递推只用 <=d 的 rank）。
    """
    D, K = rank_arr.shape
    out = np.full((D, K), np.nan, dtype=np.float64)
    prev = np.full(K, np.nan, dtype=np.float64)
    for d in range(D):
        r = rank_arr[d]
        target = np.floor(np.clip(r, 0.0, 1.0 - 1e-12) * nb)
        valid = np.isfinite(r)
        b = prev.copy()
        # 新建箱：有 rank 但无历史箱
        assign = valid & ~np.isfinite(b)
        b[assign] = target[assign]
        # 已有箱：rank 越出 [b/nb - buf, (b+1)/nb + buf) 才换箱
        has = valid & np.isfinite(b) & ~assign
        if has.any():
            lower = b / nb - buf
            upper = (b + 1) / nb + buf
            exit_mask = has & ((r < lower) | (r >= upper))
            b[exit_mask] = target[exit_mask]
        out[d] = np.where(np.isfinite(b), (b + 0.5) / nb - 0.5, np.nan)
        prev = b
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    volume = data_ctx["volume"].astype("float64")
    turnover = data_ctx["quote_volume"].astype("float64")
    idx = volume.index
    columns = list(volume.columns)

    day_codes, bar_pos, day_uniques, D, M = _day_grid(idx)

    rel_daily = np.full((D, len(columns)), np.nan, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(columns)}
    for cols in _chunk_columns(columns, p["chunk_size"]):
        K = len(cols)
        V = np.full((D, M, K), np.nan, dtype=np.float32)
        T = np.full((D, M, K), np.nan, dtype=np.float32)
        V[day_codes, bar_pos, :] = volume[cols].values
        T[day_codes, bar_pos, :] = turnover[cols].values
        rel = _trend_minute_stats(V, T, p["q_window_days"], p["q_quantile"], p["eps"])
        j = [col_pos[c] for c in cols]
        rel_daily[:, j] = rel
        del V, T, rel

    daily = pd.DataFrame(rel_daily, index=day_uniques, columns=columns)

    smoothed = daily.rolling(p["smooth_days"], min_periods=p["smooth_days"]).mean()
    ranked = smoothed.rank(axis=1, pct=True)
    sticky = pd.DataFrame(
        _sticky_decile(ranked.values, p["n_buckets"], p["hysteresis_buf"]),
        index=ranked.index, columns=ranked.columns,
    )

    days = pd.DatetimeIndex(idx.normalize().unique(), name="date")
    factor = sticky.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
