import os
import warnings

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "volume_surge", "statement": "分钟成交量超过过去5日分钟量90%分位=趋势资金（大单）在交易"},
    "context":   {"id": "-", "statement": "-"},
    "qualities": [
        {"id": "intraday_structure", "statement": "信息来自日内分钟量价结构（趋势资金分钟识别+分钟收盘价相对位置的量能分布），非日频聚合"},
    ],
    "direction": {"id": "continuation", "statement": "趋势资金在自身均价之下放量（支撑量>阻力量）=低位吸筹，"
                  "跟随知情资金持仓意图，未来跑赢；高位放量=派发，未来跑输"},
    "output":    {"id": "rank", "statement": "5日平滑后截面 rank 打分"},
    "mechanism": "用过去5日分钟成交量90%分位识别当日趋势资金交易分钟；以趋势资金分钟收盘价均值为界，"
                 "下方分钟的成交量=支撑量（低价承接/吸筹），上方分钟的成交量=阻力量（高价抛售/派发），"
                 "净支撑量=(支撑-阻力)/(支撑+阻力)。量维度信号，与相对均价（价格维度）互补。",
    "fields":    ["close", "volume"],
    "expected_horizon": "1d",
    "invalidation": "(1) |RankIC| < 0.01（A股结论无法迁移到 crypto perp）；"
                    "(2) delay=1 下 IC 翻号且 delay=0 才强=不可执行的收盘抢跑信号；"
                    "(3) prod_corr >= 0.85；"
                    "(4) turnover > 1；"
                    "(5) coverage < 0.6",
    "search_mode": "explore",
    "semantic_key": "volume_surge|-|intraday_structure|continuation|rank",
}

ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "factor_family": "pvc",
    "parent_factor_id": "crypto_alpha_trend_money_net_support_5d",
    "semantic_mutation": None,
    "hypothesis": "iter1 六图：RankIC CumSum 稳定正斜率（|RankIC|=0.016/|ICIR|=3.4，信号真实），demeaned "
                  "组0（阻力最重）稳定垫底=空头侧方向正确；但 turnover=0.66 的成本拖拽 ~36%/yr 使毛正net负"
                  "（ls 毛 1.15 vs 净 0.6）。慢变吸筹/派发行为信号拉长平滑窗应能压换手持住 IC。",
    "change": "SMOOTH_DAYS 5 -> 20（其余不动：5日分位窗/90%分位/rank/shift(1) 广播）；"
              "WARMUP_BARS 随公式自动变为 (5+20+10)*1440。",
    "expected": "turnover 0.66 -> 0.15~0.25；|RankIC| 0.016 -> 0.013~0.018；"
                "ls_netir -1.12 -> 0.3~1.2；maxdd 0.54 -> <0.35。",
    "parent_iter": "crypto_alpha_trend_money_net_support_5d iter1 (add_factor, REJECTED: gross好net差)",
    "reasoning": "主失败模式=成本；多头尾部有毒（组9不赢、组5~8赢）的问题留到成本修复后再处理，"
                 "若 20d 平滑后 net 仍弱，下一步考虑中段表达或尾部降权。",
    "old_param": 5,
    "new_param": 20,
}


TYPE = "regular"

Q_WINDOW_DAYS = 5        # 过去 N 日分钟成交量分位数窗口（不含当日）
Q_QUANTILE = 0.90        # 趋势资金识别分位数
SMOOTH_DAYS = 20         # 日频因子平滑窗口
MINUTES_PER_DAY = 1440
WARMUP_BARS = (Q_WINDOW_DAYS + SMOOTH_DAYS + 10) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_trend_money_net_support_5d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "trend_money_net_support",
    "category": "pvc",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list, chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _day_grid(index: pd.DatetimeIndex):
    """把分钟 index 映射到 (day_code, minute_pos_in_day) 整数网格。"""
    day = index.normalize()
    day_codes, day_uniques = pd.factorize(day)
    counts = np.bincount(day_codes)
    minute_pos = np.concatenate([np.arange(c) for c in counts]) if len(counts) else np.array([], dtype=int)
    return day_codes, minute_pos, day_uniques, len(day_uniques), int(counts.max()) if len(counts) else 0


def _net_support_stats(close_arr: np.ndarray, vol_arr: np.ndarray) -> np.ndarray:
    """close_arr/vol_arr: (D, M, K) 分钟价/量。返回每日净支撑量因子 (D, K)。"""
    D, M, K = vol_arr.shape

    thr = np.full((D, 1, K), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        # 未上市币种的窗口全 NaN，nanquantile 会抛 All-NaN 警告，属预期行为
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in range(Q_WINDOW_DAYS, D):
            win = vol_arr[d - Q_WINDOW_DAYS:d].reshape(Q_WINDOW_DAYS * M, K)
            thr[d, 0, :] = np.nanquantile(win, Q_QUANTILE, axis=0)

    trend_mask = vol_arr > thr  # NaN 比较 -> False
    trend_close = np.where(trend_mask, close_arr, np.nan)
    trend_vol = np.where(trend_mask, vol_arr, 0.0)

    # 趋势资金分钟收盘价均值（简单平均，与研报一致）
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
    valid = total > EPS
    out[valid] = (support[valid] - resist[valid]) / total[valid]
    return out


def calc_factor(data_ctx: dict) -> pd.DataFrame:
    close = data_ctx["close"]
    volume = data_ctx["volume"]
    idx = close.index
    columns = list(close.columns)

    day_codes, minute_pos, day_uniques, D, M = _day_grid(idx)

    ns_daily = np.full((D, len(columns)), np.nan, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(columns)}
    for cols in _chunk_columns(columns, CHUNK_SIZE):
        K = len(cols)
        C = np.full((D, M, K), np.nan, dtype=np.float32)
        V = np.full((D, M, K), np.nan, dtype=np.float32)
        C[day_codes, minute_pos, :] = close[cols].values
        V[day_codes, minute_pos, :] = volume[cols].values
        ns = _net_support_stats(C, V)
        j = [col_pos[c] for c in cols]
        ns_daily[:, j] = ns
        del C, V, ns

    daily = pd.DataFrame(ns_daily, index=day_uniques, columns=columns)

    # 5日平滑 -> 截面 rank -> shift(1)（只用已完成交易日）-> 广播回分钟
    smoothed = daily.rolling(SMOOTH_DAYS, min_periods=SMOOTH_DAYS).mean()
    ranked = smoothed.rank(axis=1, pct=True) - 0.5
    ranked = ranked.shift(1)

    factor = pd.DataFrame(index=idx, columns=columns, dtype=np.float32)
    for cols in _chunk_columns(columns, CHUNK_SIZE):
        part = ranked[cols].reindex(idx.normalize())
        part.index = idx
        factor.loc[:, cols] = part.astype(np.float32)

    return factor.replace([np.inf, -np.inf], np.nan)
