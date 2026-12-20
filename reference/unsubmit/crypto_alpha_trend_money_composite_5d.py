import os
import warnings

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "volume_surge", "statement": "分钟成交量超过过去5日分钟量90%分位=趋势资金（大单）在交易；"
                  "compose: 同一事件源下的价格维度（相对均价）+ 量维度（净支撑量）两个子信号"},
    "context":   {"id": "-", "statement": "-"},
    "qualities": [
        {"id": "intraday_structure", "statement": "信息来自日内分钟量价结构，非日频聚合"},
    ],
    "direction": {"id": "continuation", "statement": "两成分统一为'跟随趋势资金持仓意图'：买在相对低位"
                  "（均价便宜 / 支撑量占优）=吸筹延续看涨，买在高位=追高/派发看跌"},
    "output":    {"id": "rank", "statement": "两成分截面 rank 等权合成"},
    "mechanism": "趋势资金相对均价（价格维度：成交 VWAP 相对全日 VWAP 的位置）与净支撑量（量维度："
                 "自身均价下方/上方的量能分布）刻画同一批知情资金的两个侧面，等权合成降低单一维度的噪声，"
                 "对应研报的'趋势资金交易行为综合因子'。",
    "fields":    ["close", "volume", "turnover"],
    "expected_horizon": "1d",
    "invalidation": "(1) 综合因子 |RankICIR| 不超过两成分中较强者（合成无增量，应只保留单因子）；"
                    "(2) delay=1 下 IC 翻号；"
                    "(3) prod_corr >= 0.85；"
                    "(4) turnover > 1；"
                    "(5) coverage < 0.6",
    "search_mode": "explore",
    "semantic_key": "volume_surge|-|intraday_structure|continuation|rank",
}

ITER_NOTE: dict = {
    "op_type": "compose_factor",
    "factor_family": "pvc",
    "parent_factor_id": "crypto_alpha_trend_money_rel_vwap_5d + crypto_alpha_trend_money_net_support_5d",
    "semantic_mutation": None,
    "hypothesis": "两个成分共享趋势资金识别、分别从价格与量两个维度刻画其交易位置，IC 层面信息互补"
                  "（iter1/iter2 已验证两成分 RankIC CumSum 均五年稳定正、prod_corr 均 <0.53）；"
                  "等权 rank 合成应提升 IC/IR 稳定性（研报：综合因子 ICIR 3.12 > 两成分）。"
                  "预注册悲观先验：两成分在 perp_1d+cost0.0015 下均因'中段IC/尾部组合撕裂'不可变现"
                  "（ls_netir -0.70/-1.13），compose 大概率只能改善 IC 不能修复尾部（参照 "
                  "comp_attention_burst_premium 判例：compose 改善 IC/IR 但净收益 plateau ~16% 不过门）。",
    "change": "新因子（compose）。在同一文件内重算 rel_vwap 与 net_support 两个日频子信号（参数与各自"
              "单因子 iter2 一致：5日分位窗/90%分位/20日平滑），各自截面 rank(pct) 后等权平均，"
              "shift(1) 广播到分钟。成分内部参数不做任何改动。",
    "expected": "|RankIC| 0.025~0.035（≥两成分），|RankICIR| 3.5~5.5，turnover 0.2~0.3；"
                "ls_netir -0.5~+0.8、ls_netret -5%~+15%（成分撕裂结构下不过门是基准预期，"
                "过门才意外）；prod_corr < 0.6。",
    "parent_iter": "rel_vwap iter2 / net_support iter2 (均为 modify_factor 20d平滑, REJECTED)",
    "reasoning": "用户指定的三因子路线最后一块拼图；同时用 compose 检验'价量二维合成是否有 IC 增量'，"
                 "无论过不过门都为该 semantic region 留下封顶证据。",
}


TYPE = "regular"

Q_WINDOW_DAYS = 5        # 过去 N 日分钟成交量分位数窗口（不含当日）
Q_QUANTILE = 0.90        # 趋势资金识别分位数
SMOOTH_DAYS = 20         # 日频因子平滑窗口（与两成分 iter2 一致）
MINUTES_PER_DAY = 1440
WARMUP_BARS = (Q_WINDOW_DAYS + SMOOTH_DAYS + 10) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_trend_money_composite_5d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "trend_money_composite",
    "category": "pvc",
}

SETTING = {
    "data_needed": ["close", "volume", "turnover"],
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


def _trend_thresholds(vol_arr: np.ndarray) -> np.ndarray:
    """vol_arr: (D, M, K)。返回每日阈值 (D, 1, K)，当日阈值=过去5日分钟量90%分位（不含当日）。"""
    D, M, K = vol_arr.shape
    thr = np.full((D, 1, K), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        # 未上市币种的窗口全 NaN，nanquantile 会抛 All-NaN 警告，属预期行为
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in range(Q_WINDOW_DAYS, D):
            win = vol_arr[d - Q_WINDOW_DAYS:d].reshape(Q_WINDOW_DAYS * M, K)
            thr[d, 0, :] = np.nanquantile(win, Q_QUANTILE, axis=0)
    return thr


def _rel_vwap(vol_arr, to_arr, trend_mask):
    """成分1：-log(趋势资金VWAP / 全日VWAP)，(D, K)。"""
    all_den = np.nansum(vol_arr, axis=1)
    all_num = np.nansum(to_arr, axis=1)
    t_den = np.where(trend_mask, vol_arr, 0.0).sum(axis=1)
    t_num = np.where(trend_mask, to_arr, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        all_vwap = np.where(all_den > EPS, all_num / np.maximum(all_den, EPS), np.nan)
        trend_vwap = t_num / np.maximum(t_den, EPS)
        ratio = trend_vwap / all_vwap
        rel = -np.log(ratio)
    valid = (t_den > EPS) & np.isfinite(all_vwap) & (all_vwap > 0)
    return np.where(valid, rel, np.nan)


def _net_support(close_arr, vol_arr, trend_mask):
    """成分2：(支撑量-阻力量)/(支撑量+阻力量)，(D, K)。"""
    trend_close = np.where(trend_mask, close_arr, np.nan)
    t_cnt = trend_mask.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_close = np.nansum(trend_close, axis=1) / np.maximum(t_cnt, 1)
    mean_close = np.where(t_cnt > 0, mean_close, np.nan)

    below = trend_mask & (close_arr < mean_close[:, None, :])
    above = trend_mask & (close_arr > mean_close[:, None, :])
    support = np.where(below, vol_arr, 0.0).sum(axis=1)
    resist = np.where(above, vol_arr, 0.0).sum(axis=1)
    total = support + resist
    out = np.full(support.shape, np.nan, dtype=np.float64)
    valid = total > EPS
    out[valid] = (support[valid] - resist[valid]) / total[valid]
    return out


def calc_factor(data_ctx: dict) -> pd.DataFrame:
    close = data_ctx["close"]
    volume = data_ctx["volume"]
    turnover = data_ctx["turnover"]
    idx = close.index
    columns = list(close.columns)

    day_codes, minute_pos, day_uniques, D, M = _day_grid(idx)

    rel_daily = np.full((D, len(columns)), np.nan, dtype=np.float64)
    ns_daily = np.full((D, len(columns)), np.nan, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(columns)}
    for cols in _chunk_columns(columns, CHUNK_SIZE):
        K = len(cols)
        C = np.full((D, M, K), np.nan, dtype=np.float32)
        V = np.full((D, M, K), np.nan, dtype=np.float32)
        T = np.full((D, M, K), np.nan, dtype=np.float32)
        C[day_codes, minute_pos, :] = close[cols].values
        V[day_codes, minute_pos, :] = volume[cols].values
        T[day_codes, minute_pos, :] = turnover[cols].values

        thr = _trend_thresholds(V)
        trend_mask = V > thr  # NaN 比较 -> False
        rel = _rel_vwap(V, T, trend_mask)
        ns = _net_support(C, V, trend_mask)

        j = [col_pos[c] for c in cols]
        rel_daily[:, j] = rel
        ns_daily[:, j] = ns
        del C, V, T, thr, trend_mask, rel, ns

    rel_df = pd.DataFrame(rel_daily, index=day_uniques, columns=columns)
    ns_df = pd.DataFrame(ns_daily, index=day_uniques, columns=columns)

    # 成分各自 5日平滑 -> 截面 rank 等权合成 -> shift(1)（只用已完成交易日）-> 广播回分钟
    rel_rank = rel_df.rolling(SMOOTH_DAYS, min_periods=SMOOTH_DAYS).mean().rank(axis=1, pct=True)
    ns_rank = ns_df.rolling(SMOOTH_DAYS, min_periods=SMOOTH_DAYS).mean().rank(axis=1, pct=True)
    comp = (rel_rank + ns_rank) / 2.0 - 0.5
    comp = comp.shift(1)

    factor = pd.DataFrame(index=idx, columns=columns, dtype=np.float32)
    for cols in _chunk_columns(columns, CHUNK_SIZE):
        part = comp[cols].reindex(idx.normalize())
        part.index = idx
        factor.loc[:, cols] = part.astype(np.float32)

    return factor.replace([np.inf, -np.inf], np.nan)
