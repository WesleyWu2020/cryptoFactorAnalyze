import os
import warnings

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "volume_surge", "statement": "分钟成交量超过过去5日分钟量90%分位=趋势资金（大单）在交易"},
    "context":   {"id": "-", "statement": "-"},
    "qualities": [
        {"id": "intraday_structure", "statement": "信息来自日内分钟量价结构（趋势资金分钟识别+分钟VWAP），非日频聚合"},
    ],
    "direction": {"id": "continuation", "statement": "趋势资金成交均价低于全日均价=其在低位吸筹/拿到好价格，"
                  "跟随知情资金的持仓意图，未来跑赢；买贵=追高透支，未来跑输（研报IC为负，故取负号对齐方向）"},
    "output":    {"id": "bounded_score", "statement": "5日平滑截面 rank 后做滞回十分位离散分（buf=0.05），压住日频重洗"},
    "mechanism": "用过去5日分钟成交量90%分位识别当日的趋势资金交易分钟；趋势资金成交VWAP相对全日VWAP"
                 "的高低，刻画知情资金的成交位置：低位放量成交=吸筹痕迹（看多），高位放量成交=追高/派发"
                 "痕迹（看空）。价格维度信号，与后续净支撑量（量维度）互补。",
    "fields":    ["volume", "turnover"],
    "expected_horizon": "1d",
    "invalidation": "(1) |RankIC| < 0.01（A股结论无法迁移到 crypto perp）；"
                    "(2) delay=1 下 IC 翻号且 delay=0 才强=不可执行的收盘抢跑信号；"
                    "(3) prod_corr >= 0.85；"
                    "(4) turnover > 1（5日平滑应足以压换手）；"
                    "(5) coverage < 0.6",
    "search_mode": "explore",
    "semantic_key": "volume_surge|-|intraday_structure|continuation|rank",
}

ITER_NOTE: dict = {
    "op_type": "transform_factor",
    "factor_family": "pvc",
    "parent_factor_id": "crypto_alpha_trend_money_rel_vwap_5d",
    "semantic_mutation": "volume_surge|-|intraday_structure|continuation|rank -> "
                         "volume_surge|-|intraday_structure|continuation|bounded_score"
                         "（输出维：自由rank -> 滞回十分位离散分，信号本身不变）",
    "hypothesis": "iter1/iter2 对比证明：毛 edge 是 1~3d 快信号（5d 平滑 gross +24.7%/yr，20d 平滑只剩 "
                  "+3.4%/yr，平滑弹性≈-1），纯平滑路线数学封顶。语义日志唯一未证伪的换手治理杠杆="
                  "分箱滞回（close_location_extremeshort 教训：'极端度因子换手治理需分箱滞回非平滑'）。"
                  "恢复 5d 平滑保住快信号，用十分位+0.05 缓冲带的滞回分箱替换自由 rank：排名只在跨越"
                  "分位边界±buffer 时才变，截面排序大体保留而日频重洗消除。",
    "change": "换手治理机制替换：SMOOTH_DAYS 20 -> 5（恢复 iter1 快信号），rank 输出改为滞回十分位"
              "（sticky decile, buf=0.05, 见 _sticky_decile）；信号计算（5日分位窗/90%分位/-log比率/"
              "5日平滑/shift(1)）不变。两个改动点不可分割：滞回对 20d 慢信号无意义（已是低换手），"
              "必须配快信号才有毛 edge 可保。",
    "expected": "turnover 0.26 -> 0.10~0.20；gross 回到 iter1 量级 20~25%/yr；net -10.9% -> +5%~+15%；"
                "|RankIC| 0.033 -> 0.025~0.032（分箱损失部分截面信息）。预注册封顶算术：过 0.20 净门需 "
                "gross>28%@turnover0.15，iter1 gross 仅 24.7%，通过概率低；本迭代目的是定量封存最后一个"
                "未证伪杠杆。",
    "parent_iter": "rel_vwap iter2 (modify_factor 20d平滑, REJECTED: 毛edge随平滑衰减)",
    "reasoning": "iter2 证明成本不是唯一问题——20d 平滑把毛 edge 也杀了。正确问题表述：'如何在不平滑"
                 "信号的前提下压换手'，滞回分箱是唯一对症机制。",
    "old_param": "smooth=20, 自由rank输出",
    "new_param": "smooth=5, 滞回十分位(buf=0.05)输出",
}


TYPE = "regular"

Q_WINDOW_DAYS = 5        # 过去 N 日分钟成交量分位数窗口（不含当日）
Q_QUANTILE = 0.90        # 趋势资金识别分位数
SMOOTH_DAYS = 5          # 日频因子平滑窗口
N_BUCKETS = 10           # 滞回分箱数
HYSTERESIS_BUF = 0.05    # 滞回缓冲带（rank 单位）
MINUTES_PER_DAY = 1440
WARMUP_BARS = (Q_WINDOW_DAYS + SMOOTH_DAYS + 10) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_trend_money_rel_vwap_5d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "trend_money_rel_vwap",
    "category": "pvc",
}

SETTING = {
    "data_needed": ["volume", "turnover"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list, chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _day_grid(index: pd.DatetimeIndex):
    """把分钟 index 映射到 (day_code, minute_pos_in_day) 整数网格。

    返回 (day_codes, minute_pos, day_uniques, n_days, max_minutes)。
    对缺分钟/不规则交易日稳健（按实际出现顺序填充，不假设完整 1440 分钟）。
    """
    day = index.normalize()
    day_codes, day_uniques = pd.factorize(day)
    counts = np.bincount(day_codes)
    minute_pos = np.concatenate([np.arange(c) for c in counts]) if len(counts) else np.array([], dtype=int)
    return day_codes, minute_pos, day_uniques, len(day_uniques), int(counts.max()) if len(counts) else 0


def _trend_minute_stats(vol_arr: np.ndarray, to_arr: np.ndarray):
    """vol_arr/to_arr: (D, M, K) 分钟量/额。返回每日趋势资金相对均价 (D, K)。"""
    D, M, K = vol_arr.shape
    rel = np.full((D, K), np.nan, dtype=np.float64)

    # 全日 VWAP（分母>0 才有效）
    all_den = np.nansum(vol_arr, axis=1)
    all_num = np.nansum(to_arr, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        all_vwap = np.where(all_den > EPS, all_num / np.maximum(all_den, EPS), np.nan)

    thr = np.full((D, 1, K), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        # 未上市币种的窗口全 NaN，nanquantile 会抛 All-NaN 警告，属预期行为
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in range(Q_WINDOW_DAYS, D):
            win = vol_arr[d - Q_WINDOW_DAYS:d].reshape(Q_WINDOW_DAYS * M, K)
            thr[d, 0, :] = np.nanquantile(win, Q_QUANTILE, axis=0)

    trend_mask = vol_arr > thr  # NaN 比较 -> False
    trend_vol = np.where(trend_mask, vol_arr, 0.0)
    trend_to = np.where(trend_mask, to_arr, 0.0)
    t_den = trend_vol.sum(axis=1)
    t_num = trend_to.sum(axis=1)
    valid = (t_den > EPS) & np.isfinite(all_vwap) & (all_vwap > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        trend_vwap = t_num / np.maximum(t_den, EPS)
        ratio = trend_vwap / all_vwap
        rel_out = -np.log(ratio)
    rel[valid] = rel_out[valid]
    return rel


def _sticky_decile(rank_arr: np.ndarray, nb: int = N_BUCKETS, buf: float = HYSTERESIS_BUF) -> np.ndarray:
    """滞回十分位：rank 跨入相邻分位边界 ±buf 之外才换箱，否则保持原箱。

    rank_arr: (D, K)，取值 [0,1]，NaN 表示当日无信号（保持原箱，不触发调仓）。
    返回箱内代表值 (bucket+0.5)/nb - 0.5，(D, K)，全程无未来函数（逐日递推只用 ≤d 的 rank）。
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


def calc_factor(data_ctx: dict) -> pd.DataFrame:
    volume = data_ctx["volume"]
    turnover = data_ctx["turnover"]
    idx = volume.index
    columns = list(volume.columns)

    day_codes, minute_pos, day_uniques, D, M = _day_grid(idx)

    rel_daily = np.full((D, len(columns)), np.nan, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(columns)}
    for cols in _chunk_columns(columns, CHUNK_SIZE):
        K = len(cols)
        V = np.full((D, M, K), np.nan, dtype=np.float32)
        T = np.full((D, M, K), np.nan, dtype=np.float32)
        V[day_codes, minute_pos, :] = volume[cols].values
        T[day_codes, minute_pos, :] = turnover[cols].values
        rel = _trend_minute_stats(V, T)
        j = [col_pos[c] for c in cols]
        rel_daily[:, j] = rel
        del V, T, rel

    daily = pd.DataFrame(rel_daily, index=day_uniques, columns=columns)

    # 5日平滑 -> 截面 rank -> 滞回十分位（压住日频重洗）-> shift(1)（只用已完成交易日）-> 广播回分钟
    smoothed = daily.rolling(SMOOTH_DAYS, min_periods=SMOOTH_DAYS).mean()
    ranked = smoothed.rank(axis=1, pct=True)
    sticky = pd.DataFrame(
        _sticky_decile(ranked.values), index=ranked.index, columns=ranked.columns
    )
    sticky = sticky.shift(1)

    factor = pd.DataFrame(index=idx, columns=columns, dtype=np.float32)
    for cols in _chunk_columns(columns, CHUNK_SIZE):
        part = sticky[cols].reindex(idx.normalize())
        part.index = idx
        factor.loc[:, cols] = part.astype(np.float32)

    return factor.replace([np.inf, -np.inf], np.nan)
