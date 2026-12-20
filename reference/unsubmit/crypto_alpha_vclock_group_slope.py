import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SEMANTIC_PLAN（add_factor 强制，五维 id 均取自 schema-vocabulary.md）
# 字段映射：dollar_volume == H5 的 turnover（分钟成交额，T1）
# ---------------------------------------------------------------------------
SEMANTIC_PLAN: dict = {
    "event":     {"id": "volume_clock_structure",
                  "statement": "量能时钟结构：按累计 turnover 把日内时间轴等分为 12 格，"
                               "格子均收益序列对格序的斜率——价格是否随量能时间系统性漂移"
                               "（GP mode4 vclock 族，OOS 先验 Tier C=未探索）"},
    "context":   {"id": "-", "statement": "无状态条件"},
    "qualities": [],
    "direction": {"id": "continuation",
                  "statement": "量能时钟上顺势漂移的币次日延续（iter1 IS RankIC +0.0185 "
                               "证伪原 reversal 假设，direction 按 IS 证据更正；"
                               "做空侧边缘更强：量能时钟下行币持续被抛售）"},
    "output":    {"id": "rank", "statement": "截面 rank 打分"},
    "mechanism": "日历时钟下的日内趋势可能只是流动性时段的机械产物；量能时钟把快/慢交易"
                 "时段拉到同一信息密度上，此时仍有方向性漂移 = 真实的知情/情绪推动，"
                 "而这种推动在 crypto 日频上倾向次日反转（零售追涨杀跌的过度延伸）。",
    "fields":    ["close", "dollar_volume"],
    "expected_horizon": "1d",
    "invalidation": "IS |RankIC| <= 0.01（Tier C 无幸存先验，信号可能根本不存在）；"
                    "或 RankIC 显著为正（reversal 假设证伪，实际为 continuation）",
    "search_mode": "explore",
    "semantic_key": "volume_clock_structure|-|-|continuation|rank",
}

# ---------------------------------------------------------------------------
# ITER_NOTE（四字段必填）
# ---------------------------------------------------------------------------
ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "factor_family": "rev",
    "semantic_mutation": "volume_clock_structure|-|-|reversal|rank -> "
                         "volume_clock_structure|-|-|continuation|rank"
                         "（iter1 IS RankIC +0.0185 证伪 reversal，direction 字段更正，"
                         "代码侧无额外改动——本因子输出 signed slope，continuation 即保持原号）",
    "hypothesis": "iter1 六图诊断：信号真实且独立（RankIC +0.0185/IR 3.3 稳定上行，"
                  "prod_corr 0.128），gross ~+15%/yr 但 turnover 1.56 -> 成本拖累 ~43%/yr "
                  "是唯一死因。vclock 斜率日频剧烈翻号是换手来源；若其底层是慢变的"
                  "资金流结构特征（知情推动的持续性），ts_decay 平滑能保留 gross 同时"
                  "把成本压到可存活区间（GP Tier A 外壳先验：85% 幸存公式带 w=20 衰减）。",
    "change": "日频因子值（当日 23:59）先做 ewm(halflife=10, min_periods=10) 时序平滑"
              "（≈ ts_decay w=20），再落回当日 decision bar；其余不动。",
    "expected": "turnover 1.56 -> 0.15~0.35；成本拖累 43% -> 4~9%/yr；|RankIC| 0.019 持平"
                "或微升（慢变成分若真实，平滑去噪后 IC 应更稳）；ls_netret_ann -0.276 -> "
                "+0.03~0.10。风险提示：年度 gross 27->12->8 衰减，若 2024 段 gross 已低于 "
                "10%，即使零成本也难过 0.20 门槛——本轮同时是对'信号是否已衰减死'的检验。",
    "parent_iter": 1,
    "reasoning": "AGENTS.md：promising but costly -> 先 smoothing。与谱系1 的区别：那里"
                 " gross 只有 9% 且全是 1 日反转短成分，平滑必死；这里 gross 15% 且 demeaned "
                 "显示 group0 做空边缘是结构性持续做空流，慢变概率更高，平滑值得一试。",
    "old_param": "smoothing = none",
    "new_param": "ewm(halflife=10, min_periods=10) ≈ ts_decay w=20",
}

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_vclock_group_slope",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "intraday_volume_clock_group_slope",
    "category": "rev",
}

SETTING = {
    "data_needed": ["close", "turnover"],   # turnover == dollar_volume（分钟成交额）
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 30240,                   # 21 天：1 个完整日 + ewm halflife=10 预热
}

N_BINS = 12          # 量能时钟格数
MIN_MINUTES = 360    # 当日有效分钟下限（12 格 x 30 分钟，signal-contract 规则 7）
SMOOTH_HALFLIFE = 10  # ewm 半衰期（天）≈ ts_decay w=20 外壳


def _daily_vclock_slope(ret: np.ndarray, dv: np.ndarray,
                        day_bounds: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    """逐日块：按累计 turnover 等分 N_BINS 格，格均收益对格序的斜率。列向量化。"""
    g_idx = np.arange(N_BINS, dtype=np.float64)
    mx = g_idx.mean()
    w = (g_idx - mx) / ((g_idx - mx) ** 2).sum()   # 斜率权重，常数向量

    out: dict[int, np.ndarray] = {}
    for s, e in day_bounds:
        X = dv[s:e].astype(np.float64)       # turnover（时钟通道，只用成交量代理）
        Y = ret[s:e].astype(np.float64)      # 分钟收益（signed）
        valid = np.isfinite(X) & np.isfinite(Y) & (X > 0)
        n = valid.sum(axis=0).astype(np.float64)

        Xc = np.where(valid, X, 0.0)
        cum = np.cumsum(Xc, axis=0)
        total = cum[-1]
        with np.errstate(all="ignore"):
            frac = cum / np.where(total > 0, total, np.nan)
        bin_idx = np.floor(frac * N_BINS).astype(np.int64)
        bin_idx = np.clip(bin_idx, 0, N_BINS - 1)
        bin_idx = np.where(valid, bin_idx, -1)

        # 各格收益和与计数：(N_BINS, n_symbols)
        bin_sum = np.zeros((N_BINS, X.shape[1]), dtype=np.float64)
        bin_cnt = np.zeros((N_BINS, X.shape[1]), dtype=np.float64)
        Yc = np.where(valid, Y, 0.0)
        for g in range(N_BINS):
            m = bin_idx == g
            bin_sum[g] = np.where(m, Yc, 0.0).sum(axis=0)
            bin_cnt[g] = m.sum(axis=0)

        with np.errstate(all="ignore"):
            bin_mean = bin_sum / np.where(bin_cnt > 0, bin_cnt, np.nan)   # (N_BINS, n_symbols)
            slope = np.nansum(w[:, None] * bin_mean, axis=0)

        # 任一格为空（时钟坍缩）或有效分钟不足 -> NaN
        bad = (bin_cnt == 0).any(axis=0) | (n < MIN_MINUTES) | ~(total > 0)
        slope[bad] = np.nan
        slope[~np.isfinite(slope)] = np.nan
        out[e - 1] = slope.astype(np.float32)  # 落在当日最后一个 bar（完整日即 23:59）
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    dv = data_ctx["turnover"]

    # 分钟收益（全序列 pct_change，跨日首根分钟用前一日收盘，数据 <= t 无未来函数）
    ret = close.pct_change(fill_method=None)

    idx = close.index
    day_id = idx.normalize().values.astype("datetime64[D]")
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(idx)]])
    day_bounds = list(zip(starts.tolist(), ends.tolist()))

    daily_vals = _daily_vclock_slope(ret.values, dv.values, day_bounds)

    # 组装日频矩阵（行=各日最后 bar 的序号，列=symbol），时序平滑后落回分钟轴
    rows = sorted(daily_vals.keys())
    daily_mat = np.stack([daily_vals[r] for r in rows], axis=0)  # (n_days, n_symbols)
    smoothed = pd.DataFrame(daily_mat).ewm(
        halflife=SMOOTH_HALFLIFE, min_periods=SMOOTH_HALFLIFE).mean()

    result = np.full(close.shape, np.nan, dtype=np.float32)
    smoothed_vals = smoothed.to_numpy(dtype=np.float32)
    for i, row in enumerate(rows):
        result[row, :] = smoothed_vals[i, :]

    return pd.DataFrame(result, index=idx, columns=close.columns)
