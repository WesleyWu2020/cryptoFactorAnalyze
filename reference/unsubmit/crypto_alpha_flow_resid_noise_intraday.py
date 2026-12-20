import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SEMANTIC_PLAN（add_factor 强制，五维 id 均取自 schema-vocabulary.md）
# 字段映射：用户口径 dollar_volume == H5 的 turnover（分钟成交额，T1）
# ---------------------------------------------------------------------------
SEMANTIC_PLAN: dict = {
    "event":     {"id": "volume_instability",
                  "statement": "分钟成交额流的离散度结构；本因子取其对价格回归后的残差波动"
                               "（不可被价格解释的量能噪声），区别于已被否决的 raw CV 口径"},
    "context":   {"id": "-", "statement": "无状态条件"},
    "qualities": [{"id": "intraday_structure",
                   "statement": "信息来自日内分钟级量价回归残差，而非日频聚合量"}],
    "direction": {"id": "premium",
                  "statement": "unsigned 慢变特征，符号由先验固定：资金流不可解释噪声高 ="
                               " 知情/冲击型交易密集，收割其风险溢价（或反向，由 IS 定号）"},
    "output":    {"id": "rank", "statement": "截面 rank 打分"},
    "mechanism": "日内分钟 turnover 中能被 close 解释的部分是机械性的价量共动；"
                 "回归残差波动刻画脱离价格节奏的资金噪声（大宗冲击/知情交易/做市缺席），"
                 "噪声异常高的币承载流动性冲击风险，截面上形成可收割溢价。",
    "fields":    ["close", "dollar_volume"],
    "expected_horizon": "1d",
    "invalidation": "IS |RankIC| <= 0.01（信号不存在）；或与 factor_base 内 illiq/volume "
                    "类因子 max|rho| >= 0.85（机制已被库内因子吸收，无增量）",
    "search_mode": "explore",
    "semantic_key": "volume_instability|-|intraday_structure|premium|rank",
}

# ---------------------------------------------------------------------------
# ITER_NOTE（四字段必填）
# ---------------------------------------------------------------------------
ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "factor_family": "liq",
    "hypothesis": "iter2 六图诊断：主失败模式是 gross 好 net 差——gross L/S ~+9%/yr，"
                  "但 turnover~1.0 × cost 0.0015 ≈ 25%/yr 拖累双向通杀。日内残差噪声本身是"
                  "慢变特征（premium 类），日频裸值的高换手主要来自测量噪声而非信号更新。"
                  "GP OOS 先验：Tier A 幸存公式 85% 带 ts_decay 外壳（w=20 最多），平滑在"
                  "保留 gross 的同时大幅压换手（intraday-operators.md §4）。",
    "change": "日频因子值（当日 23:59）先做 ewm(halflife=10, min_periods=10) 时序平滑"
              "（≈ GP ts_decay w=20），再落回当日 decision bar；方向维持 iter2 的负号"
              "（做多低噪声安静币），其余不动。",
    "expected": "turnover 1.0 -> 0.15~0.35；成本拖累 25% -> 4~7%/yr；|RankIC| 0.046 持平"
                "或微升（0.04~0.055）；ls_netret_ann -0.156 -> +0.02~0.08（大概率仍低于 "
                "0.20 门槛，若如此说明纯平滑救不回，需要 mask 提升 gross）；maxdd 0.43 -> "
                "0.2~0.35。",
    "parent_iter": 2,
    "reasoning": "AGENTS.md：promising but costly → 先 smoothing，且平滑只压成本不改信号"
                 "语义（semantic_key 不变）。iter2 的 Turnover 图显示换手稳定无尖峰，"
                 "是结构性偏高，ewm 直接对症。",
    "old_param": "smoothing = none",
    "new_param": "ewm(halflife=10, min_periods=10) ≈ ts_decay w=20",
    "prod_corr_note": "iter1/2 max|rho|=0.7704（WARN 区）：平滑通常不改变与库内因子的"
                      "量级相关，预期仍在 0.7~0.8，持续观察不触发 0.85 拒线即可。",
}

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_flow_resid_noise_intraday",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "intraday_flow_residual_noise",
    "category": "liq",
}

SETTING = {
    "data_needed": ["close", "turnover"],   # turnover == dollar_volume（分钟成交额）
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 30240,                   # 21 天：1 个完整日 + ewm halflife=10 的预热
}

MIN_MINUTES = 120  # 当日有效分钟数下限，不足输出 NaN（防稀疏分钟污染截面）
SMOOTH_HALFLIFE = 10  # ewm 半衰期（天）≈ GP ts_decay w=20 外壳


def _daily_resid_noise(close_vals: np.ndarray, dv_vals: np.ndarray,
                       day_bounds: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    """逐日块计算 turnover ~ close 的残差 std / 均 turnover，列向量化。"""
    out: dict[int, np.ndarray] = {}
    for s, e in day_bounds:
        X = close_vals[s:e].astype(np.float64)
        Y = dv_vals[s:e].astype(np.float64)
        valid = np.isfinite(X) & np.isfinite(Y) & (X > 0) & (Y > 0)
        n = valid.sum(axis=0).astype(np.float64)

        Xc = np.where(valid, X, 0.0)
        Yc = np.where(valid, Y, 0.0)
        with np.errstate(all="ignore"):
            xm = Xc.sum(axis=0) / n
            ym = Yc.sum(axis=0) / n
            sxx = (Xc * Xc).sum(axis=0) - n * xm * xm
            syy = (Yc * Yc).sum(axis=0) - n * ym * ym
            sxy = (Xc * Yc).sum(axis=0) - n * xm * ym
            sxx = np.maximum(sxx, 1e-12)
            resid_var = (syy - sxy * sxy / sxx) / np.maximum(n, 1.0)
            resid_std = np.sqrt(np.clip(resid_var, 0.0, None))
            val = resid_std / np.where(ym > 0, ym, np.nan)

        val[~np.isfinite(val)] = np.nan
        val[n < MIN_MINUTES] = np.nan
        out[e - 1] = val.astype(np.float32)  # 落在当日最后一个 bar（完整日即 23:59）
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    dv = data_ctx["turnover"]

    idx = close.index
    day_id = idx.normalize().values.astype("datetime64[D]")
    # 逐日块边界（index 已按时间排序）
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(idx)]])
    day_bounds = list(zip(starts.tolist(), ends.tolist()))

    daily_vals = _daily_resid_noise(close.values, dv.values, day_bounds)

    # 组装日频矩阵（行=各日最后 bar 的序号，列=symbol），做时序平滑后再落回分钟轴
    rows = sorted(daily_vals.keys())
    daily_mat = np.stack([daily_vals[r] for r in rows], axis=0)  # (n_days, n_symbols)
    daily_df = pd.DataFrame(daily_mat)
    smoothed = daily_df.ewm(halflife=SMOOTH_HALFLIFE, min_periods=SMOOTH_HALFLIFE).mean()

    result = np.full(close.shape, np.nan, dtype=np.float32)
    smoothed_vals = smoothed.to_numpy(dtype=np.float32)
    for i, row in enumerate(rows):
        result[row, :] = -smoothed_vals[i, :]  # iter2 sign flip：做多低噪声安静币，做空高噪声投机币

    return pd.DataFrame(result, index=idx, columns=close.columns)
