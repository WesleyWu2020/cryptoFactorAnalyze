import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SEMANTIC_PLAN（add_factor 强制，五维 id 均取自 schema-vocabulary.md）
# 字段映射：dollar_volume == H5 的 turnover（分钟成交额，T1）
# ---------------------------------------------------------------------------
SEMANTIC_PLAN: dict = {
    "event":     {"id": "illiquidity_level",
                  "statement": "单位量能的波动响应（弹性口径）：分钟 |ret| 对分钟 turnover "
                               "回归的斜率 × 均 turnover，量纲化为'平均成交额分钟对应的预期 "
                               "|ret|'；与 ratio/level 变体同属 illiquidity_level 但统计量不同"
                               "（弹性 vs 水平），刻画微观结构脆弱度而非冲击成本水平"},
    "context":   {"id": "-", "statement": "无状态条件"},
    "qualities": [{"id": "intraday_structure",
                   "statement": "信息来自日内分钟级量价回归斜率，而非日频聚合量"}],
    "direction": {"id": "premium",
                  "statement": "unsigned 慢变特征，符号由先验/IS 数据确定：高弹性=量能冲击下"
                               "价格过度反应的脆弱币（彩票/博弈盘），或反向"},
    "output":    {"id": "rank", "statement": "截面 rank 打分"},
    "mechanism": "健康币的分钟波动随成交额亚线性增长（深度吸收冲击）；脆弱币的波动对成交额"
                 "弹性过高，同样的资金流入引起过大价格响应 = 做市深度薄/博弈资金主导，"
                 "截面上形成可收割溢价（方向待 IS 定号）。",
    "fields":    ["close", "dollar_volume"],
    "expected_horizon": "1d",
    "invalidation": "IS |RankIC| <= 0.01；或与库内 illiq 类因子 max|rho| >= 0.85"
                    "（level 口径已两次 REDUNDANCY，弹性口径若无增量同样关闭）",
    "search_mode": "explore",
    "semantic_key": "illiquidity_level|-|intraday_structure|premium|rank",
}

# ---------------------------------------------------------------------------
# ITER_NOTE（四字段必填）
# ---------------------------------------------------------------------------
ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "liq",
    "hypothesis": "GP OOS 先验 Tier B：slope(return_abs|price_range_pct, turnover|money_flow)"
                  "少量幸存（intraday-operators.md §4）。与谱系1（residual_std，已冻结）机制"
                  "不同：residual 是'价格解释不了的量噪声'，slope 是'波动对量能的弹性'——"
                  "前者是方差结构，后者是响应结构。高弹性币 = 深度薄、冲击下过度反应，"
                  "预期存在脆弱性溢价（或反向流动性溢价）。",
    "change": "新建因子：每币每 UTC 日，分钟 |ret|（close pct_change 绝对值）对分钟 "
              "turnover 做 OLS，斜率 × 当日均 turnover（量纲归一，剔除规模代理），"
              "落当日 23:59 decision bar。裸算子，无平滑/mask/lag。",
    "expected": "IS |RankIC| 0.01~0.03（符号待定）；turnover 0.5~1.0（裸日频值偏高，"
                "若信号成立下一轮加 ts_decay）；coverage > 0.8；主要风险：与库内 "
                "illiquidity level 因子（gp_auto 族，前科 corr 0.97）弹性口径仍然高相关，"
                "prod_corr 是本轮的关键判据。",
    "reasoning": "谱系1教训：level/ratio 口径的非流动性溢价已被库内 gp_auto 吸收"
                 "（REDUNDANCY ×2），residual 口径 gross 上界 ~9% 够不到 0.20 门槛。"
                 "弹性是 Tier A/B 里最后一个未试过的两字段统计量，且 GP 先验独立于 ratio 族。",
    "prod_corr_note": "illiquidity_level premium 两次 REDUNDANCY（corr 0.97）都是 level 口径；"
                      "弹性=斜率×均量，与水平量的截面排序可能显著不同，以 --prod-corr 实测为准。",
}

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_vol_volume_elasticity_intraday",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "intraday_vol_volume_elasticity",
    "category": "pvc",
}

SETTING = {
    "data_needed": ["close", "turnover"],   # turnover == dollar_volume（分钟成交额）
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 2880,                    # 2 天，算子只需 1 个完整日 + pct_change 预热
}

MIN_MINUTES = 120  # 当日有效分钟数下限，不足输出 NaN（防稀疏分钟污染截面）


def _daily_elasticity(ret_abs: np.ndarray, dv: np.ndarray,
                      day_bounds: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    """逐日块计算 slope(|ret|, turnover) * mean(turnover)，列向量化。"""
    out: dict[int, np.ndarray] = {}
    for s, e in day_bounds:
        X = dv[s:e].astype(np.float64)        # turnover（自变量）
        Y = ret_abs[s:e].astype(np.float64)   # |ret|（因变量）
        valid = np.isfinite(X) & np.isfinite(Y) & (X > 0) & (Y >= 0)
        n = valid.sum(axis=0).astype(np.float64)

        Xc = np.where(valid, X, 0.0)
        Yc = np.where(valid, Y, 0.0)
        with np.errstate(all="ignore"):
            xm = Xc.sum(axis=0) / n
            ym = Yc.sum(axis=0) / n
            sxx = (Xc * Xc).sum(axis=0) - n * xm * xm
            sxy = (Xc * Yc).sum(axis=0) - n * xm * ym
            slope = sxy / np.maximum(sxx, 1e-12)
            val = slope * np.where(xm > 0, xm, np.nan)  # 量纲化：平均成交额分钟的预期 |ret|

        val[~np.isfinite(val)] = np.nan
        val[n < MIN_MINUTES] = np.nan
        out[e - 1] = val.astype(np.float32)  # 落在当日最后一个 bar（完整日即 23:59）
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    dv = data_ctx["turnover"]

    # 分钟收益（全序列 pct_change，跨日边界的第一根分钟用前一日收盘，数据 <= t 无未来函数）
    ret_abs = close.pct_change(fill_method=None).abs()

    idx = close.index
    day_id = idx.normalize().values.astype("datetime64[D]")
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(idx)]])
    day_bounds = list(zip(starts.tolist(), ends.tolist()))

    daily_vals = _daily_elasticity(ret_abs.values, dv.values, day_bounds)

    result = np.full(close.shape, np.nan, dtype=np.float32)
    for row, vals in daily_vals.items():
        result[row, :] = vals

    return pd.DataFrame(result, index=idx, columns=close.columns)
