import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SEMANTIC_PLAN（add_factor 强制，五维 id 均取自 schema-vocabulary.md）
# 字段映射：dollar_volume == H5 的 turnover（分钟成交额，T1）；
#           市场收益由 close 截面等权聚合自给（T1，无外部依赖）
# ---------------------------------------------------------------------------
SEMANTIC_PLAN: dict = {
    "event":     {"id": "volume_instability",
                  "statement": "分钟资金流的离散度结构；本变体用市场累计收益（而非自身价格）"
                               "作回归元，残差波动 = 不随市场系统性共动的异质资金噪声"},
    "context":   {"id": "-", "statement": "无状态条件"},
    "qualities": [{"id": "intraday_structure",
                   "statement": "信息来自日内分钟级资金流对市场收益的回归残差"}],
    "direction": {"id": "premium",
                  "statement": "unsigned 慢变特征，符号由 IS 定：高异质噪声 = 脱离大盘的"
                               "投机churn（彩票化），或反向的知情交易溢价"},
    "output":    {"id": "rank", "statement": "截面 rank 打分"},
    "mechanism": "分钟资金流里随市场累计收益共动的部分是系统性风险再平衡/指数化交易；"
                 "对市场回归的残差波动刻画个币脱离大盘的独立资金churn——做市缺席或"
                 "投机资金主导的证据，截面上形成可收割溢价（方向待 IS 定号）。",
    "fields":    ["close", "dollar_volume"],
    "expected_horizon": "1d",
    "invalidation": "IS |RankIC| <= 0.01；或与谱系1（residual vs close）一样 gross 上界"
                    "低于门槛（同族量级问题）；或 prod_corr >= 0.85",
    "search_mode": "explore",
    "semantic_key": "volume_instability|-|intraday_structure|premium|rank",
}

# ---------------------------------------------------------------------------
# ITER_NOTE（四字段必填）
# ---------------------------------------------------------------------------
ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "liq",
    "hypothesis": "GP OOS 先验 Tier A：residual_std(money_flow, X) 族 n~11 条幸存、"
                  "med 2026 netret 0.10~0.18 / sharpe 2.1~3.6，X 的幸存取值包括市场收益"
                  "（intraday-operators.md §4）。谱系1 用 X=close（自身价格），残差="
                  "价格解释不了的量噪声，gross 上界 ~9% 不够门槛；本轮 X=市场累计收益，"
                  "残差=不随大盘共动的异质资金噪声，截面上的区分度来源不同（系统性 vs "
                  "个体性），是 GP 幸存公式里 X 的另一主要取值。",
    "change": "新建因子：市场分钟收益=全宇宙 close pct_change 截面等权均值，日内累计得"
              " market_cum_return；每币每 UTC 日用当日分钟 turnover ~ market_cum_return 做"
              " OLS，取残差 std / 当日均 turnover（量纲归一），落当日 23:59 decision bar。"
              "裸算子，无平滑/mask/lag。",
    "expected": "|RankIC| 0.01~0.04（符号待定）；turnover 0.5~1.0（裸值）；coverage > 0.8；"
                "prod_corr 预期 0.6~0.85（与库内流动性族同宗，WARN 区风险如实披露）。"
                "已知风险：谱系1 证明同族 gross 量级可能天然低于 0.20 门槛，本轮同时检验"
                "'换回归元能否改变截面排序结构'。",
    "reasoning": "用户放开字段约束后的最高点先验空白：Tier A residual_std 族的 X=市场收益"
                 "变体本地零记录，且市场收益从 close 截面自给不引入新数据风险。同 key 已有"
                 "3 次失败（降权区域），本轮的合法性来自回归元实质变化（机制从个体价格"
                 "解释切换到市场共动解释），ITER_NOTE 如实记录该血缘。",
    "prod_corr_note": "若 max|rho| 落在 0.6~0.85 WARN 区，将论证与谱系1 及库内 gp_auto 的"
                      "截面排序差异；>= 0.85 直接放弃该方向。",
}

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_flow_resid_mkt_intraday",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "intraday_flow_residual_market",
    "category": "liq",
}

SETTING = {
    "data_needed": ["close", "turnover"],   # turnover == dollar_volume；市场收益由 close 截面自给
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 2880,                    # 2 天，算子只需 1 个完整日 + pct_change 预热
}

MIN_MINUTES = 240  # 当日有效分钟数下限，不足输出 NaN（防稀疏分钟污染截面）


def _daily_resid_mkt(dv: np.ndarray, mkt_cum: np.ndarray,
                     day_bounds: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    """逐日块计算 turnover ~ market_cum_return 的残差 std / 均 turnover，列向量化。"""
    out: dict[int, np.ndarray] = {}
    for s, e in day_bounds:
        Y = dv[s:e].astype(np.float64)                 # (n_min, n_sym) 资金流
        x = mkt_cum[s:e].astype(np.float64)            # (n_min,) 市场累计收益（全日共享）
        valid_y = np.isfinite(Y) & (Y > 0)
        valid_x = np.isfinite(x)
        n = valid_y.sum(axis=0).astype(np.float64)

        if valid_x.sum() < MIN_MINUTES:
            continue  # 整个市场序列都不可用，当日全 NaN

        x_c = np.where(valid_x, x, 0.0)
        n_x = valid_x.sum()
        xm = x_c.sum() / n_x
        sxx = (x_c * x_c).sum() - n_x * xm * xm
        if sxx <= 1e-18:
            continue  # 市场当天无波动，回归无意义

        Yc = np.where(valid_y, Y, 0.0)
        # 联合有效掩码：symbol 分钟有效且市场分钟有效
        joint = valid_y & valid_x[:, None]
        nj = joint.sum(axis=0).astype(np.float64)
        Xj = np.where(joint, x[:, None], 0.0)
        Yj = np.where(joint, Y, 0.0)
        with np.errstate(all="ignore"):
            xmj = Xj.sum(axis=0) / nj
            ymj = Yj.sum(axis=0) / nj
            sxxj = (Xj * Xj).sum(axis=0) - nj * xmj * xmj
            syyj = (Yj * Yj).sum(axis=0) - nj * ymj * ymj
            sxyj = (Xj * Yj).sum(axis=0) - nj * xmj * ymj
            sxxj = np.maximum(sxxj, 1e-18)
            resid_var = (syyj - sxyj * sxyj / sxxj) / np.maximum(nj, 1.0)
            resid_std = np.sqrt(np.clip(resid_var, 0.0, None))
            val = resid_std / np.where(ymj > 0, ymj, np.nan)

        val[~np.isfinite(val)] = np.nan
        val[(nj < MIN_MINUTES) | (n < MIN_MINUTES)] = np.nan
        out[e - 1] = val.astype(np.float32)  # 落在当日最后一个 bar（完整日即 23:59）
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    dv = data_ctx["turnover"]

    # 市场分钟收益：截面等权均值（T1 自给），日内累计
    ret = close.pct_change(fill_method=None)
    mkt_ret = ret.mean(axis=1, skipna=True)

    idx = close.index
    day_id = idx.normalize().values.astype("datetime64[D]")
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(idx)]])
    day_bounds = list(zip(starts.tolist(), ends.tolist()))

    # 日内累计市场收益（每日重置）
    mkt_cum = np.zeros(len(idx), dtype=np.float64)
    mkt_vals = mkt_ret.values.astype(np.float64)
    for s, e in day_bounds:
        seg = mkt_vals[s:e]
        seg = np.where(np.isfinite(seg), seg, 0.0)
        mkt_cum[s:e] = np.cumsum(seg)

    daily_vals = _daily_resid_mkt(dv.values, mkt_cum, day_bounds)

    result = np.full(close.shape, np.nan, dtype=np.float32)
    for row, vals in daily_vals.items():
        result[row, :] = vals

    return pd.DataFrame(result, index=idx, columns=close.columns)
