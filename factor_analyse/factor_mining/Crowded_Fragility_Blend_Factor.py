"""拥挤 fragile 币混合溢价因子（Funding-Crowded Fragility Blend）。

组合（compose_factor，2026-09-25）：

    ivol60     = sqrt(var_60(ret) - cov_60(ret,mkt)^2 / var_60(mkt))   [Idio_Vol_Factor ACCEPTED 版]
    fund_rank  = 逐日截面 pct_rank(mean_20(funding))                   [当前多空拥挤度，T3]
    factor     = (pct_rank(ivol60) + fund_rank) / 2                    [两腿 rank 等权求和]

经济机制：IVOL 溢价（Ang et al.，做空彩票型脆弱币）的空头腿叠加 funding 拥挤 tilt。
高 IVOL × 高 funding = 拥挤的彩票多头：持仓饱和无边际买盘 + 平仓瀑布风险 + 资金费
磨损三重压力，应跑输；多头腿低 IVOL × 低 funding = 冷门无聊币（neglect 端）。
funding 单独作为 alpha 源已族灭（水平/偏离/波动三击，2026-09-13），但其作为
positioning 调节/tilt 是唯一未测角色；本实验回答：T3 信息源是否以任何角色
提供增量。探针已否决两个错误实现——居中调节版 ivol×(fund−0.5) 退化为纯
funding 排序（vs fund_rank ρ=0.94，funding 主效应伪装），秩乘积版非 op-types
登记的合法组合形式；最终采用 rank 等权求和（探针 max|ρ|=0.638 vs idio_vol）。

计算只使用当日及历史数据，无未来函数。funding 结算覆盖由数据派生时刻表支撑
（panel complete，强度有限，T3 固有不确性已在 ITER_NOTE 注明）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "funding_extreme+idio_vol",
                  "statement": "两事件源组合：残差波动（fragile 载体）+ funding 水平均值"
                               "（多空拥挤度），同向 premium 混合"},
    "context":   {"id": "-", "statement": "-"},
    "qualities": [],
    "direction": {"id": "premium",
                  "statement": "拥挤脆弱性折价：做空高 IVOL×高 funding 币（factor_direction=-1）"},
    "output":    {"id": "rank", "statement": "两腿逐日截面 pct_rank 等权求和，mad_rank 预处理"},
    "mechanism": "博彩偏好 + 杠杆多头拥挤双重高估 fragile 币；funding 族单独无 alpha（三击族灭），"
                 "本实验检验其作为空头腿 tilt 是否提供增量——若 ΔIC≈0 则 T3 维度任何角色均关闭。",
    "fields":    ["close", "funding"],
    "expected_horizon": "1d",
    "invalidation": "(1) IS 任一硬门槛 FAIL → funding 维度永久关闭（结论：T3 任何角色无增量）；"
                    "(2) 与 idio_vol_factor |rho| >= 0.85 且 sharpe 无增量 → REDUNDANCY；"
                    "(3) OOS 反号或衰减 >50%",
    "search_mode": "explore",
    "semantic_key": "funding_extreme+idio_vol|-|-|premium|rank",
}

ITER_NOTE: dict = {
    "op_type":    "compose_factor",
    "parent_iter": "Idio_Vol_Factor Iter1 ACCEPTED(2026-09-14, rankIC -0.062/sharpe 1.011) + "
                   "funding_extreme 族冻结记录(2026-09-13 三击: 水平/偏离/波动全部 STATISTICAL_REJECT)",
    "hypothesis": "IVOL 溢价空头腿叠加 funding 拥挤 tilt：高 IVOL×高 funding=拥挤彩票多头"
                  "（平仓瀑布+资金费磨损）应比纯 IVOL 排序更毒；多头腿低 IVOL×低 funding=冷门币。"
                  "funding 单独无 alpha（族三击），但与 IVOL 近正交（探针 corr(ivol_rank, fund_rank)"
                  " = -0.054）——若 funding 含真实负 IC（坟场记录 IC 弱且不稳），混合可分散；"
                  "若 ΔIC≈0 或更差，则 funding 维度彻底关闭。先验 P(IS pass) 中低，本实验首要价值"
                  "是定向关闭最后一个未测数据维度（T3 的 positioning 角色）。",
    "change":     "新建因子文件：factor = (pct_rank(ivol_60) + pct_rank(mean_20(funding)))/2。"
                  "探针否决记录：居中调节版 ivol×(fund−0.5) collapsed 为纯 funding（vs fund_rank "
                  "ρ=0.94，主效应伪装，弃）；秩乘积版非 op-types 合法组合形式（弃）；rank 等权求和 "
                  "max|ρ|=0.638 vs idio_vol（WARN，论证=成分腿 by construction）。",
    "expected":   "rankIC -0.05±0.02（IVOL 腿 -0.062 与 funding 腿 ≈-0.01 之间）；若 funding tilt "
                  "稀释则 sharpe < 1 → STATISTICAL_REJECT 即完成 funding 维度关闭判定；turnover "
                  "≤0.15；与 idio_vol_factor ρ≈0.64（WARN 预论证）。",
    "reasoning":  "轨迹审查：141 条日志中 premium 方向 80 次、continuation 33 次，funding_crowding "
                  "context 仅 1 用（large_move×funding REDUNDANCY 0.97）且 funding_confirm quality "
                  "0 用——T3 是唯一未测信息源。预登记决策规则：IS FAIL → 'funding 任何角色无增量'"
                  "写入结论关闭；IS PASS + OOS PASS → 接受；IS PASS + OOS FAIL → 谱系预算 1/3。",
    "semantic_mutation": None,
    "corr_note":  "全库 271 缓存逐日截面 Spearman：max|rho|=0.661 vs crypto_alpha_funding_carry（WARN）、"
                  "0.638 vs idio_vol_factor（WARN，成分腿 by construction 预论证）；无 >= 0.85。",
    "is_result":  "IS（2024~2025, rb=1, 5 组, trading_net）FAIL：rankIC -0.0413、ICIR -0.2334、t -3.051、"
                  "net +10.70%/yr、sharpe 0.6985<1、maxdd 0.1504、turnover 0.1892、coverage 0.9712；"
                  "gross +22.78%/yr sharpe 1.33。对照 IVOL 单腿（rankIC -0.062/sharpe 1.011）：funding "
                  "tilt 稀释而非增强（ΔIC -0.021、Δsharpe -0.31，turnover 0.118→0.189），与假设"
                  "方向的悲观先验一致。按预登记规则 → STATISTICAL_REJECT，T3 funding 维度任何角色"
                  "（alpha 源/positioning tilt）无增量，正式关闭。未跑 OOS（IS FAIL 不看 OOS）。",
}


TYPE = "regular"

META = {
    "factor_name": "Crowded_Fragility_Blend_Factor",
    "author": "local",
    "level": "daily",
    "category": "composite",
    "description": "Equal-rank blend of IVOL and funding crowding: short crowded fragile coins (direction -1)",
}

SETTING = {
    "data_needed": ["close", "funding"],
    "universe": "historical_top50",
    "warmup_bars": 70,
    "preprocessing": "mad_rank",
    "params": {"ivol_window": 60, "funding_window": 20, "funding_min_periods": 10},
    "factor_direction": -1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """返回 IVOL×funding 拥挤度 rank 等权混合因子矩阵。

    ``data_ctx`` 为 date(升序) × instrument 的矩阵字典；``rolling`` 与
    ``pct_change`` 沿时间轴（axis 0）进行，每个值只依赖当日及之前的数据；
    ``rank(axis=1)`` 只用当日截面信息。
    """

    p = SETTING["params"]
    w_ivol = p["ivol_window"]
    if isinstance(w_ivol, bool) or not isinstance(w_ivol, int) or w_ivol < 2:
        raise ValueError("SETTING.params.ivol_window must be an integer >= 2")
    w_fund = p["funding_window"]
    if isinstance(w_fund, bool) or not isinstance(w_fund, int) or w_fund < 1:
        raise ValueError("SETTING.params.funding_window must be a positive integer")

    close = data_ctx["close"].astype("float64")
    funding = data_ctx["funding"].astype("float64")

    ret = close.pct_change(periods=1)
    mkt = ret.mean(axis=1)
    var_i = ret.rolling(window=w_ivol, min_periods=w_ivol).var()
    cov_im = ret.rolling(window=w_ivol, min_periods=w_ivol).cov(mkt)
    mvar = mkt.rolling(window=w_ivol, min_periods=w_ivol).var()
    resid_var = var_i - cov_im.pow(2).div(mvar.replace(0.0, np.nan), axis=0)
    ivol_rank = np.sqrt(resid_var.clip(lower=0.0)).rank(axis=1, pct=True)

    fund_mean = funding.rolling(window=w_fund, min_periods=p["funding_min_periods"]).mean()
    fund_rank = fund_mean.rank(axis=1, pct=True)

    return (ivol_rank + fund_rank).div(2.0)
