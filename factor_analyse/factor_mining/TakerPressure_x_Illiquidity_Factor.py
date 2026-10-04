"""taker 压力 × 事前非流动性交互因子（V3 主候选）— 批次 pressure_reversal_x_liquidity_20260926。

回答的机制问题（research-frontier.md 关系#1）：暂时性主动买卖压力在高冲击成本
（非流动）币上产生更大偏离并随后恢复；在流动币上压力更可能含信息而延续。

    flow_5d    = rolling_sum(2*taker_buy_quote_volume - quote_volume, 5)
                 / rolling_sum(quote_volume, 5)
    amihud_60  = mean_60(|ret| / (quote_volume + eps))
    factor     = (0.5 - pct_rank(flow_5d)) * (pct_rank(amihud_60) - 0.5)

结构：纯交互（两腿均居中）。非流动 cohort 内：净卖出压力重 → 因子大（做多反弹）、
净买入压力重 → 因子小（做空回落）；流动 cohort 内镜像小 tilt（延续方向）。
高 IVOL 已知 premium 与此正交来源：本因子赌的是**响应方向随状态翻转**，
不是"谁是 fragile 币"。

计算只使用当日及历史数据（状态 amihud 用 60d 滞后窗口，满足"冲击前状态"要求），
无未来函数。截面 rank 只用当日截面信息。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "taker_imbalance", "statement": "5d 主动净流量压力（signed taker flow）"},
    "context":   {"id": "liquidity_bucket", "statement": "冲击前非流动性状态（60d amihud 截面分位）"},
    "qualities": [],
    "direction": {"id": "reversal",
                  "statement": "非流动 cohort 压力反转：卖出压力重 → 反弹做多（factor_direction=+1）"},
    "output":    {"id": "rank", "statement": "双居中秩乘积，mad_rank 预处理"},
    "mechanism": "流动性供给：非流动币上主动流的价格冲击大且含信息少，压力消退后恢复；"
                 "流动币上主动流更可能含信息而延续。",
    "fields":    ["close", "quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "1d",
    "invalidation": "(1) IS |rankIC| < 0.02 或与 +1 方向不一致；(2) trading_net sharpe < 1；"
                    "(3) 去掉状态项后排序不变（状态无增量）；(4) OOS 反号或衰减 >50%",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|liquidity_bucket|-|reversal|rank",
    "batch_id": "pressure_reversal_x_liquidity_20260926",
    "batch_role": "main_candidate",
    "MECHANISM_CARD": {
        "mechanism_id": "taker_flow_pressure_response",
        "proxy_id": "signed_taker_flow_5d_x_amihud_60d",
        "actors_and_constraint": "流动性提供者（做市/限价单）在非流动币上承接主动流需要库存风险补偿，"
                                 "资本约束使其无法在压力期立即平补 → 价格偏离持续至压力消退；"
                                 "参与者身份为推测，日频数据不能辨认做市商库存。",
        "payoff_channel": "压力期接盘者承担逆向选择+库存成本，由压力消退后的恢复收益补偿；"
                          "非流动币补偿更大。若压力是信息性的（知情主动买），则方向相反。",
        "state_and_timing": "事前非流动性（60d amihud）放大响应；效应在 t+1 开盘后持有期内兑现，"
                            "因日频下压力消退与回补跨日完成。",
        "observable_mapping": "signed taker flow（T2）→ 主动压力代理（direct 方向，proxy 强度）；"
                             "amihud=|ret|/qv（T1）→ 冲击成本状态（proxy，混合波动成分）。",
        "competing_explanation": "压力本身含信息（知情交易）→ 任何状态下都延续而非恢复；"
                                 "区分预测：非流动 cohort 内卖出压力后反弹（本机制）vs 继续跌（竞争机制）。",
        "novel_prediction": "相对库内全部 taker_imbalance 水平实验（chronic premium，已 20 击）："
                            "新增预测是响应方向随事前流动性状态翻转，且纯交互构造与两主效应近零相关。",
        "minimal_test": "批次 pressure_reversal_x_liquidity_20260926：V1 基线 + 本交互 + "
                        "复用状态主效应证据；horizon=1d；IS 2024-01-01..2025-12-31；"
                        "支持标准：每日截面有效币 >= 44（探针实测 mean 49）；预算 2 IS eval + ≤1 OOS。",
        "source_and_transfer": "research-frontier.md 关系#1（Pástor-Stambaugh 流动性状态框架的"
                               "日频 perp 推演，股票证据，本地可检验性待验证）。",
    },
}

ITER_NOTE: dict = {
    "op_type":    "compose_factor",
    "batch_id":   "pressure_reversal_x_liquidity_20260926",
    "batch_budget": "预登记：V1 基线对照（TakerPressure_Reversal_5d_Factor）+ 本主候选各 1 次 IS；"
                    "V2 状态主效应复用 retail_friction（ACCEPTED）/crypto_alpha_illiq_premium_20d 证据；"
                    "不扫窗口/符号/权重；V3 IS 全过才跑 1 次 OOS；否则批次结束写 SEARCH_REVIEW。",
    "hypothesis": "非流动币上 5d 主动卖出压力后价格恢复（做多反弹）、买入压力后回落（做空）；"
                  "流动币镜像弱延续。纯交互构造使两主效应（压力水平、非流动水平）被居中消除，"
                  "若 |rankIC| >= 0.02 且符号 +，即为响应方向随状态翻转的直接证据——这是库内 "
                  "20 余次 taker 水平实验从未检验过的预测。",
    "change":     "新建主候选：factor = (0.5 - pct_rank(flow_5d)) * (pct_rank(amihud_60) - 0.5)；"
                    "flow 与库内 Net_Order_Flow_Factor 同族构造（5d 窗口）；amihud 纯 |ret|/qv "
                    "（无 trade_count，与 ACCEPTED friction 因子区分）。",
    "expected":   "探针实测构造与两主效应近零相关（双居中），与库 max|rho|=0.636"
                  "（crypto_alpha_illiq_premium_20d，值域同向非换皮）；若机制成立 rankIC  modest"
                  " (+0.02~+0.05，日频 top50 交互效应先验偏保守)，turnover 中低（状态慢变）；"
                  "若 |IC|<0.02 → 响应方向无状态翻转证据，机制记 predictive_failure。",
    "reasoning":  "research-frontier.md 关系#1 + 规则 11 机制探索：词表 59 event 全覆盖但"
                  "event×state 交互几乎未检（funding_crowding 唯一一次还是 0.97 冗余）；"
                  "taker 字段 20 击全在'水平 premium'代理，压力-响应关系未测。",
    "parent_iter": "null（新关系）；对照 V1: TakerPressure_Reversal_5d_Factor",
    "semantic_mutation": None,
    "is_result":  "STATISTICAL_REJECT（多门槛 FAIL）：rankIC +0.0057<0.02、rankICIR 0.035<0.10、"
                  "t 1.77<2、net -8.0%/yr<0、sharpe -0.44<1、maxdd 0.283>0.25；turnover 0.532、"
                  "coverage 0.9876。预登记的区分性预测（响应方向随事前非流动性翻转）未获支持："
                  "纯交互与两主效应及全库缓存近零相关（max|rho|=0.345），IC 端无信号非换皮伪影。"
                  "联合 V1（基线弱延续）解读：5d taker 压力在本 universe 以延续/噪声为主，"
                  "不存在可交易的流动性条件反转。按预登记批次结束，未跑 OOS。",
    "corr_note":  "全库缓存 max|rho|=0.345（crypto_alpha_taker_buy_ratio_persist10），WARN 数 0——"
                  "纯交互构造与一切库内因子正交，符合设计。",
}


TYPE = "regular"

META = {
    "factor_name": "TakerPressure_x_Illiquidity_Factor",
    "author": "local",
    "level": "daily",
    "category": "order_flow",
    "description": "Interaction: 5d taker pressure response flips with pre-event illiquidity (batch pressure_reversal_x_liquidity_20260926)",
}

SETTING = {
    "data_needed": ["close", "quote_volume", "taker_buy_quote_volume"],
    "universe": "historical_top50",
    "warmup_bars": 70,
    "preprocessing": "mad_rank",
    "params": {"flow_window": 5, "amihud_window": 60, "eps": 1e-5},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """返回双居中交互因子矩阵。只用当日及历史数据，无未来函数。"""

    p = SETTING["params"]
    w_flow = p["flow_window"]
    w_amihud = p["amihud_window"]
    for w in (w_flow, w_amihud):
        if isinstance(w, bool) or not isinstance(w, int) or w < 1:
            raise ValueError("SETTING.params windows must be positive integers")
    eps = p["eps"]

    close = data_ctx["close"].astype("float64")
    quote_volume = data_ctx["quote_volume"].astype("float64")
    taker_buy_quote = data_ctx["taker_buy_quote_volume"].astype("float64")

    signed_flow = 2.0 * taker_buy_quote - quote_volume
    flow = signed_flow.rolling(window=w_flow, min_periods=w_flow).sum() / \
        quote_volume.rolling(window=w_flow, min_periods=w_flow).sum().replace(0.0, np.nan)
    amihud = (close.pct_change(periods=1).abs() / (quote_volume + eps)) \
        .rolling(window=w_amihud, min_periods=w_amihud).mean()

    flow_c = flow.rank(axis=1, pct=True).sub(0.5)
    amihud_c = amihud.rank(axis=1, pct=True).sub(0.5)
    return flow_c.mul(amihud_c).mul(-4.0)  # ×(-4)：使"非流动+卖出压力"端为正（做多反弹），量纲归一到 ~[-1,1]
