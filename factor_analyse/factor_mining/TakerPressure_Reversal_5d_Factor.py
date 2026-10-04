"""taker 压力基线对照（V1，DIAGNOSTIC_ONLY）— 批次 pressure_reversal_x_liquidity_20260926。

本文件是预登记最小对照，回答"无条件时 5d 主动净流压力与未来收益的关系"，
用于界定交互因子（TakerPressure_x_Illiquidity_Factor）的增量含义。

    flow_5d = rolling_sum(2*taker_buy_quote_volume - quote_volume, 5)
              / rolling_sum(quote_volume, 5)
    factor  = -pct_rank(flow_5d)        [高 = 近期净卖出压力重]

预登记方向：reversal（净卖出压力后反弹 → factor_direction=+1）。
注意：库内 Net_Order_Flow_Factor（20d，direction=+1 延续）与本对照窗口/方向均不同；
若本对照 IS 无效（|IC|<0.02 或符号反），与交互主候选联合解读——主效应互相抵消
而交互存活恰是机制预测的形态之一。对照即使过门槛也仅记 DIAGNOSTIC_ONLY，
不进 OOS、不成为 best。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "taker_imbalance", "statement": "5d 主动净流量压力（signed taker flow）"},
    "context":   {"id": "-", "statement": "-"},
    "qualities": [],
    "direction": {"id": "reversal", "statement": "压力后价格恢复：净卖出压力重 → 未来跑赢（+1）"},
    "output":    {"id": "rank", "statement": "截面 rank（mad_rank 预处理）"},
    "mechanism": "基线对照：无状态条件时的压力-收益关系，供交互版本解释增量。",
    "fields":    ["quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "1d",
    "invalidation": "对照无独立投资含义；仅当 |IC|>=0.02 时作为机制基线记录。",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|-|-|reversal|rank",
    "batch_id": "pressure_reversal_x_liquidity_20260926",
    "batch_role": "control_base",
}

ITER_NOTE: dict = {
    "op_type":    "add_factor",
    "batch_id":   "pressure_reversal_x_liquidity_20260926",
    "batch_budget": "预登记：V1 本对照 + V3 交互主候选（TakerPressure_x_Illiquidity_Factor）"
                    "各 1 次 IS 评估 + 探针 + 至多 1 次 OOS（仅 V3 且 IS 全过时）；"
                    "V2 状态主效应复用 retail_friction_illiquidity_factor（ACCEPTED）与 "
                    "crypto_alpha_illiq_premium_20d 既有证据，不重复评估；不扫窗口/符号。",
    "hypothesis": "暂时性主动压力消退后价格恢复：5d 净卖出压力重的币未来 1d 跑赢"
                  "（压力消失后的回补）。与库内 20d 延续口径（Net_Order_Flow +1）不同期限。",
    "change":     "新建对照文件：factor = -pct_rank(rolling_sum(signed_flow,5)/rolling_sum(qv,5))。",
    "expected":   "中性偏无效：若 5d 基线为延续主导，rankIC 与 +1 方向相反或 |IC|<0.02——"
                  "该结果与交互存活相容（主效应抵消形态），不构成交互假设的反证。",
    "reasoning":  "research-frontier.md 关系#1 的最小对照：事件主效应须与状态主效应、交互"
                  "分开留痕；基线无效不阻止已登记的交互检验。",
    "semantic_mutation": None,
    "is_result":  "DIAGNOSTIC_ONLY：rankIC -0.0089（|·|<0.02）、t -2.69、net -49.1%/yr、sharpe -3.29、"
                  "turnover 0.553、coverage 0.9994。基线压力-反转关系不存在；符号为弱延续，与库内"
                  "Net_Order_Flow（20d, +1）方向一致。对照完成留痕，不进 OOS。",
    "corr_note":  "max|rho|=0.794 vs crypto_alpha_taker_buy_ratio_persist10（WARN，同 taker 族"
                  "预期内）；无 >= 0.85。",
}


TYPE = "regular"

META = {
    "factor_name": "TakerPressure_Reversal_5d_Factor",
    "author": "local",
    "level": "daily",
    "category": "order_flow",
    "description": "Baseline control: -rank of 5d signed net taker flow pressure (DIAGNOSTIC_ONLY, batch pressure_reversal_x_liquidity_20260926)",
}

SETTING = {
    "data_needed": ["quote_volume", "taker_buy_quote_volume"],
    "universe": "historical_top50",
    "warmup_bars": 20,
    "preprocessing": "mad_rank",
    "params": {"window": 5},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """返回 -pct_rank(5d signed net taker flow)。只用当日及历史数据，无未来函数。"""

    window = SETTING["params"]["window"]
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("SETTING.params.window must be a positive integer")

    quote_volume = data_ctx["quote_volume"].astype("float64")
    taker_buy_quote = data_ctx["taker_buy_quote_volume"].astype("float64")

    signed_flow = 2.0 * taker_buy_quote - quote_volume
    flow = signed_flow.rolling(window=window, min_periods=window).sum() / \
        quote_volume.rolling(window=window, min_periods=window).sum().replace(0.0, np.nan)
    return -flow.rank(axis=1, pct=True)
