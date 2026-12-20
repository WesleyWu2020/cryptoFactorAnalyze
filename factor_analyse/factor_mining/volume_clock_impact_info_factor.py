"""Volume-clock impact vs information move factor (5m HHI x signed daily return).

Hypothesis H4 of batch_5m_20261004: for the same signed daily move, moves whose
trading arrives concentrated in few high-activity 5m bars (high HHI) are
impact-driven and revert; moves with diffuse, uniform arrival (low HHI) are
information absorption and continue. Composite score: sign(ret_D) * (0.5 -
cs_rank(HHI_D)) — high-HHI up-moves are shorted, low-HHI up-moves held long,
and symmetrically for down-moves. Direction fixed a priori; if evidence shows
no conditional structure (interaction ≈ sign(ret) main effect), record as
"arrival pattern carries no incremental timing information", do not re-sign.

HHI is the GA fixed terminal volume_concentration_5m_daily (sum of squared
quote_volume shares, closed_utc_288_v2). Signal available after D 23:59:59.999
UTC; executed D+1 00:00 open.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "同样累计涨跌，成交集中在少数高活跃 bar（HHI 高）的移动更可能是大单冲击，价格向共识回归"
                  "（反转）；成交在日内均匀到达（HHI 低）的移动更像广泛参与的信息吸收，延续到次日。"
                  "日频无法测量'到达方式'，5m HHI 提供该维度；与纯日频反转的区分预测是交互项在"
                  "控制 sign(ret) 主效应后仍有截面排序力。",
    "change": "新建因子：sign(close/close[-1]-1) × (0.5 − 逐日截面 pct_rank(volume_concentration_5m_daily))；"
              "零收益或 HHI 缺失币日置 NaN；无平滑，warmup=1 日。",
    "expected": "高 HHI 移动次日反向、低 HHI 移动次日同向；合成分数 RankIC 为正。"
                "竞争解释：HHI 高只是低流动性小币特征、反转源于流动性溢价——HTML 分组中按成交额"
                "检查交互是否存活（诊断，不另起因子）。",
    "is_result": "REJECTED(STATISTICAL_REJECT) 2026-10-04: RankIC 0.0012, t=-0.11（无排序信息）；"
                 "trading_net 年化 -0.60 / sharpe -4.99 为零信号 + turnover 1.57 固定成本磨损叠加。"
                 "未跑 OOS；等成交额时钟对照未执行（未在预算内登记）。",
    "factor_family": "volume",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "volume_clock_structure",
              "statement": "成交到达集中度：日内 5m 成交额 HHI 与当日带符号收益的交互"},
    "context": None,
    "qualities": [],
    "direction": {"id": "regime_split",
                  "statement": "同因子双机制：高集中度（冲击型）走 reversal、低集中度（信息型）走 continuation，"
                               "符号由 sign(ret) 承载，事前固定"},
    "output": {"id": "bounded_score", "statement": "sign(ret)×(0.5−rank(HHI)) ∈ [-0.5,0.5]"},
    "mechanism": "集中到达的移动由少数大单冲击驱动，缺少广泛参与确认，价格偏离共识后回归；"
                 "分散到达的移动是信息驱动的一致交易，反映基本面重定价且未完成。",
    "fields": ["close", "volume_concentration_5m_daily"],
    "expected_horizon": "1d",
    "invalidation": "交互结构与纯 sign(ret) 主效应无增量（条件分组单调性不随 HHI 翻转）即构成局部反证；"
                    "不显著先检查样本与测量。",
    "search_mode": "explore",
    "semantic_key": "volume_clock_structure|-|-|regime_split|bounded_score",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "volume_clock_impact_vs_information",
    "proxy_id": "hhi_x_signed_return",
    "actors_and_constraint": "冲击型：少数大额执行者（机构调仓/止损）以市价单扫单，价格短暂偏离；"
                             "信息型：大量交易者在同一方向渐进成交。本地无账户身份，HHI 只是到达"
                             "形态的代理，不能直接识别参与者。",
    "payoff_channel": "冲击造成的偏离被套利资金拉回（反转收益）；信息移动在吸收完成前延续"
                      "（动量收益）。套利不能瞬时完成因为确认到达形态需要整日数据，且冲击时的"
                      "流动性约束使逆势承接有风险。",
    "state_and_timing": "效应按 D 日到达形态条件化；冲击型反转应在 D+1 日内兑现，故 1 日持有期；"
                        "信息型延续同样以 1 日为主要 horizon。",
    "observable_mapping": "5m quote_volume -> 日内 HHI（到达集中度）；日 close -> 移动方向。"
                          "证据级别：proxy（HHI 不是大单/机构的直接观测）。",
    "competing_explanation": "HHI 高 = 低流动性/小市值币属性，反转是流动性溢价而非到达形态。"
                             "区分预测：高成交额（top half）币日子样本中交互应存活；若仅存在于"
                             "低流动性长尾则支持竞争解释。",
    "novel_prediction": "控制 sign(ret) 后，HHI 的截面 rank 与次日收益符号相反；该条件结构"
                        "是纯日频 reversal 因子没有的。",
    "minimal_test": {
        "batch_id": "batch_5m_20261004",
        "candidates": ["volume_clock_impact_info_factor"],
        "controls": ["sign(ret) 纯日频反转基线（库内缓存相关性诊断，不单独跑正式评估）",
                     "HHI 主效应（volume_stability 家族缓存相关性诊断）"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 有效币日；|ret|>0 且 HHI 非 NaN。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01）。",
    },
    "source_and_transfer": "冲击 vs 信息型移动的到达形态区分是微观结构经典命题（Kyle/PIN 传统的"
                           "代理化推演），非特定论文的本地复现；本地 24/7 无收盘效应，UTC 日界"
                           "已在 DATA_PLAN 登记。",
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=1; n_groups=5",
    "window_units": {"intraday": "5m bars (fixed GA terminal)", "smoothing": "1 calendar day (ret lag)"},
    "quality_policy": "closed_utc_288 path policy inherited from provider; zero-move or missing HHI coin-days NaN",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "volume_clock_impact_info_factor", "author": "local",
        "level": "daily", "category": "volume",
        "description": "HHI-volume-clock x signed return: impact moves revert, diffuse moves continue"}

SETTING = {"data_needed": ["close", "volume_concentration_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 1, "preprocessing": "none", "params": {},
           "factor_direction": 1}


def calc_factor(data_ctx):
    close = data_ctx["close"]
    hhi = data_ctx["volume_concentration_5m_daily"]
    close, hhi = close.align(hhi, join="inner")
    ret = close / close.shift(1) - 1
    rank = hhi.rank(axis=1, pct=True)
    factor = np.sign(ret) * (0.5 - rank)
    factor = factor.where(ret.notna() & (ret != 0) & hhi.notna() & np.isfinite(hhi))
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
