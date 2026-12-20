"""Absorbed taker-buying factor (daily taker imbalance x 5m flow-price divergence).

Hypothesis H2 of batch_5m_20261004: coins with positive daily taker imbalance
(aggressive buying) but a low intraday flow-price correlation experienced
absorption — passive sellers filled the buying without price concession.
Informed-accumulation prior (fixed a priori, direction +1): heavy absorbed
buying predicts positive next-day returns as private information resolves.
Competing suppression prior (would be direction -1): overhead supply
continues to cap price. If evidence is flat or favors suppression stably,
record it as the empirical answer for this proxy; do not flip and re-run.

Score (pre-registered): within the f̄>0 subset each day, factor =
pct_rank(f̄) * pct_rank(-flow_price_corr); f̄<=0 or missing coins are NaN
(support ~20-30 coins/day). f̄ = 2*Σtaker_buy_quote/Σquote_volume - 1.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "主动买入大但价格不涨 = 被动卖方吸收。知情积累解释：买方有耐心、卖方在出货，后续私有信息"
                  "兑现正收益（方向+1）；压制解释：上方抛压沉重继续跌（方向-1）。两条解释同向可测："
                  "背离度越高，知情解释预测次日越正、压制解释预测越负。事前选择知情方向的理由："
                  "top50 永续中持续的大额被动挂卖更可能是分发出货而非新信息。",
    "change": "新建因子：f̄>0 子集内，factor = pct_rank(2*Σtaker_buy_quote/Σquote_volume−1) × "
              "pct_rank(−flow_price_corr_5m_daily)；子集外 NaN；无平滑。",
    "expected": "背离度最高（高买入+高吸收）的币次日收益为正；在 D 日收益≈0 的子样本上排序力仍存在"
                "（区分于跌多反弹）；f̄ 主效应或 corr 主效应单独不构成同序。",
    "is_result": "REJECTED(STATISTICAL_REJECT+insufficient_evidence) 2026-10-04: RankIC +0.0188, t=1.32，"
                 "方向与事前一致；f̄>0 稀疏（~5-8 币/日，258/728 日全 NaN）功效不足；trading_net 年化 -0.18。"
                 "相关性门控 max|ρ|=0.449 无换皮。未跑 OOS。",
    "factor_family": "order_flow",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "taker_imbalance",
              "statement": "日频主动买入失衡 f̄=2Σb/Σq−1>0（加权 taker 买压）"},
    "context": None,
    "qualities": [{"id": "taker_confirm",
                   "statement": "5m 流价相关 flow_price_corr 低 = 主动流被吸收（确认/条件质量）"}],
    "direction": {"id": "continuation",
                  "statement": "被吸收的持续主动买压沿原方向延续（知情积累），符号事前固定 +1"},
    "output": {"id": "rank", "statement": "子集内两个 pct_rank 的乘积，每日每币一个分数"},
    "mechanism": "知情买方分批被动吸收筹码时价格被卖方流动性压制，信息兑现前形成可延续的漂移；"
                 "与'压力消退恢复'不同，这里预测的是沿买入方向的延续。",
    "fields": ["quote_volume", "taker_buy_quote_volume", "flow_price_corr_5m_daily"],
    "expected_horizon": "1d",
    "invalidation": "背离度与次日收益的预设正关系稳定为负构成局部反证（压制解释胜出）；"
                    "与 f̄ 主效应排序恒等则记为无增量。",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|-|taker_confirm|continuation|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "absorbed_flow_information",
    "proxy_id": "taker_imbalance_x_flow_price_corr",
    "actors_and_constraint": "知情买方（私有信息、执行耐心）vs 被动卖方（库存/出货）。约束：买方不愿打"
                             "价格所以分批吸收；卖方挂单提供流动性。身份不可由 OHLCV 直接验证，属推测。",
    "payoff_channel": "私有信息在后续 1 日兑现，吸收期价格未充分反映信息 → 正漂移；不能立即套利"
                      "消除因为吸收行为本身隐藏了信息强度。",
    "state_and_timing": "仅在买入压力为正且流价背离（吸收状态）时生效；持续型吸收（非单笔）才有"
                        "信息含义，日内 corr 低是整日统计。",
    "observable_mapping": "日频 taker 买额/成交额 = 主动买压水平；5m corr(f, r) 低 = 流量未推动价格"
                          "（吸收代理，非做市库存直接观测）。证据级别：proxy。",
    "competing_explanation": "压制解释：上方套牢/派发抛压沉重 → 次日续跌（方向 -1）。区分预测："
                             "知情解释下背离度最高的币次日最正；压制解释下最负。D 日收益≈0 子样本"
                             "上两解释预测差最大。",
    "novel_prediction": "买入压力为正子集内，-corr(f,r) 的截面 rank 与次日开盘收益正交于正压力水平"
                        "且为正；纯 taker 失衡主效应（库内已有）不承载该条件结构。",
    "minimal_test": {
        "batch_id": "batch_5m_20261004",
        "candidates": ["absorbed_taker_buy_factor"],
        "controls": ["f̄ 主效应（子集内 rank(f̄) 单独，DIAGNOSTIC_ONLY）",
                     "−corr 主效应（rank(−corr) 单独，DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 3,
        "support": "f̄>0 且 flow_price_corr 非 NaN 币日；预期每日 20-30 币，<10 币的日期子集不排序"
                   "（rank 仍计算但记入质量）。",
        "decision": "主候选过 IS 全门槛才跑一次 OOS；对照只作机制诊断，恒 DIAGNOSTIC_ONLY。",
    },
    "source_and_transfer": "知情交易被流动性吸收的微观结构推演（Kyle 传统的代理化表达），非特定论文"
                           "本地复现；f̄ 用日频 H5 字段、corr 用 5m 终端，混合频率已在 DATA_PLAN 登记。",
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant.h5 (daily taker fields) + data/crypto_quant_5m (corr terminal)",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars for corr terminal; daily taker fields from H5",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=1; n_groups=5",
    "window_units": {"intraday": "5m bars (GA terminal corr)", "smoothing": "none"},
    "quality_policy": "closed_utc_288 path policy for corr; f̄>0 subset; min support 10 coins/day",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "absorbed_taker_buy_factor", "author": "local",
        "level": "daily", "category": "order_flow",
        "description": "Positive taker imbalance absorbed by passive sellers (low 5m flow-price corr)"}

SETTING = {"data_needed": ["quote_volume", "taker_buy_quote_volume", "flow_price_corr_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 0, "preprocessing": "none", "params": {},
           "factor_direction": 1}

_MIN_SUPPORT = 10


def calc_factor(data_ctx):
    q = data_ctx["quote_volume"]
    b = data_ctx["taker_buy_quote_volume"]
    corr = data_ctx["flow_price_corr_5m_daily"]
    q, b = q.align(b, join="inner")
    corr = corr.reindex(index=q.index, columns=q.columns)

    fbar = 2 * b / q.where(q > 0) - 1
    subset = fbar.gt(0) & fbar.notna() & corr.notna()
    n_subset = subset.sum(axis=1)

    rank_f = fbar.where(subset).rank(axis=1, pct=True)
    rank_c = (-corr).where(subset).rank(axis=1, pct=True)
    factor = (rank_f * rank_c).where(subset & (n_subset >= _MIN_SUPPORT).to_numpy()[:, None])
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
