"""Taker flow-beta to market net flow (daily input, rb=3).

Batch batch_flowbeta_vwap_20261009 / 1: coins whose net taker flow co-moves
strongly with the market-wide net taker flow are second-order vehicles of
market-level speculation waves: when aggregate flow surges they are chased the
farthest above fair, then give back over the next 3 days
(factor_direction=-1). Competing explanation: high flow-beta = mainstream,
permanently-attended coins carrying an attention/liquidity premium (+).
Sign-distinguishable. Distinct from tested market_coupling (return corr),
activity_comovement (quote_volume corr), liquidity_beta (amihud loadings) —
this is the taker-FLOW covariance dimension, zero prior records.

flow_beta_i(t) = corr_20d(f_i, f_mkt), f = 2*taker_buy_quote_volume/quote_volume - 1
f_mkt(t) = equal-weight mean of f across valid universe members on day t.
Signal day t -> D+1 open, held 3 days, 5 groups, IS 2024-01-01..2025-12-31.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "净 taker 流对市场聚合净 taker 流的滚动相关（流量 beta）高的币，是市场级投机"
                  "波的二阶载具：市场流量冲高时被边际追涨盘推至最贵，随后 3 日回吐（direction=-1）。"
                  "区别于已测的收益相关（market_coupling）、成交额相关（activity_comovement）、"
                  "流动性载荷（liquidity_beta）——流量共变维度零记录。",
    "change": "新建因子：f = 2*tbuy/q − 1（日频）；f_mkt = 有效币等权均值；flow_beta = "
              "20d rolling corr(f_i, f_mkt)（min_periods=15，窗口内方差退化 → NaN）。",
    "expected": "flow-beta 高的币 3 日 next-open 收益更低；若显著为正则支持关注溢价竞争解释。",
    "factor_family": "flow",
    "evidence_plan_ref": "outputs/factor_mine_flowbeta_vwap_20261009/evidence_plan_flowbeta.json#ep_flowbeta_rb3_20261009_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT) 2026-10-09: rb=3 IS rank_ic +0.0047 (|·|<0.02, rank_t +0.75；"
                 "Pearson ic -0.0112/t=-1.71)，与 direction=-1 反号且无排序信息；trading_net 年化 -0.08 / "
                 "sharpe -0.40 / maxdd 0.30 / turnover 0.19，全门槛 FAIL。组合波动低（0.18）但毛经济学"
                 "为零——flow-beta 维度无信号。实现注记：首版 f_mkt 用全样本均值去均值被 check_cutoff "
                 "回放抓获（未来函数），改为 rolling.corr 窗口内去均值后复验通过（max_abs_diff 8.7e-15）。"
                 "未跑 OOS。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "taker_imbalance",
              "statement": "个币净 taker 流对市场聚合净 taker 流的共动水平（流量 beta）"},
    "context": {"id": "-", "statement": ""},
    "qualities": [],
    "direction": {"id": "reversal",
                  "statement": "流量二阶载具在市场流量冲高后的 3 日回吐，符号事前固定为负（做空高 beta）"},
    "output": {"id": "rank", "statement": "20d 滚动相关直接截面排序"},
    "mechanism": "市场级投机流量波的截面载荷：谁与市场流量共振，谁在波峰被过度定价。",
    "fields": ["taker_buy_quote_volume", "quote_volume"],
    "expected_horizon": "3d",
    "invalidation": "flow-beta 与次日及未来 3 日收益稳定正相关 → 关注溢价竞争解释胜出；"
                    "不显著先查样本与流量度量质量。",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|-|-|reversal|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "flow_beta_crowded_rotation",
    "proxy_id": "rolling20_corr_coin_netflow_market_netflow",
    "actors_and_constraint": "追涨型参与者（推测散户动量盘，无账户数据）按市场级流量信号交易，"
                             "流量 beta 高的币吸收最大比例的追涨流量；约束：流量冲击不可持续。",
    "payoff_channel": "二阶载具币在流量波峰被推高，波退后回落至基本面路径，承担回吐；"
                      "低 beta 币（独立流量结构）被相对忽视。",
    "state_and_timing": "20d 滚动窗口的状态量；效应在 D+1 开盘后 3 日窗口：流量波的消退需要"
                        "多个交易日完成。",
    "observable_mapping": "日频净 taker 流 f=2b/q−1 与市场等权聚合流的滚动相关 → 流量共动载荷"
                          "（proxy，非账户级共振行为）；证据级别：proxy。",
    "competing_explanation": "高 flow-beta = 主流高关注币，有永久性关注/流动性溢价 → +。"
                             "区分：关注溢价解释下效应应稳定为正且与成交额规模正相关；二阶载具"
                             "解释下效应集中在市场流量极端日之后。本批次仅符号区分。",
    "novel_prediction": "净 taker 流对市场净 taker 流的 20d 相关截面与未来 3 日收益负相关；"
                        "流量共变维度零历史记录。",
    "minimal_test": {
        "batch_id": "batch_flowbeta_vwap_20261009",
        "candidates": ["taker_flow_beta_rotation_factor"],
        "controls": ["market_coupling_factor 缓存值 rank 相关（DIAGNOSTIC_ONLY）"],
        "direction": -1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "20d 窗口 ≥15 有效币日；流方差退化 → NaN；市场聚合流每日 ≥10 有效币；覆盖率 ≥ 60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "投机流量波与二阶载具的回吐为市场微观结构推演（非特定论文）；"
                           "与经典 price beta（BAB 家族）不同变量：载荷对象是流量而非收益。",
}

DATA_PLAN: dict = {
    "input_mode": "daily",
    "source": "data/crypto_quant.h5",
    "source_snapshot_ref": "run-date H5 snapshot",
    "source_bar_frequency": "daily",
    "output_frequency": "daily",
    "bar_scope_utc": "UTC day",
    "signal_available_at": "D 日 close 后（日频字段）",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "n/a", "smoothing": "20 calendar days (rolling corr, min_periods=15)"},
    "quality_policy": "q>0, tbuy in [0,q], finite; degenerate variance -> NaN; no fill",
    "aggregation_version": "n/a (daily H5 fields)",
}

TYPE = "regular"

META = {"factor_name": "taker_flow_beta_rotation_factor", "author": "local",
        "level": "daily", "category": "flow",
        "description": "20d rolling corr of coin net taker flow to market net taker flow; "
                       "short high flow-beta second-order speculation vehicles (rb=3)"}

SETTING = {"data_needed": ["taker_buy_quote_volume", "quote_volume"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "none", "params": {"window": 20},
           "factor_direction": -1}

_WINDOW = 20
_MIN_PERIODS = 15


def calc_factor(data_ctx):
    tbuy = data_ctx["taker_buy_quote_volume"]
    q = data_ctx["quote_volume"]
    valid = q.notna() & tbuy.notna() & (q > 0) & (tbuy >= 0) & (tbuy <= q)
    f = (2.0 * tbuy / q - 1.0).where(valid)

    n_mkt = f.notna().sum(axis=1)
    f_mkt = f.mean(axis=1).where(n_mkt >= 10)

    # 滚动相关在窗口内对两序列各自去均值（全样本均值是未来函数）；
    # rolling.corr 对窗口内成对完整观测计算，天然因果。
    factor = f.rolling(_WINDOW, min_periods=_MIN_PERIODS).corr(f_mkt)
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
