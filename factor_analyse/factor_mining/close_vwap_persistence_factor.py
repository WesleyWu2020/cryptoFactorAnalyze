"""Persistent close-vs-intraday-VWAP gap (5m terminal, daily output, rb=3).

Batch batch_flowbeta_vwap_20261009 / 3: coins whose close persistently prints
above the day's 5m VWAP (close_vwap_gap_5m_daily, GA terminal closed_utc_288_v2)
show active absorption into the close — informed hands lifting the price away
from the volume-weighted consensus (accumulation / rising holder cost basis) —
and should outperform over 3 days (factor_direction=+1). Competing
explanation: persistent positive gap = chase overextension that reverts back
to VWAP (-). Sign-distinguishable. Distinct from tested vwap_basis_factor
(daily H5 VWAP, rejected) and close_location (range geometry CLV,
REDUNDANCY) — this is the 5m-terminal VWAP basis, zero prior records.

Signal available after D 23:59:59.999 UTC; executed D+1 00:00 open; held 3
days; 5 groups; IS 2024-01-01..2025-12-31.
"""
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "收盘持续高于日内 5m VWAP = 尾盘有资金主动脱离成交共识价承接（吸筹/持仓成本抬升）"
                  "结构，未来 3 日收益更高（direction=+1）。区别于 vwap_basis（H5 日频口径，已测拒）"
                  "与 close_location（区间几何，REDUNDANCY）——5m 终端口径零记录。",
    "change": "新建因子：close_vwap_gap_5m_daily 的 20 日 rolling mean（min_periods=15），"
              "无截面处理，factor_direction=+1。",
    "expected": "持久正偏离的币 3 日 next-open 收益更高；若显著为负则支持'追涨超买回归'竞争解释。",
    "factor_family": "flow",
    "evidence_plan_ref": "outputs/factor_mine_flowbeta_vwap_20261009/evidence_plan_vwappersist.json#ep_vwappersist_rb3_20261009_v1",
    "is_result": "REDUNDANCY_REJECT 2026-10-09（零标签否决）：相关性门控 max|ρ|=0.9976 vs "
                 "vwap_basis_factor（逐日截面 rank 相关，728 日）——5m 终端口径与 H5 日频口径的 VWAP "
                 "偏离在截面排序上完全相同，vwap_basis 已测拒，本实现不重复评估，未读标签。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "vwap_basis",
              "statement": "收盘价相对日内 5m 量加权价的持续偏离（终端口径）"},
    "context": {"id": "-", "statement": ""},
    "qualities": [],
    "direction": {"id": "continuation",
                  "statement": "持续正偏离 = 主动承接结构，符号事前固定为正"},
    "output": {"id": "rank", "statement": "20d 持久化后直接截面排序"},
    "mechanism": "尾盘承接者愿意以高于全日共识价成交，抬升持仓成本基线；区别于 CLV（区间几何）与 "
                 "H5 日频 VWAP 口径。",
    "fields": ["close_vwap_gap_5m_daily"],
    "expected_horizon": "3d",
    "invalidation": "持久偏离 RankIC 稳定为负 → 超买回归竞争解释胜出。",
    "search_mode": "explore",
    "semantic_key": "vwap_basis|-|-|continuation|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "close_vwap_absorption_structure",
    "proxy_id": "persistent_5m_close_vwap_gap_20d",
    "actors_and_constraint": "尾盘主动买入者（推测知情/配置资金，无账户数据）以高于共识价成交；"
                             "约束：承接需要资金与意愿，不可无限持续。",
    "payoff_channel": "承接结构存在说明需求方不敏感于价格，后续价格路径偏强；持续负偏离（派发）"
                      "则相反。",
    "state_and_timing": "20d 持久化的慢变结构；效应留到 D+1 开盘后 3 日：结构重定价慢于单日事件。",
    "observable_mapping": "5m 终端 close/vwap − 1 的 20d 均值 → 尾盘承接强度（proxy，非订单簿"
                          "吸筹证据）；证据级别：proxy。",
    "competing_explanation": "持续正偏离 = 追涨超买（价格脱离成交共识过远），应向 VWAP 回归 → −。"
                             "区分：承接解释下偏离应伴随低波动上行；超买解释下伴随高波动与缩量。"
                             "本批次仅符号区分。",
    "novel_prediction": "5m 终端 close_vwap_gap 20d 持久截面与未来 3 日收益正相关；该口径零记录。",
    "minimal_test": {
        "batch_id": "batch_flowbeta_vwap_20261009",
        "candidates": ["close_vwap_persistence_factor"],
        "controls": ["vwap_basis_factor 缓存值 rank 相关（DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 整币日质量掩码；rolling ≥15/20 有效日；覆盖率 ≥ 60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "尾盘承接/吸筹为市场微观结构常识推演（非特定论文）；VWAP 口径区分已登记。",
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars (GA terminal closed_utc_288_v2)",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (fixed GA terminal)", "smoothing": "20 calendar days (rolling mean, min_periods=15)"},
    "quality_policy": "closed_utc_288 path policy inherited from provider; rolling requires >=15 valid days of 20; no fill",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "close_vwap_persistence_factor", "author": "local",
        "level": "daily", "category": "flow",
        "description": "Persistent 20d mean of 5m close-vs-VWAP gap; close absorption structure (rb=3)"}

SETTING = {"data_needed": ["close_vwap_gap_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "none", "params": {"window": 20},
           "factor_direction": 1}

_WINDOW = 20
_MIN_PERIODS = 15


def calc_factor(data_ctx):
    gap = data_ctx["close_vwap_gap_5m_daily"]
    factor = gap.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    factor = factor.where(gap.notna())
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
