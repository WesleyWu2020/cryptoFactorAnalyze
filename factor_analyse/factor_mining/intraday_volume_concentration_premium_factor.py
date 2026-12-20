"""Persistent intraday volume-concentration (HHI) premium (5m structure, daily, rb=3).

Batch batch_5m_rb3_20261005 / H-B: coins whose intraday quote_volume is persistently
concentrated in few 5m bars (high volume_concentration_5m_daily = HHI of bar-level
activity shares) are venues with episodic, event-driven attention (lottery-type
trading); such coins should underperform over a 3-day holding window
(factor_direction=-1). Competing explanation: concentrated volume = institutional
block execution / information events (which would predict +). Sign-distinguishable;
direction fixed a priori negative, consistent with the library's activity/speculation
family (activity_burst / volume_instability / max_lottery all carry negative premia).
The HHI terminal was previously only used as an interaction component
(batch_5m_20261004 volume_clock_impact_info_factor, rb=1, RankIC ~0); a standalone
persistent-HHI premium at rb=3 is untested.

Signal available after D 23:59:59.999 UTC, executed D+1 00:00 open, held 3 days,
5 groups, IS 2024-01-01..2025-12-31.
"""
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "日内成交额 HHI（活动到达集中度）持续高的币 = 阵发事件驱动/彩票关注型场所"
                  "（交易在少数 bar 内爆发，其余时间沉寂），属活动结构投机特征；库内 activity_burst、"
                  "volume_instability、max_lottery 均为负溢价方向，故方向事前固定为 -1。"
                  "慢变 20 日均值匹配用户指定的 rb=3 horizon。",
    "change": "新建因子：volume_concentration_5m_daily 的 20 日 rolling mean（min_periods=15），"
              "无截面处理，factor_direction=-1。",
    "expected": "20d 持久 HHI 高的币未来 3 日 next-open 收益更低；若显著为正则支持机构块状"
                "执行/信息解释。副作用：HHI 与成交额水平负相关（量大的币天然分散），"
                "DIAGNOSTIC_ONLY 对照 = dollar_volume_5m_daily 20d mean 主效应（见 evidence_plan）。",
    "factor_family": "liquidity",
    "evidence_plan_ref": "outputs/factor_mine_rb3_batch_20261005/evidence_plan_volhhi.json#ep_volhhi_rb3_20261005_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, wrong_sign) 2026-10-05: rb=3 IS RankIC +0.0403 "
                 "(t=+3.53) 与事前 -1 方向相反且显著；trading_net 年化 -0.26 / sharpe -1.27 / "
                 "maxdd 0.46 / turnover 0.13，全门槛 FAIL。反向证据支持'机构块状执行/信息'竞争解释；"
                 "未翻号、未跑 OOS。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "intraday_structure",
              "statement": "UTC 日内成交额到达集中度：volume_concentration_5m_daily（HHI）的持续水平"},
    "context": {"id": "-", "statement": ""},
    "qualities": [],
    "direction": {"id": "premium",
                  "statement": "持久高 HHI = 阵发关注型场所，符号事前固定为负（做空高集中）"},
    "output": {"id": "rank", "statement": "20d 持久化后直接截面排序"},
    "mechanism": "活动集中到达 = 注意力/事件驱动交易的场所特征；与 activity_burst（日频 CV）不同"
                 "字段口径（日内 bar 份额 HHI vs 日序列离散度），测量交易在一天内的到达方式。",
    "fields": ["volume_concentration_5m_daily"],
    "expected_horizon": "3d",
    "invalidation": "可信代理、足够样本下 RankIC 稳定为正才构成竞争解释（信息性块状执行）胜出；"
                    "不显著先查规模混杂。",
    "search_mode": "explore",
    "semantic_key": "intraday_structure|-|-|premium|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "intraday_activity_concentration_premium",
    "proxy_id": "persistent_5m_volume_hhi_20d",
    "actors_and_constraint": "阵发关注的参与者（推测为事件驱动散户流量，本地无账户身份）只在"
                             "少数时段交易，形成 bar 级活动集中；约束：其注意力不可持续，"
                             "流量来得快去得快。",
    "payoff_channel": "事件驱动流量在集中时段把价格推离可持续路径，后续收益偏低"
                      "（博彩需求折价）。",
    "state_and_timing": "HHI 是慢变结构特征（20d 持久化），场所类型重定价慢于单次事件，"
                        "效应留到 D+1 开盘后 3 日窗口。",
    "observable_mapping": "288 根 bar 的成交额份额平方和 -> 活动到达集中度（proxy，非订单簿"
                          "集中度或账户级行为）；证据级别：proxy。",
    "competing_explanation": "高 HHI = 机构块状执行/大单切割（信息性），应预测 +；"
                             "区分：块状执行应伴随低流价冲击后的延续，阵发关注伴随后续沉寂——"
                             "本批次仅符号区分，不做事件级归因。",
    "novel_prediction": "持久日内 HHI 截面与未来 3 日收益负相关；volume_concentration_5m_daily "
                        "未作为独立主效应出现在任何语义日志记录（仅作过 rb=1 交互成分）。",
    "minimal_test": {
        "batch_id": "batch_5m_rb3_20261005",
        "candidates": ["intraday_volume_concentration_premium_factor"],
        "controls": ["dollar_volume_5m_daily 20d mean 主效应（DIAGNOSTIC_ONLY, ep_volhhi_rb3_20261005_v1）"],
        "direction": -1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 整币日质量掩码；rolling min_periods=15/20；"
                   "HHI 取值域 [1/288, 1] 非退化。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "活动到达集中度与注意力驱动交易的关联为市场微观结构推演"
                           "（非特定论文）；24/7 市场 UTC 全日 HHI 为先验选择。",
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
    "quality_policy": "closed_utc_288 path policy inherited from provider: excluded/incomplete coin-days NaN; "
                      "zero-activity day share degenerate -> provider NaN; rolling requires >=15 valid days of 20; no fill",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "intraday_volume_concentration_premium_factor", "author": "local",
        "level": "daily", "category": "liquidity",
        "description": "Persistent 20d mean of 5m intraday volume HHI; episodic-attention "
                       "venue premium, short high-concentration coins (rb=3)"}

SETTING = {"data_needed": ["volume_concentration_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "none", "params": {"window": 20},
           "factor_direction": -1}

_WINDOW = 20
_MIN_PERIODS = 15


def calc_factor(data_ctx):
    hhi = data_ctx["volume_concentration_5m_daily"]
    factor = hhi.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    factor = factor.where(hhi.notna())
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
