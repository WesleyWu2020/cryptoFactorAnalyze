"""Persistent intraday return-autocorrelation premium (5m structure, daily output, rb=3).

Batch batch_5m_rb3_20261005 / H-A: coins whose 5m bar returns exhibit persistently
positive lag-1 autocorrelation within the UTC day are venues dominated by
trend-chasing / herding flow (chase continuation at short horizon), a speculative
microstructure characteristic; such coins should underperform over a 3-day
holding window (factor_direction=-1). Competing explanation: positive autocorr =
informed traders building positions gradually (slow information injection) which
would predict +. The two are sign-distinguishable; direction fixed a priori from
the library's accepted lottery/speculation family (idio_vol / max_lottery /
range_level all negative premia). Single-day versions of intraday structure were
tested at rb=1 in batch_5m_20261004 (all rejected with turnover ~1.5 eroded by
costs); this candidate is a deliberately slow (20d) persistent characteristic to
match the user-directed rb=3 horizon.

Signal available after D 23:59:59.999 UTC (terminal is D-day complete), executed
D+1 00:00 open, held 3 days, 5 groups, IS 2024-01-01..2025-12-31.
"""
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "日内 5m 收益一阶自相关持续为正的币 = 追涨盘主导的场所（bar 级收益延续=羊群/动量"
                  "追逐微观结构），属投机特征族；库内 accepted 彩票族（idio_vol -0.062、max_lottery "
                  "-0.098 IS）均为负溢价，故方向事前固定为 -1（高自相关→做空）。慢变 20 日均值"
                  "将换手压至 rb=3 可承受范围。",
    "change": "新建因子：return_autocorr_5m_daily 的 20 日 rolling mean（min_periods=15），"
              "无截面处理，factor_direction=-1。",
    "expected": "20d 持久自相关高的币未来 3 日 next-open 收益更低（RankIC 与 -1 方向一致）；"
                "若显著为正则支持知情渐进解释。副作用：与 rv 水平相关，DIAGNOSTIC_ONLY 对照"
                "= realized_vol_5m_daily 20d mean 主效应（见 evidence_plan）。",
    "factor_family": "volatility",
    "evidence_plan_ref": "outputs/factor_mine_rb3_batch_20261005/evidence_plan_autocorr.json#ep_autocorr_rb3_20261005_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, wrong_sign) 2026-10-05: rb=3 IS RankIC +0.0067 "
                 "(t=+1.79) 与事前 -1 方向相反且不显著；trading_net 年化 -0.24 / sharpe -1.36 / "
                 "maxdd 0.54 / turnover 0.18，全门槛 FAIL。未翻号、未跑 OOS。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "intraday_structure",
              "statement": "UTC 日内 5m 收益相邻依赖结构：return_autocorr_5m_daily 的持续水平"},
    "context": {"id": "-", "statement": ""},
    "qualities": [],
    "direction": {"id": "premium",
                  "statement": "持久高 5m 自相关 = 追涨羊群型场所，符号事前固定为负（做空高自相关）"},
    "output": {"id": "rank", "statement": "20d 持久化后直接截面排序"},
    "mechanism": "bar 级收益延续反映追涨盘的顺序交易结构；持续存在说明该币的边际定价者以"
                 "动量追逐为主（彩票/博彩型需求），与知情渐进交易（同字段、方向相反的可竞争解释）区分。",
    "fields": ["return_autocorr_5m_daily"],
    "expected_horizon": "3d",
    "invalidation": "可信代理（GA 终端整币日质量检查）、足够样本下 RankIC 方向稳定为正才构成"
                    "竞争解释胜出；不显著先查覆盖与 rv 混杂。",
    "search_mode": "explore",
    "semantic_key": "intraday_structure|-|-|premium|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "intraday_herding_vs_informed_arrival",
    "proxy_id": "persistent_5m_return_autocorr_20d",
    "actors_and_constraint": "追涨型参与者（推测为散户动量追逐盘，本地无账户身份）以短视界"
                             "顺势下单，制造 bar 级收益正自相关；约束：其订单流不可立即被套利"
                             "消除因为追逐行为本身依赖近期收益路径。",
    "payoff_channel": "被追逐型资金边际定价的币价格被哄抬至高于基本面路径，后续收益偏低"
                      "（博彩需求折价）；无做市商义务承接此类流量。",
    "state_and_timing": "自相关是慢变结构特征（20d 持久化），效应留到 D+1 开盘后 3 日窗口"
                        "的理由：场所类型的重新定价慢于单次事件。",
    "observable_mapping": "288 根 bar 收益的 lag-1 corr -> 追涨结构强度（proxy，非账户级羊群测度）；"
                          "证据级别：proxy。",
    "competing_explanation": "正自相关 = 知情交易者分批建仓（信息逐步注入），应预测 +；"
                             "区分：知情解释下效应应在高信息事件币更强，羊群解释下应在高散户"
                             "代理币更强——本批次不做身份识别，仅符号区分。",
    "novel_prediction": "相对库内全部已测因子（return_autocorr_5m_daily 未出现在任何语义日志记录），"
                        "持久 5m 自相关截面与未来 3 日收益负相关。",
    "minimal_test": {
        "batch_id": "batch_5m_rb3_20261005",
        "candidates": ["intraday_autocorr_premium_factor"],
        "controls": ["realized_vol_5m_daily 20d mean 主效应（DIAGNOSTIC_ONLY, ep_autocorr_rb3_20261005_v1）"],
        "direction": -1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 整币日质量掩码；rolling min_periods=15/20。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "短 horizon 收益正自相关与动量追逐行为的关联是微观结构常识推演"
                           "（非特定论文）；crypto 24/7 无开收盘机制，UTC 全日结构为先验选择。",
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
                      "constant-series corr (std<=1e-12) NaN by provider; rolling requires >=15 valid days of 20; no fill",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "intraday_autocorr_premium_factor", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "Persistent 20d mean of 5m intraday return autocorrelation; "
                       "herding-structure speculation premium, short high-autocorr coins (rb=3)"}

SETTING = {"data_needed": ["return_autocorr_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "none", "params": {"window": 20},
           "factor_direction": -1}

_WINDOW = 20
_MIN_PERIODS = 15


def calc_factor(data_ctx):
    ac = data_ctx["return_autocorr_5m_daily"]
    factor = ac.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    factor = factor.where(ac.notna())  # 当日终端缺失则不输出持久值
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
