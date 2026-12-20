"""Session-conditional flow information content (raw 5m -> daily, rb=3).

Batch batch_5m_fundingsession_20261007 / B: different UTC sessions plausibly
have different marginal trader composition (US session 13:00-21:00 UTC
institution-dominated, Asia session 00:00-08:00 UTC retail-dominated — a prior
speculation without account-level data; registered as proxy). Coins whose
intraday price discovery persistently concentrates in the US session
(corr_US(f, r) - corr_Asia(f, r) high) are information-driven venues and
should outperform over 3 days (direction=+1). Competing explanation: US
session dominance = leveraged speculation (sentiment venue) -> negative.

Per day per session: corr(f, r) across session bars (f = 2*b/q - 1,
r = 5m close-to-close log return within the UTC day), requiring >= 48 valid
bars per session; constant-series days -> NaN. Persist 20 calendar days
(min_periods=15). Signal available after D 23:59:59.999 UTC; executed D+1
00:00 open; held 3 days; 5 groups; IS 2024-01-01..2025-12-31.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "UTC 时段的边际定价者构成不同（美股时段机构主导、亚洲时段散户主导——无账户数据的前验"
                  "推测，proxy 级别）。价格发现持续集中在 US 时段的币 = 信息驱动场所，3 日收益更高"
                  "（+1）；若 US 时段主导 = 杠杆投机则应反向。",
    "change": "新建因子：raw 5m 全天矩阵；US=[13:00,21:00)、Asia=[00:00,08:00) 各 96 bar；"
              "逐日逐币 corr(f,r)（向量化矩和实现，每时段 ≥48 有效 bar）；session_diff = "
              "corr_US − corr_Asia；20d rolling mean（min_periods=15）持久化。",
    "expected": "时段差分高（价格发现在 US 时段）→ 3 日 next-open 收益为正。对照（DIAGNOSTIC_ONLY）："
                "全日 corr(f,r) 持久水平（区分差分 vs 总体耦合）、US 时段成交额占比（区分时段结构 vs 规模）。",
    "factor_family": "flow",
    "evidence_plan_ref": "outputs/factor_mine_fundingsession_20261007/evidence_plan_sessioninfo.json#ep_sessioninfo_rb3_20261007_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, wrong_sign) 2026-10-07: rb=3 IS RankIC -0.0205 (t=-2.97) "
                 "与事前 +1 相反且显著；trading_net 年化 -0.28 / sharpe -1.83 / maxdd 0.54 / "
                 "turnover 0.20，全门槛 FAIL。观察号支持'US 时段=杠杆投机/情绪场所'竞争解释；"
                 "未翻号、未跑 OOS。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "intraday_structure",
              "statement": "UTC 日内流价耦合（corr(f,r)）在不同时段的分布差异"},
    "context": {"id": "session",
                "statement": "事前固定 UTC 时段：US [13:00,21:00) vs Asia [00:00,08:00) 的每币相对响应"},
    "qualities": [],
    "direction": {"id": "premium",
                  "statement": "价格发现集中于 US 时段 = 信息质量溢价，符号事前固定为正"},
    "output": {"id": "rank", "statement": "时段差分 20d 持久化后直接截面排序"},
    "mechanism": "同一币的不同时段流量信息含量不同：时段级的 corr(f,r) 差分测量'谁的时段在定价'；"
                 "区别于 weekend_exposure（日历结构）与 overnight_intraday_split（日频口径，已 REDUNDANCY）。",
    "fields": ["close", "quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "3d",
    "invalidation": "差分 RankIC 稳定为负 → 情绪驱动竞争解释胜出；与全日 corr 水平高度相关且无增量 → "
                    "测量换皮（相关性门控 + 对照判定）。",
    "search_mode": "explore",
    "semantic_key": "intraday_structure|session|-|premium|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "session_information_content",
    "proxy_id": "persistent_session_flow_return_corr_diff_20d",
    "actors_and_constraint": "不同时区的参与者群体（推测：US 时段机构/套利，Asia 时段散户；"
                             "本地无账户身份数据，纯 proxy）；约束：时段固定，参与者无法瞬时迁移。",
    "payoff_channel": "信息驱动场所的价格更接近基本面路径，后续收益更高；情绪驱动场所被博彩流量"
                      "哄抬后回落。",
    "state_and_timing": "时段结构为慢变特征（20d 持久化）；场所类型的重定价慢于单次事件，效应留到 "
                        "D+1 开盘后 3 日窗口。",
    "observable_mapping": "时段内 5m bar 的 f=2b/q−1 与 r 的相关系数差分 → 时段信息含量（proxy；"
                          "不识别具体参与者）；证据级别：proxy。",
    "competing_explanation": "US 时段主导 = 杠杆投机/追逐盘集中 → 应预测 −。区分：机构解释下效应"
                             "应伴随低换手与低波动特征，情绪解释下相反——本批次仅符号区分。",
    "novel_prediction": "corr_US(f,r) − corr_Asia(f,r) 的 20d 持久截面与未来 3 日收益正相关；"
                        "session_flow 口径零历史记录。",
    "minimal_test": {
        "batch_id": "batch_5m_fundingsession_20261007",
        "candidates": ["session_information_content_factor"],
        "controls": ["全日 corr(f,r) 20d 持久水平（DIAGNOSTIC_ONLY）",
                     "US 时段成交额占比 20d（DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "每时段每日 ≥48 有效 bar；常数序列 corr NaN；20d ≥15 有效日；覆盖率 ≥ 60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "时段构成的机构/散户划分为市场结构常识推演（非特定论文）；crypto 24/7 "
                           "无自然开收盘，UTC 时段为事前固定的人为划分（已登记经济依据），不在 IS "
                           "绩效上搜索时区。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars; sessions US [13:00,21:00) and Asia [00:00,08:00) (96 bars each)",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (96 per session)", "smoothing": "20 calendar days (rolling mean, min_periods=15)"},
    "quality_policy": "explicit per-bar mask: finite positive close, q>0, b in [0,q]; per-session >=48 valid bars; constant-series corr denominator <=0 -> NaN; no fill",
    "aggregation_version": "custom raw_5m session-corr v1",
}

TYPE = "regular"

META = {"factor_name": "session_information_content_factor", "author": "local",
        "level": "daily", "category": "flow",
        "description": "Persistent US-minus-Asia session flow-return corr differential; information-venue premium (rb=3)"}

SETTING = {"data_needed": ["close", "quote_volume", "taker_buy_quote_volume"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 20,
           "preprocessing": "none", "params": {"window": 20},
           "factor_direction": 1}

_WINDOW = 20
_MIN_PERIODS = 15
_MIN_BARS = 48
_SESSIONS = ((0, 8), (13, 21))  # (asia_start, asia_end), (us_start, us_end) -> diff = us - asia


def _session_corr(close, q, b, day, days, hour, start_h, end_h):
    valid = (np.isfinite(close) & np.isfinite(q) & np.isfinite(b)
             & (close > 0) & (q > 0) & (b >= 0) & (b <= q))
    logc = np.log(close.where(valid))
    r = logc.groupby(day).diff()
    f = (2.0 * b / q - 1.0).where(valid)

    mask = (hour >= start_h) & (hour < end_h)
    d = day[mask]
    rm = r.loc[mask]
    fm = f.loc[mask]
    mm = rm.notna() & fm.notna()
    rm = rm.where(mm)
    fm = fm.where(mm)
    prod = (rm * fm).where(mm)

    n = mm.groupby(d).sum().reindex(days)
    sr = rm.groupby(d).sum().reindex(days)
    sf = fm.groupby(d).sum().reindex(days)
    srf = prod.groupby(d).sum().reindex(days)
    srr = (rm * rm).where(mm).groupby(d).sum().reindex(days)
    sff = (fm * fm).where(mm).groupby(d).sum().reindex(days)

    nf = n.where(n >= _MIN_BARS)
    cov = srf - sr * sf / nf
    vr = srr - sr * sr / nf
    vf = sff - sf * sf / nf
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.sqrt(vr * vf)
    corr = corr.where(np.isfinite(corr) & (vr > 0) & (vf > 0))
    return corr


def calc_factor(data_ctx):
    close = data_ctx["close"]
    q = data_ctx["quote_volume"]
    b = data_ctx["taker_buy_quote_volume"]

    day = close.index.normalize()
    days = pd.DatetimeIndex(day.unique(), name="date")
    hour = close.index.hour

    corr_asia = _session_corr(close, q, b, day, days, hour, *_SESSIONS[0])
    corr_us = _session_corr(close, q, b, day, days, hour, *_SESSIONS[1])

    diff = corr_us - corr_asia
    factor = diff.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    factor = factor.where(diff.notna())
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
