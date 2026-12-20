"""Persistent late-session taker-buy shift reversal (5m flow structure, daily, rb=1).

Batch batch_5m_r4_20261005 / C2. Pre-registered before labels (evidence_plan
ep_lateflow_r4_20261005_v1). A coin whose aggressive buy pressure persistently
shifts into the UTC late segment (23:00-24:00 vs 00:00-01:00) is where
attention-chasing flow concentrates: there is no information-based reason for
informed order flow to systematically arrive in the final UTC hour, so the
persistent shift is read as momentum-chasing noise that overextends price and
gives back at the next open (factor_direction=-1). The competing explanation —
informed accumulation into the close (MOC-type) — predicts +1 and is
distinguishable by the same test. Flow-side IS record: H2 absorbed-buy (+1)
RankIC +0.019 (borderline), r2 surprise variant (+1) -0.0031,
intraday_flow_information_content (rb=3) -0.0216/t=-2.7 — the +1 flow
persistence prior is not stably supported, motivating the -1 registration
with the noise-chase mechanism.

Signal available after D 23:59:59.999 UTC, executed D+1 00:00 open, held 1 day,
5 groups, IS 2024-01-01..2025-12-31.
"""
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "主动买压力持久转移到 UTC 尾盘的币 = 追涨型注意力流量聚集地；信息无系统性"
                  "理由在 23-24 UTC 到达，故持久转移读作噪声，次日开盘回吐（-1）。依据："
                  "(a) flow 族 IS 诊断——+1 流量持续性先验三次检验仅 H2 获 +0.019 边界支持，"
                  "r2 意外变体与 flow_information_content 均 <=0；(b) 机制先验——注意力"
                  "追涨流量在收盘前推高价格、无基本面承接。",
    "change": "新建因子：late_flow_shift_5m_daily（尾盘 12 bar 主动失衡 − 早盘 12 bar 主动"
              "失衡）取 20 日 rolling mean（min_periods=15），截面原始分数，factor_direction=-1。",
    "expected": "高尾盘转移币未来 1 日 next-open 收益更低；显著为正则知情收盘建仓解释胜出。"
                "副作用：早晚腿符号相反时净信号可能互相抵消，主候选 IS 后可用 1 次诊断探针"
                "分解腿贡献（DIAGNOSTIC_ONLY，预登记）。",
    "factor_family": "flow",
    "parent_iter": "batch_5m_20261004 H2 / batch_5m_20261004_r2 / intraday_flow_information_content（flow 族 IS 诊断）",
    "evidence_plan_ref": "outputs/factor_mine_r4_batch_20261005/evidence_plan.json#ep_lateflow_r4_20261005_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT) 2026-10-05：rb=1 IS RankIC -0.0122（与事前 -1 同号但 "
                 "|·|<0.02），ICIR -0.057，t=-1.53；trading_net 年化 -0.08/sharpe -0.49/maxdd 0.225/"
                 "turnover 0.389，全门槛 FAIL。噪声追涨回吐预测方向一致但统计强度不足；预登记的"
                 "腿分解探针因主候选无诊断价值未执行（省 1 次 label_look）。尾盘流量迁移维未获"
                 "截面信息，不外推为 flow 族穷尽（早晚腿、条件分钟等口径未测）。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "intraday_structure",
              "statement": "UTC 日内主动流在早晚时段间的结构转移：late_flow_shift 的 20d 持久水平"},
    "context": {"id": "session",
                "statement": "事前固定 UTC 时段 [23:00,24:00) vs [00:00,01:00) 的相对主动流暴露"},
    "qualities": [{"id": "persistence", "statement": "20 日持续水平（非单日事件）"}],
    "direction": {"id": "reversal",
                  "statement": "尾盘追涨流量的次日回吐，符号事前固定为负"},
    "output": {"id": "rank",
               "statement": "20d 转移水平的截面原始分数（时序差分已自带符号，不残差化）"},
    "mechanism": "追涨盘在日末对当日行情做方向性追买（注意力驱动），无信息含量；该类流量"
                 "持久偏高的币在次日开盘回吐。区别于 H2 的吸收买（被动卖方承接的知情积累，"
                 "当日截面）与 overnight_intraday_tug（日频隔夜/日内收益分解）。",
    "fields": ["late_flow_shift_5m_daily"],
    "expected_horizon": "1d",
    "invalidation": "RankIC 稳定为正 → 知情收盘建仓解释胜出；近零且腿探针显示早盘腿主导 → "
                    "代理映射过弱。",
    "search_mode": "explore",
    "semantic_key": "intraday_structure|session|persistence|reversal|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "late_session_noise_chase_reversal",
    "proxy_id": "persistent_late_flow_shift_20d",
    "actors_and_constraint": "尾盘时段（UTC 23-24）的主动买流量的边际定价者：若为散户追涨"
                             "（对当日上涨的方向性追买），其买价不含信息；若为机构收盘建仓，"
                             "则含信息。两者在本地数据上不可直接区分身份，属推测层。",
    "payoff_channel": "噪声追涨在收盘前把价格推离共识，次日开盘无承接盘承接该位移 → 回吐；"
                      "知情建仓则价格向信息方向继续漂移。",
    "state_and_timing": "20d 持久转移状态过滤单日噪声；回吐在 D+1 开盘后的 1 日持有期内发生。",
    "observable_mapping": "(2*sum(b_late)/sum(q_late)−1) − (2*sum(b_first)/sum(q_first)−1) 的 20d 均值"
                          " -> 尾盘追涨流量集中度（proxy）；证据级别：proxy。尾盘主动买也可能"
                          "是套保或调仓流量，机制卡不声称区分。",
    "competing_explanation": "机构收盘建仓/调仓（MOC 型知情积累）→ +1。与主预测符号相反；"
                             "日内条件统计（成交额时钟/条件分钟）可在后续批次进一步区分。",
    "novel_prediction": "持久（20d）早晚主动流转移与未来 1 日收益负相关；区别于 flow 族已测"
                        "的当日截面吸收（H2）、意外交互（r2）与信息含量（rb=3）三个口径。",
    "minimal_test": {
        "batch_id": "batch_5m_r4_20261005",
        "candidates": ["late_flow_shift_chase_factor"],
        "controls": ["早盘腿主动失衡主效应分解探针（DIAGNOSTIC_ONLY，仅主候选 IS 值得诊断时"
                     "消耗 1 次 label_look，见 ep_lateflow_r4_20261005_v1）"],
        "direction": -1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 整币日质量掩码；rolling min_periods=15/20；"
                   "供给不足币日整日为 NaN；f 定义域 [-1,1] 无需截尾。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=1）；对照仅诊断。",
    },
    "source_and_transfer": "注意力追涨文献（Barber-Odean 注意力驱动买入）提供方向先验，但股票"
                           "证据不能直接迁移；本地 flow 族三次 IS 诊断为 -1 登记提供间接支持。",
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars; late = UTC [23:00,24:00), first = UTC [00:00,01:00)",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=1; n_groups=5",
    "window_units": {"intraday": "5m bars (fixed GA terminal)", "smoothing": "20 calendar days (rolling mean, min_periods=15)"},
    "quality_policy": "closed_utc_288 path policy inherited from provider: excluded/incomplete coin-days NaN; "
                      "rolling requires >=15 valid days of 20; no fill; no residualization (signed difference "
                      "is already scale-free in [-2, 2])",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "late_flow_shift_chase_factor", "author": "local",
        "level": "daily", "category": "flow",
        "description": "Persistent 20d late-minus-first session taker imbalance shift; "
                       "late-session noise chase reversal, short (rb=1)"}

SETTING = {"data_needed": ["late_flow_shift_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "none", "params": {"window": 20},
           "factor_direction": -1}

_WINDOW = 20
_MIN_PERIODS = 15


def calc_factor(data_ctx):
    shift = data_ctx["late_flow_shift_5m_daily"]
    factor = shift.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
