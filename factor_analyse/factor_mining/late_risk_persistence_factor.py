"""Persistent late-day variance-share pressure (5m structure, daily, rb=3).

Batch batch_5m_rb3_20261005 / H-C: pre-registered competing-explanation test left
open by late_risk_timing_premium_factor (batch_5m_20261004, whose log explicitly
records "留作新批次可事前登记负方向检验的研究空白"). Coins whose variance
persistently arrives in the UTC late segment carry pressure that has not been
absorbed during D and continues into the following days; over a 3-day window such
coins should underperform (factor_direction=-1). This is NOT a same-spec sign
flip: the proxy changes from single-day rv-residual to a persistent 10d level and
the horizon from rb=1 to the user-directed rb=3.

Signal available after D 23:59:59.999 UTC, executed D+1 00:00 open, held 3 days,
5 groups, IS 2024-01-01..2025-12-31.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "late_risk_timing_premium_factor（rb=1 单日 rv 残差，+premium）IS 未过门"
                  "（RankIC +0.0087, t=1.41），其日志明确遗留负方向竞争解释检验空白："
                  "风险持续在尾盘到达的币，压力未被 D 内交易承接，延续到未来 3 日（-1）。"
                  "本轮事前登记该竞争解释：proxy 改为 10d 持续水平（非单日残差）、horizon=rb=3"
                  "（用户指令），非同口径翻号。",
    "change": "新建因子：late_variance_share_5m_daily 与 realized_vol_5m_daily 各取 10 日"
              " rolling mean（min_periods=8），再逐日截面 OLS 残差 late_mean ~ rv_mean，"
              "factor_direction=-1。",
    "expected": "控制 rv 水平后，持久尾盘方差占比高的币未来 3 日 next-open 收益更低；"
                "若为正则原风险时点溢价解释获得支持。副作用：rv 主效应本身为负（波动族"
                "accepted），残差化后与 rv 主效应的区分记入 DIAGNOSTIC_ONLY 对照。",
    "factor_family": "volatility",
    "parent_iter": "late_risk_timing_premium_factor (batch_5m_20261004, STATISTICAL_REJECT)",
    "evidence_plan_ref": "outputs/factor_mine_rb3_batch_20261005/evidence_plan_latervol.json#ep_latervol_rb3_20261005_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, wrong_sign) 2026-10-05: rb=3 IS RankIC +0.0343 "
                 "(t=+4.35) 与本轮事前登记的 -1（压力延续）相反且显著；trading_net 年化 -0.29 / "
                 "sharpe -1.72 / maxdd 0.52 / turnover 0.28，全门槛 FAIL。观察到的正号与父因子 "
                 "late_risk_timing_premium_factor 的 +premium 方向一致（其 rb=1 单日版 +0.0087/t=1.41），"
                 "风险时点溢价解释获得间接支持；未翻号、未跑 OOS。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "intraday_structure",
              "statement": "UTC 日内风险到达时点的持续结构：late_variance_share 10d 水平"},
    "context": {"id": "vol_regime",
                "statement": "rv level 作为控制：同一 rv 水平下比较时点结构"},
    "qualities": [{"id": "persistence", "statement": "10 日持续水平（非单日事件）"}],
    "direction": {"id": "premium",
                  "statement": "持久尾盘风险占比高 → 未承接压力延续，符号事前固定为负"},
    "output": {"id": "residualized",
               "statement": "10d 持久水平对 10d rv 水平逐日截面回归取残差"},
    "mechanism": "尾盘到达的风险/压力在 D 内没有时间被流动性供给者承接；当该状态持续"
                 "（10d）时，其价格效应从'单日未收尾'变为'持续卖压特征'，未来 3 日延续。"
                 "区分于 rv level（残差化）与单日时点效应（10d 持久化）。",
    "fields": ["late_variance_share_5m_daily", "realized_vol_5m_daily"],
    "expected_horizon": "3d",
    "invalidation": "残差 RankIC 稳定为正 → 风险时点溢价解释胜出；不显著先查覆盖与"
                    "rv 混杂，不外推机制穷尽。",
    "search_mode": "explore",
    "semantic_key": "intraday_structure|vol_regime|persistence|premium|residualized",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "intraday_risk_timing_premium",
    "proxy_id": "persistent_late_variance_share_10d_residualized",
    "actors_and_constraint": "尾盘（UTC 23 点后，永续结算与调仓集中时段）到达的压力由流动性"
                             "供给者承接；持续尾盘压力的币说明供给持续不足。属推测，"
                             "本地无持仓身份数据。",
    "payoff_channel": "持续未被承接的压力在随后交易日继续出清，价格路径偏低；"
                      "不能立即套利消除因为承接能力受限。",
    "state_and_timing": "从单日事件升级为 10d 持续状态后，效应从 D+1 单日延长到 3 日窗口："
                        "慢变压力特征的重新定价需要多个交易日。",
    "observable_mapping": "尾盘 12 bar r^2 / 全日 r^2 的 10d 均值，对 rv 10d 均值截面残差"
                          "-> 持续尾盘压力（proxy，非强平事件）；证据级别：proxy。",
    "competing_explanation": "原 premium 解释（承担尾盘未收尾风险获得补偿，+方向）与"
                             "本测试的压力延续解释（-方向）符号相反；rb=1 单日版弱测"
                             "（t=1.41）不能区分，本测试以持久状态+rb=3 提供区分。",
    "novel_prediction": "持久（10d）late_variance_share 在 rv 控制后截面与未来 3 日收益负相关；"
                        "区别于已测的单日残差 rb=1 版本（proxy_id 不同，登记为新代理）。",
    "minimal_test": {
        "batch_id": "batch_5m_rb3_20261005",
        "candidates": ["late_risk_persistence_factor"],
        "controls": ["rv 10d mean 主效应（DIAGNOSTIC_ONLY, ep_latervol_rb3_20261005_v1）",
                     "正方向单日版已由 late_risk_timing_premium_factor 测过，不复测"],
        "direction": -1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 整币日质量掩码；rolling min_periods=8/10；"
                   "每日截面有效币数 >= 10 才计算残差。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "承接自 late_risk_timing_premium_factor 机制卡（同一 mechanism_id），"
                           "proxy 与 horizon 变更已在 minimal_test 登记；UTC 尾盘人为时段"
                           "语义继承原 DATA_PLAN。",
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars; late = UTC [23:00,24:00) 12 bars",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (fixed GA terminal)", "smoothing": "10 calendar days (rolling mean, min_periods=8)"},
    "quality_policy": "closed_utc_288 path policy inherited from provider: excluded/incomplete coin-days NaN; "
                      "undefined ratios (zero-variance day) stay NaN; rolling requires >=8 valid days of 10; "
                      "no fill; min 10 valid coins per day for the cross-sectional residual",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "late_risk_persistence_factor", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "Persistent 10d late-UTC variance share residualized on rv level; "
                       "unabsorbed late-session pressure continuation, short (rb=3)"}

SETTING = {"data_needed": ["late_variance_share_5m_daily", "realized_vol_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 10, "preprocessing": "none", "params": {"window": 10},
           "factor_direction": -1}

_WINDOW = 10
_MIN_PERIODS = 8
_MIN_SUPPORT = 10


def calc_factor(data_ctx):
    late = data_ctx["late_variance_share_5m_daily"]
    rv = data_ctx["realized_vol_5m_daily"]
    if not (late.index.equals(rv.index) and late.columns.equals(rv.columns)):
        late, rv = late.align(rv, join="inner")

    late_m = late.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    rv_m = rv.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()

    valid = late_m.notna() & rv_m.notna()
    n_valid = valid.sum(axis=1)
    x = rv_m.where(valid)
    y = late_m.where(valid)

    x_c = x.sub(x.mean(axis=1), axis=0)
    y_c = y.sub(y.mean(axis=1), axis=0)
    cov = (x_c * y_c).mean(axis=1)
    var = (x_c ** 2).mean(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        beta = cov / var.where(var > 0)
    beta = beta.where(np.isfinite(beta))

    resid = y_c - x_c.mul(beta, axis=0)
    factor = resid.where(valid & (n_valid >= _MIN_SUPPORT).to_numpy()[:, None])
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
