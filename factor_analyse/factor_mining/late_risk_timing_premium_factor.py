"""Late-day risk arrival timing premium (5m intraday structure, daily output).

Hypothesis H3 of batch_5m_20261004: for the same full-day realized volatility,
coins whose variance concentrates in the UTC late segment carry "unresolved"
overnight risk (not yet absorbed during D) and should earn a next-day premium.
Direction fixed a priori: high late_variance_share (relative to rv level) ->
positive next-day return. Competing direction (late-session bad news not yet
digested -> negative) is registered in MECHANISM_CARD; if evidence favors it,
record it as the empirical answer, do not flip the sign and re-run.

All statistics use the D-day completed 12-late-bar GA terminal (closed_utc_288_v2);
signal available after D 23:59:59.999 UTC, executed at D+1 00:00 open.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "同样全日 rv，风险集中在 UTC 尾盘（late_variance_share 高）的币冲击尚未被全天交易"
                  "消化，持仓过夜承担未收尾风险，D+1 应获得补偿；rv level 本身的方向效应"
                  "（高 rv 溢价/折价）是混杂，须逐日截面对 rv 回归取残差隔离时点效应。",
    "change": "新建因子：逐日截面 OLS 残差 late_variance_share_5m_daily ~ realized_vol_5m_daily，"
              "全截面计算（不设 rv 中位掩码，保证 coverage），每日有效币数 <10 则整日 NaN。",
    "expected": "残差高（控制 rv level 后尾盘风险占比高）→ 次日收益为正（premium 方向）；"
                "若方向为负且稳定，支持'尾盘利空未消化'竞争解释，记为机制实证答案而非翻符号。"
                "副作用：尾盘 UTC 时段活跃可能只是美股时段代理，周末子样本一致性作为诊断。",
    "is_result": "REJECTED(STATISTICAL_REJECT) 2026-10-04: RankIC 0.0087, ICIR 0.050, t=1.41, "
                 "trading_net 年化 -0.52 / sharpe -3.68 / turnover 1.57 / maxdd 0.77，全门槛 FAIL。"
                 "IC 与多空尾部符号分歧提示竞争解释可能主导但证据不足；未翻符号、未跑 OOS。",
    "factor_family": "volatility",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "intraday_structure",
              "statement": "UTC 日内风险到达时点：late_variance_share（尾盘 12 根 bar 方差占比）"},
    "context": {"id": "vol_regime",
                "statement": "rv level 作为控制/状态：同一 rv 水平下比较时点结构"},
    "qualities": [],
    "direction": {"id": "premium",
                  "statement": "控制 rv level 后 late_share 高 → 未承接风险补偿，符号事前固定为正"},
    "output": {"id": "residualized",
               "statement": "逐日截面对 rv level 回归取残差作为分数"},
    "mechanism": "尾盘集中的风险在 D 内没有足够时间被流动性供给者承接消化，过夜持仓要求补偿；"
                 "早段冲击已用全天时间消化。区分于 rv level 效应（已有时点条件残差化）。",
    "fields": ["late_variance_share_5m_daily", "realized_vol_5m_daily"],
    "expected_horizon": "1d",
    "invalidation": "可信代理、足够样本下，残差与次日收益的预设正关系稳定为负才构成局部反证"
                    "（且优先解释为竞争方向胜出）；不显著先检查样本与测量质量。",
    "search_mode": "explore",
    "semantic_key": "intraday_structure|vol_regime|-|premium|residualized",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "intraday_risk_timing_premium",
    "proxy_id": "late_variance_share_residual_on_rv",
    "actors_and_constraint": "持仓过夜的交易者/做市商在尾盘风险到达时来不及在 D 内完成对冲或"
                             "退出，要求补偿；约束是撤单/调仓的时间与流动性成本。属推测，"
                             "本地无持仓身份数据。",
    "payoff_channel": "承担'未收尾'状态风险的持仓者获得价格补偿；不能立即套利消除因为"
                      "对冲同样需要时间与流动性，且风险到达时点本身不可提前知道。",
    "state_and_timing": "仅在风险已到达（rv 非极低）且集中在尾盘时增强；尾盘是永续结算与"
                        "调仓集中时段（UTC 23 点后），压力更可能是流动性性而非信息性——"
                        "这是事前选择 premium（正）方向的理由。",
    "observable_mapping": "5m bar 收益 -> late/全日 r^2 占比（proxy：风险到达时点，非强平事件）；"
                          "rv level 控制混杂。证据级别：proxy。",
    "competing_explanation": "尾盘风险 = 美股时段利空未消化（方向应为负）。区分检验：周末币日"
                             "关系应减弱（时段信息解释）或不变（纯时点解释），DIAGNOSTIC。",
    "novel_prediction": "控制 rv level 后，late_share 的截面残差对次日开盘收益为正；"
                        "与 rv level 主效应（directional_volatility 家族）排序不同。",
    "minimal_test": {
        "batch_id": "batch_5m_20261004",
        "candidates": ["late_risk_timing_premium_factor"],
        "controls": ["late_variance_share raw level (no rv control, DIAGNOSTIC_ONLY)",
                     "rv level main effect (directional_volatility_factor cache, existing)"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 有效币日（整币日 NaN 策略继承 provider）；"
                   "每日截面有效币数 >= 10 才计算残差。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01）；对照仅诊断不进 OOS。",
    },
    "source_and_transfer": "尾盘风险补偿为流动性风险时点结构的市场微观结构推演，"
                           "非源自特定论文；本地 24/7 市场无自然收盘，UTC 尾盘为人为时段"
                           "（已在 DATA_PLAN 登记），时段效应作为竞争解释诊断。",
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars; late = UTC [23:00,24:00) 12 bars",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=1; n_groups=5",
    "window_units": {"intraday": "5m bars (fixed GA terminal)", "smoothing": "none (no history dependency)"},
    "quality_policy": "closed_utc_288 path policy inherited from provider: excluded/incomplete coin-days NaN; "
                      "undefined ratios (zero-variance day) stay NaN; no fill; min 10 valid coins per day",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "late_risk_timing_premium_factor", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "Late-UTC-day variance share residualized on rv level; unresolved-risk timing premium"}

SETTING = {"data_needed": ["late_variance_share_5m_daily", "realized_vol_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 0, "preprocessing": "none", "params": {},
           "factor_direction": 1}

_MIN_SUPPORT = 10


def calc_factor(data_ctx):
    late = data_ctx["late_variance_share_5m_daily"]
    rv = data_ctx["realized_vol_5m_daily"]
    if not (late.index.equals(rv.index) and late.columns.equals(rv.columns)):
        late, rv = late.align(rv, join="inner")

    valid = late.notna() & rv.notna()
    n_valid = valid.sum(axis=1)
    x = rv.where(valid)
    y = late.where(valid)

    x_mean = x.mean(axis=1)
    y_mean = y.mean(axis=1)
    x_c = x.sub(x_mean, axis=0)
    y_c = y.sub(y_mean, axis=0)
    cov = (x_c * y_c).mean(axis=1)
    var = (x_c ** 2).mean(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        beta = cov / var.where(var > 0)
    beta = beta.where(np.isfinite(beta))

    resid = y_c - x_c.mul(beta, axis=0)  # == y - (y_mean + beta*(x - x_mean))
    factor = resid.where(valid & (n_valid >= _MIN_SUPPORT).to_numpy()[:, None])
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
