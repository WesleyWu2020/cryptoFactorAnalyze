"""Persistent intraday volume-volatility coupling premium (5m structure, daily, rb=1).

Batch batch_5m_r4_20261005 / C1. Pre-registered before labels (evidence_plan
ep_coupling_r4_20261005_v1). When high-turnover bars systematically coincide
with large |r| bars (persistent high corr(|r|, q)), price impact per unit
activity is high — liquidity providers face a steep supply curve and price
discovery is incomplete; such coins should earn a compensation premium over
the next day (factor_direction=+1). Batch-level IS evidence from
batch_5m_rb3_20261005: two persistent intraday-structure features (volume HHI,
late variance share) ordered next returns positively (t=+3.5/+4.4), supporting
the "persistent intraday structure -> premium" prediction against the daily
lottery-family prior. This is a NEW terminal (never used as factor input) and
a different measurement from the cached daily-volume_vol_elasticity_factor
(288 intraday bars vs 20 daily observations); the correlation gate must
quantify the distinction.

Signal available after D 23:59:59.999 UTC, executed D+1 00:00 open, held 1 day,
5 groups, IS 2024-01-01..2025-12-31.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "量波耦合度（corr(|r|, q)）持久偏高的币 = 单位活动价格冲击大、流动性供给"
                  "曲线陡的场所；供给者要求库存风险补偿且价格发现未完成，未来 1 日收益更高（+1）。"
                  "依据：(a) 机制先验——供给非弹性需要补偿，与库内 accepted 的 illiquidity 溢价同族"
                  "但测量不同（耦合结构 vs 冲击水平）；(b) rb3 批次级 IS 诊断——持久日内结构特征"
                  "（HHI/尾盘方差占比）观察方向为显著正溢价（t=+3.5/+4.4），反对日频彩票族先验。",
    "change": "新建因子：volume_return_corr_5m_daily 与 realized_vol_5m_daily 各取 20 日"
              " rolling mean（min_periods=15），逐日截面 OLS 残差 coupling_mean ~ rv_mean，"
              "factor_direction=+1。残差化排除 rv 水平（accepted 短 vol 方向）的污染。",
    "expected": "残差耦合高分币未来 1 日 next-open 收益更高；显著为负则注意力噪声解释"
                "（高耦合=散户赌场被高估）胜出；不显著先查覆盖与 rv 混杂。副作用：与日频"
                "volume_vol_elasticity_factor 的区分由相关性门控自证（不同测量口径）。",
    "factor_family": "liq",
    "parent_iter": "batch_5m_rb3_20261005 SEARCH_REVIEW（持久日内结构溢价批次级诊断）",
    "correlation_gate_note": "预检 PASS_WITH_WARNING：max|rho|=0.667 vs crypto_alpha_ppo_8_0_20260625_dollar_volume_rank"
                             "（0.6~0.85 区间）。论证：对方为日频 dollar volume 的 PPO 动量秩，度量的是量趋势"
                             "的方向位置；本因子是 5m 量波耦合结构的 rv 残差水平，无方向/趋势成分，字段与"
                             "构造不同质；0.667 的重叠说明高耦合币部分落在量趋势强的币上，但低于 0.85 拒绝线，"
                             "且与第二名以下差距明显（top10 均在 |rho|<=0.56 的 volatility_efficiency 族）。"
                             "若正式 IS 过门，增量检验（ep_coupling 的 frozen baseline ridge）以该因子为"
                             "baseline 复核。",
    "evidence_plan_ref": "outputs/factor_mine_r4_batch_20261005/evidence_plan.json#ep_coupling_r4_20261005_v1",
    "is_result": "IS 全硬门槛 PASS（2026-10-05, rb=1）：RankIC +0.0201（≥0.02，与 +1 一致）、ICIR +0.1606、"
                 "t=+4.34、trading_net 年化 +0.31/sharpe 1.57/maxdd 0.143/turnover 0.199、coverage 0.999；"
                 "all_costs 年化 +0.32（非成本敏感）；相关性门控 max|ρ|=0.667 vs dollar-volume PPO"
                 "（PASS_WITH_WARNING，论证见 correlation_gate_note）。OOS 验证（split 2026-01-01，单次）："
                 "RankIC +0.0175 同号、衰减 12.9%≤50%，但 trading_net OOS 年化 -0.39（sharpe -2.51）"
                 "→ OOS_REJECT（可盈利门 FAIL）。谱系 OOS_REJECT 累计 1 次。OOS 观察（IC 正而组合亏）"
                 "按协议不用于下一轮设计。",
    "oos_result": "reject: OOS trading_net 年化 -0.39（同号、衰减 12.9% 均过，可盈利门 FAIL）",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "volume_vol_elasticity",
              "statement": "5m 口径量波耦合度：corr_288(|r|, quote_volume) 的 20d 持久水平"
                           "（词表 T1 条的日内代理；与日频 corr_N(|ret|, q) 不同测量，proxy 差异已登记）"},
    "context": {"id": "vol_regime",
                "statement": "rv level 作为控制：同一 rv 水平下比较耦合结构"},
    "qualities": [{"id": "persistence", "statement": "20 日持续水平（非单日事件）"}],
    "direction": {"id": "premium",
                  "statement": "供给非弹性补偿溢价，符号事前固定为正"},
    "output": {"id": "residualized",
               "statement": "20d 耦合水平对 20d rv 水平逐日截面回归取残差"},
    "mechanism": "高成交额 bar 与大 |r| bar 持久重合 = 活动到达时价格必须大幅移动才能出清"
                 "（供给曲线陡）。做市/被动供给者承担更大库存风险，要求补偿；且冲击型"
                 "交易伴随的信息尚未完全入价。区别于 rv 水平（残差化）与日频耦合口径。",
    "fields": ["volume_return_corr_5m_daily", "realized_vol_5m_daily"],
    "expected_horizon": "1d",
    "invalidation": "残差 RankIC 稳定为负 → 注意力噪声/赌场解释胜出；符号不稳或近零 → 代理"
                    "对'供给弹性'的映射过弱，不外推机制穷尽。",
    "search_mode": "explore",
    "semantic_key": "volume_vol_elasticity|vol_regime|persistence|premium|residualized",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "liquidity_supply_inelasticity_premium",
    "proxy_id": "persistent_vol_volume_coupling_20d_residualized",
    "actors_and_constraint": "被动流动性供给者（做市/限价单）在耦合度高的币上承担更大的"
                             "逆向选择库存风险：同一单位成交活动带来更大价格位移，库存"
                             "估值波动更大。参与者身份为推测，本地无持仓身份数据。",
    "payoff_channel": "供给者要求更高的预期收益补偿才愿意挂出同样深度；同时冲击型成交"
                      "含有的信息未完全入价，后续价格向信息方向漂移。两者同向（+）。",
    "state_and_timing": "20d 持久状态（单日耦合噪声被平均掉）；效应在 D+1 开盘后的 1 日"
                        "持有期内兑现——补偿是持有期收益的一部分，不需要多日落定。",
    "observable_mapping": "corr_288(|r|, q) 的 20d 均值，对 rv 20d 均值截面残差 -> 供给"
                          "非弹性程度（proxy）；证据级别：proxy。耦合高也可能是注意力驱动"
                          "的噪声放大，机制卡无法凭此字段区分。",
    "competing_explanation": "波动驱动的注意力噪声交易（散户赌场）：高耦合币被投机需求"
                             "高估，未来收益更低（-1）。与主预测符号相反，由 IS 判定。",
    "novel_prediction": "持久日内量波耦合（rv 控制后）与未来 1 日收益正相关；区别于"
                        "日频 volume_vol_elasticity（20 个日观测的耦合，缓存内有历史）与"
                        "illiquidity_level（|ret|/成交额水平比率）。",
    "minimal_test": {
        "batch_id": "batch_5m_r4_20261005",
        "candidates": ["intraday_coupling_premium_factor"],
        "controls": ["rv 10/20d 主效应 DIAGNOSTIC_ONLY（库内波动族已有 accepted 结论，"
                     "见 ep_coupling_r4_20261005_v1）"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 整币日质量掩码；rolling min_periods=15/20；"
                   "常数序列 corr 为 NaN 保留；每日截面有效币数 >= 10 才计算残差。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=1）；对照仅诊断。",
    },
    "source_and_transfer": "机制先验承接 illiquidity_level 族（accepted）的供给补偿逻辑，"
                           "测量换成 5m 耦合结构；rb3 批次级诊断（持久结构溢价）提供 IS 侧"
                           "支持。股票文献的 Amihud/Kyle 类证据不能直接迁移为本地结论。",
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
    "window_units": {"intraday": "5m bars (fixed GA terminal corr over 288 bars)",
                     "smoothing": "20 calendar days (rolling mean, min_periods=15)"},
    "quality_policy": "closed_utc_288 path policy inherited from provider: excluded/incomplete coin-days NaN; "
                      "constant-sequence corr (std<=1e-12) stays NaN; rolling requires >=15 valid days of 20; "
                      "no fill; min 10 valid coins per day for the cross-sectional residual",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "intraday_coupling_premium_factor", "author": "local",
        "level": "daily", "category": "liq",
        "description": "Persistent 20d intraday volume-volatility coupling residualized on rv level; "
                       "liquidity supply inelasticity premium, long (rb=1)"}

SETTING = {"data_needed": ["volume_return_corr_5m_daily", "realized_vol_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "none", "params": {"window": 20},
           "factor_direction": 1}

_WINDOW = 20
_MIN_PERIODS = 15
_MIN_SUPPORT = 10


def calc_factor(data_ctx):
    coup = data_ctx["volume_return_corr_5m_daily"]
    rv = data_ctx["realized_vol_5m_daily"]
    if not (coup.index.equals(rv.index) and coup.columns.equals(rv.columns)):
        coup, rv = coup.align(rv, join="inner")

    coup_m = coup.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    rv_m = rv.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()

    valid = coup_m.notna() & rv_m.notna()
    n_valid = valid.sum(axis=1)
    x = rv_m.where(valid)
    y = coup_m.where(valid)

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
