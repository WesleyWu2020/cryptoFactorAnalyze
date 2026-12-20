"""Persistent downside variance-share pressure (5m structure, daily, rb=1).

Batch batch_5m_r4_20261005 / C3. Pre-registered before labels (evidence_plan
ep_downside_r4_20261005_v1). Coins whose variance is persistently dominated by
down-bars are venues of ongoing one-way distribution pressure: informed
holders selling into any strength leaves downside-dominated 5m variance, and
unabsorbed pressure continues into the next day (factor_direction=-1). This is
the third dimension of variance structure beyond the tested rv level
(accepted short-vol) and late-session timing (batch_5m_rb3_20261005 H-C):
directional composition. The competing explanation — crash-risk compensation —
predicts +1 and is registered as such. The rb3 lesson (daily lottery priors
reversed sign on persistent intraday structure) is recorded as a risk, not a
reason to skip the test.

Signal available after D 23:59:59.999 UTC, executed D+1 00:00 open, held 1 day,
5 groups, IS 2024-01-01..2025-12-31.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "方差持久由下行 bar 主导的币 = 持续单向卖压（分销）场所；压力未被承接、"
                  "延续到次日，收益更低（-1）。依据：(a) 机制先验——分销/出货在 5m 上留下"
                  "下行方差构成签名，与信息性买入的持续结构（H2 若成立应留下上行构成）"
                  "方向相反；(b) 方差结构三维（水平/时点/方向构成）中方向构成是唯一未测维。"
                  "rb3 教训（日频彩票先验在持久日内结构上反向）已登记为风险，不构成否决。",
    "change": "新建因子：downside_share_5m_daily 与 realized_vol_5m_daily 各取 20 日"
              " rolling mean（min_periods=15），逐日截面 OLS 残差 downside_mean ~ rv_mean，"
              "factor_direction=-1。残差化排除 rv 水平（accepted 短 vol 方向）的污染。",
    "expected": "残差下行占比高分币未来 1 日 next-open 收益更低；显著为正则崩盘补偿解释"
                "胜出。副作用：与日频 downside 代理（downside_risk +1 方向、directional_volatility"
                " OHLC 区间）的区分由相关性门控自证。",
    "factor_family": "volatility",
    "parent_iter": "batch_5m_rb3_20261005（方差时点维 H-C）+ 库内波动族 accepted 基线",
    "evidence_plan_ref": "outputs/factor_mine_r4_batch_20261005/evidence_plan.json#ep_downside_r4_20261005_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, wrong_sign) 2026-10-05：rb=1 IS RankIC +0.0057 与事前 -1 "
                 "相反（t=-1.49 不显著），ICIR -0.055；trading_net 年化 +0.06/sharpe 0.40/maxdd 0.249/"
                 "turnover 0.329，全门槛 FAIL。分销压力预测未获支持；观察号为正但不显著，同样不构成"
                 "崩盘补偿解释（+1）的证据。方差方向构成维无显著截面信息；不外推为方差结构穷尽。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "tail_asymmetry",
              "statement": "收益方差的下行构成占比（tail_asymmetry 词的下行口径，二阶矩方向分解），"
                           "5m bar 级测量的 20d 持久水平"},
    "context": {"id": "vol_regime",
                "statement": "rv level 作为控制：同一 rv 水平下比较下行构成"},
    "qualities": [{"id": "persistence", "statement": "20 日持续水平（非单日事件）"}],
    "direction": {"id": "premium",
                  "statement": "分销压力延续，符号事前固定为负"},
    "output": {"id": "residualized",
               "statement": "20d 下行占比对 20d rv 水平逐日截面回归取残差"},
    "mechanism": "下行 bar 的 r² 占全日 r² 比例持久偏高 = 价格行动由卖压主导的时间占比高。"
                 "若该卖压是持续分销（知情 holder 逢强出货），压力在未出清前延续到次日。"
                 "区别于 rv 水平（残差化）与 late 时点（已测 H-C）；与偏度三阶矩不同，"
                 "这是二阶矩的方向分解。",
    "fields": ["downside_share_5m_daily", "realized_vol_5m_daily"],
    "expected_horizon": "1d",
    "invalidation": "残差 RankIC 稳定为正 → 崩盘风险补偿解释胜出；近零 → 构成维度无截面"
                    "信息，不外推为方差结构穷尽（水平/时点/耦合等其它维度未因此关闭）。",
    "search_mode": "explore",
    "semantic_key": "tail_asymmetry|vol_regime|persistence|premium|residualized",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "downside_variance_distribution_pressure",
    "proxy_id": "persistent_downside_share_20d_residualized",
    "actors_and_constraint": "分销方（早期 holder/解锁筹码/做空方）的持续性卖出由被动买盘承接；"
                             "供给者身份为推测，本地无持仓身份数据。若卖压是暂时流动性缺口"
                             "而非持续分销，压力应在 D 内出清，不支持延续预测。",
    "payoff_channel": "未出清的分销压力在 D+1 继续压低价格；不能立即套利消除因为承接"
                      "能力受限且卖压持续到达。",
    "state_and_timing": "20d 持久状态（单日构成噪声被平均掉）；效应在 D+1 开盘后的 1 日"
                        "持有期内兑现。",
    "observable_mapping": "sum(r² where r<0)/sum(r²) 的 20d 均值，对 rv 20d 均值截面残差"
                          " -> 持续卖压构成（proxy）；证据级别：proxy。下行构成也可能来自"
                          "大盘 beta 的下行日，机制卡不声称剥离市场成分。",
    "competing_explanation": "崩盘风险补偿：下行构成高的币承担更多 crash 暴露，投资者要求"
                             "补偿 → +1（与库内 downside_risk +1 先验同向）。与主预测符号"
                             "相反，由 IS 判定。",
    "novel_prediction": "持久（20d）下行方差构成（rv 控制后）与未来 1 日收益负相关；区别于"
                        "已测 rv 水平、late 时点构成、日频 downside 代理三个口径。",
    "minimal_test": {
        "batch_id": "batch_5m_r4_20261005",
        "candidates": ["downside_share_persistence_factor"],
        "controls": ["rv 20d mean 主效应 DIAGNOSTIC_ONLY（库内波动族已有 accepted 结论，"
                     "见 ep_downside_r4_20261005_v1）"],
        "direction": -1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "GA 终端 closed_utc_288_v2 整币日质量掩码；零方差日 share undefined 保留 NaN；"
                   "rolling min_periods=15/20；每日截面有效币数 >= 10 才计算残差。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=1）；对照仅诊断。",
    },
    "source_and_transfer": "方差方向构成是经典半方差/偏度文献的截面表达，但股票证据不能直接迁移；"
                           "本地 rb3 批次（时点维 wrong-sign）提示日内构成维的符号先验不稳，"
                           "已登记两个相反预测由 IS 判定。",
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
    "window_units": {"intraday": "5m bars (fixed GA terminal)", "smoothing": "20 calendar days (rolling mean, min_periods=15)"},
    "quality_policy": "closed_utc_288 path policy inherited from provider: excluded/incomplete coin-days NaN; "
                      "zero-variance day keeps share undefined (NaN, never filled with 0); "
                      "rolling requires >=15 valid days of 20; "
                      "no fill; min 10 valid coins per day for the cross-sectional residual",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "downside_share_persistence_factor", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "Persistent 20d downside variance share residualized on rv level; "
                       "downside distribution pressure continuation, short (rb=1)"}

SETTING = {"data_needed": ["downside_share_5m_daily", "realized_vol_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "none", "params": {"window": 20},
           "factor_direction": -1}

_WINDOW = 20
_MIN_PERIODS = 15
_MIN_SUPPORT = 10


def calc_factor(data_ctx):
    down = data_ctx["downside_share_5m_daily"]
    rv = data_ctx["realized_vol_5m_daily"]
    if not (down.index.equals(rv.index) and down.columns.equals(rv.columns)):
        down, rv = down.align(rv, join="inner")

    down_m = down.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()
    rv_m = rv.rolling(_WINDOW, min_periods=_MIN_PERIODS).mean()

    valid = down_m.notna() & rv_m.notna()
    n_valid = valid.sum(axis=1)
    x = rv_m.where(valid)
    y = down_m.where(valid)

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
