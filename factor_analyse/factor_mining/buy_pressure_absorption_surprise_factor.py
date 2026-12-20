"""Buy-pressure absorption surprise factor (own-baseline surprise, full universe).

Variant of absorbed_taker_buy_factor (batch_5m_20261004 H2; new batch
batch_5m_20261004_r2): H2 conditioned on the f̄>0 level subset (~5-8 coins/day,
258/728 all-NaN days), which made the test underpowered (RankIC +0.0188, t=1.32,
direction consistent with the prior). Same mechanism (absorbed informed buying),
redesigned measurement: instead of a cross-sectional level mask, both dimensions
are time-series surprises relative to each coin's own recent baseline, scored
over the full universe.

Score (pre-registered): per coin, f̄ = 2*Σtaker_buy_quote/Σquote_volume − 1;
Δf̄ = f̄_t − mean(f̄_{t-10..t-1}) (>=5 valid baseline days); corr_dev =
corr_t − mean(corr_{t-10..t-1}) for flow_price_corr_5m_daily. factor =
pct_rank(Δf̄) * pct_rank(−corr_dev), where coins lacking corr data take the
neutral absorption rank 0.5 AFTER ranking (pre-registered neutral handling:
they stay in the Δf̄ rank universe but contribute no absorption information).
Scored over the full universe where Δf̄ valid.
Direction fixed a priori (+1): unusual buy pressure that failed to move price
(absorbed) resolves upward as private information catches up. Suppression
competing explanation (direction -1) unchanged from H2's registration.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "同 H2（batch_5m_20261004）：主动买入大但价格不涨 = 被动卖方吸收，知情积累解释预测次日"
                  "正收益（方向+1），压制解释预测负（-1）。H2 的 f̄>0 水平掩码使支持集只剩 ~5-8 币/日、"
                  "728 日中 258 日全 NaN，功效不足（t=1.32）。本变体不改机制，改测量：把水平条件换成"
                  "相对自身 10 日基线的买压意外（Δf̄），吸收维度同样用 corr 相对自身基线的偏离，"
                  "在全 universe 上打分，解决功效问题。",
    "change": "新建因子：Δf̄ = f̄ − mean(f̄, past 10d excl today)（≥5 个有效基线日，否则 NaN）；"
              "corr_dev = flow_price_corr − mean(corr, past 10d excl today)；"
              "factor = pct_rank(Δf̄) × rank(−corr_dev)，corr 缺失币在排序后取中性中位 0.5，"
              "不再做 f̄>0 子集掩码。实现注记：首版把 corr 缺失先填 0 再排序，0 进入 rank 分母使"
              "分值依赖截面宽度，check_cutoff 回放失败（IMPLEMENTATION_INVALID，机制未变），"
              "改为排序后赋中性 0.5。",
    "expected": "买压意外高且当日流价背离（被吸收）的币次日收益为正；排序力来自交互而非 Δf̄ 主效应"
                "（库内已有 taker 流主效应类因子，相关性门控与对照负责区分）；corr_dev 中性填充"
                "不贡献排序差异。若因子退化为 Δf̄ 主效应（|ρ| 高 vs 库内 flow 因子）记无增量。",
    "is_result": "REJECTED(STATISTICAL_REJECT, batch_5m_20261004_r2) 2026-10-04: RankIC -0.0031 / "
                 "rankICIR -0.020 / t=-0.91（事前方向 +1，点估计为反号但不显著）；gross 年化 -0.11 / sharpe -0.56；"
                 "trading_net 年化 -0.61 / sharpe -5.27 / maxdd 0.85 / turnover 1.51；label coverage 2.24。"
                 "相关性门控 max|ρ|=0.396（vs absorbed_taker_buy_factor），无换皮。未跑 OOS。"
                 "功效问题已解决（支持 49-50 币/日），全 universe 下交互排序无正向预测力；"
                 "负点估计与压制/反转竞争解释方向一致但 |t|<1，不构成压制解释被证实。"
                 "实现注记：首版中性填充实现 check_cutoff 回放失败（rank 分母含截面宽度），"
                 "已改为排序后赋中性 0.5 并复验逐位一致。",
    "factor_family": "order_flow",
    "parent_factor_id": "absorbed_taker_buy_factor",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "taker_imbalance",
              "statement": "主动买失衡相对自身 10 日基线的时序意外 Δf̄（taker_imbalance 词条含时序变化口径）"},
    "context": None,
    "qualities": [{"id": "taker_confirm",
                   "statement": "flow_price_corr 相对自身基线的负偏离 = 今日主动流被吸收（确认/条件质量）"}],
    "direction": {"id": "continuation",
                  "statement": "被吸收的买压意外沿买入方向延续（知情积累），符号事前固定 +1"},
    "output": {"id": "rank", "statement": "两个 pct_rank 的乘积，全 universe 每日每币一个分数"},
    "mechanism": "同 H2：知情买方分批被动吸收筹码时价格被卖方流动性压制，信息兑现前形成可延续漂移。"
                 "与 H2 的差异仅在测量（基线意外 vs 水平子集），机制与方向假设未变。",
    "fields": ["quote_volume", "taker_buy_quote_volume", "flow_price_corr_5m_daily"],
    "expected_horizon": "1d",
    "invalidation": "Δf̄×背离度与次日收益的预设正关系稳定为负（压制解释胜出）；或与库内 taker 流主效应"
                    "因子排序恒等（无增量）即局部反证；不显著先检查测量与样本。",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|-|taker_confirm|continuation|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "absorbed_flow_information",
    "proxy_id": "buy_pressure_surprise_x_corr_deviation",
    "actors_and_constraint": "同 H2：知情买方（私有信息、执行耐心）vs 被动卖方（库存/出货）；约束：买方不打"
                             "价格分批吸收。身份不可由 OHLCV 直接验证，属推测。",
    "payoff_channel": "私有信息在后续 1 日兑现，吸收期价格未充分反映信息 → 正漂移。",
    "state_and_timing": "生效状态从 H2 的'绝对买入水平为正'改为'买入意外为正'：慢性买方（f̄ 结构性>0）"
                        "不再被无条件标记，只有超出自身常态的买压+当日背离才构成吸收状态。",
    "observable_mapping": "Δf̄ = 主动买压相对自身基线的意外（时序口径，截面可比）；corr_dev = 今日流价相关"
                          "相对自身基线的偏离（吸收代理）。证据级别：proxy。",
    "competing_explanation": "同 H2 压制解释（方向 -1）。新增测量层面的竞争解释：Δf̄ 可能主要承载短期"
                             "反转（买压意外高 → 次日回落），区分预测：若反转占优，交互项在高背离区应"
                             "显著弱于 Δf̄ 主效应且总排序为负。",
    "novel_prediction": "全 universe 上，Δf̄ 高且 corr_dev 负（背离）的币次日最正；排序不同于 Δf̄ 主效应、"
                        "不同于 corr 水平（H2 已实现低功效正信号）。",
    "minimal_test": {
        "batch_id": "batch_5m_20261004_r2",
        "candidates": ["buy_pressure_absorption_surprise_factor"],
        "controls": ["Δf̄ 主效应 rank(Δf̄) 单独（DIAGNOSTIC_ONLY）",
                     "−corr_dev 主效应 rank(−corr_dev) 单独（DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "Δf̄ 有效（≥5 基线日）币日，预期 ~45-50/日；corr NaN 中性填充不减少支持集。",
        "decision": "过 IS 全门槛才跑一次 OOS；对照只作机制诊断，恒 DIAGNOSTIC_ONLY。",
    },
    "source_and_transfer": "H2 的测量修复变体（research-frontier 诊断：功效不足 → 时序意外+全宇宙）；"
                           "Kyle 传统的代理化表达，非特定论文本地复现。",
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant.h5 (daily taker fields) + data/crypto_quant_5m (corr terminal)",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars for corr terminal; daily taker fields from H5",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=1; n_groups=5",
    "window_units": {"intraday": "5m bars (GA terminal corr)", "smoothing": "10 calendar day own-baseline (excl today)"},
    "quality_policy": "closed_utc_288_v2 policy for corr; baseline needs >=5 valid days in past 10; "
                      "coins missing corr_dev take neutral absorption rank 0.5 assigned AFTER ranking "
                      "(pre-registered); no other fill",
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {"factor_name": "buy_pressure_absorption_surprise_factor", "author": "local",
        "level": "daily", "category": "order_flow",
        "description": "Own-baseline buy-pressure surprise absorbed by passive sellers (corr deviation)"}

SETTING = {"data_needed": ["quote_volume", "taker_buy_quote_volume", "flow_price_corr_5m_daily"],
           "data_frequency": "daily", "universe": "historical_top50",
           "warmup_bars": 10, "preprocessing": "none", "params": {},
           "factor_direction": 1}

_BASELINE_DAYS = 10
_MIN_BASELINE = 5


def _own_baseline_surprise(x: pd.DataFrame, days: int, min_valid: int) -> pd.DataFrame:
    """x_t minus rolling mean of x over past `days` rows excluding today."""
    base = x.shift(1).rolling(days, min_periods=min_valid).mean()
    return x - base


def calc_factor(data_ctx):
    q = data_ctx["quote_volume"]
    b = data_ctx["taker_buy_quote_volume"]
    corr = data_ctx["flow_price_corr_5m_daily"]
    q, b = q.align(b, join="inner")
    corr = corr.reindex(index=q.index, columns=q.columns)

    fbar = 2 * b / q.where(q > 0) - 1
    dfbar = _own_baseline_surprise(fbar, _BASELINE_DAYS, _MIN_BASELINE)
    corr_dev = _own_baseline_surprise(corr, _BASELINE_DAYS, _MIN_BASELINE)

    valid = dfbar.notna()
    valid_c = corr_dev.notna()

    rank_f = dfbar.rank(axis=1, pct=True)
    # Neutral handling (pre-registered): coins without corr evidence rank at the
    # absorption midpoint AFTER ranking, so the rank denominator is the Δf̄-valid
    # universe only and the neutral value is invariant to cross-section size
    # (a fill-before-rank 0 would enter the denominator and break cutoff replay).
    rank_c = (-corr_dev).where(valid_c).rank(axis=1, pct=True).where(valid_c, 0.5)
    factor = (rank_f * rank_c).where(valid)
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
