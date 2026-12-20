"""Post-shock recovery x flow fade factor (raw 5m event study, daily output).

Hypothesis H1 of batch_5m_20261004: an early-day large down-move bar on heavy
quote volume (pre-registered shock event: q >= day-local 80% quantile and
bar return < 0, earliest such bar) followed by price recovery AND taker-flow
turning positive into the UTC close indicates temporary (liquidity-driven)
selling pressure that keeps fading after the D+1 open. Sustained pressure
(recovery weak, flow still negative) predicts continuation down. Direction
fixed a priori (+1): factor = recovery_amplitude * post_flow_mean. If the
evidence stably favors the information-pressure story (factor sign negative),
record it as the empirical answer; do not flip and re-run.

Raw 5m bars (data_frequency="5m"), full UTC day; output daily. Only complete
288-bar days with >=12 post-event bars (event at bar index <= 275) produce a
value; everything else NaN.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "日内大额主动卖出造成的价格下跌若是流动性驱动的暂时压力，收盘前压力消退（价格恢复+流量转正）"
                  "后 D+1 应继续恢复；若是信息性卖压则延续下跌。流动性供给者承担库存风险要求补偿，"
                  "且对冲需要时间使恢复不能瞬时完成。与库内 reversal 因子的区分：条件是'冲击事件后的"
                  "恢复形态'，不是跌幅本身。",
    "change": "新建因子（raw 5m）：事件=最早一根 q≥当日80%分位且 bar 收益<0 的 bar；"
              "恢复幅度 R=末日close/事件后最低价−1；消退 F=事件后窗口 f=2b/q−1 的均值；"
              "factor=R×F；整日 288 根完整、事件后 ≥12 根才输出，其余 NaN。",
    "expected": "R 高且 F>0（暂时压力）→ 次日正收益；F<0（持续卖压）→ 因子为负。区分预测："
                "'流量已转正但价格未恢复'的币在暂时压力解释下最强、信息解释下最弱。",
    "is_result": "REJECTED(STATISTICAL_REJECT) 2026-10-04: rb=1 RankIC 0.0118/t=1.81；trading_net 年化-0.47/"
                 "sharpe-3.25/turnover 1.48 FAIL，但 gross 年化+0.20/sharpe 1.05/maxdd 0.147 → 触发成本磨损"
                 "分支；rb=3 净-0.29（gross-0.06）、rb=5 净-0.14（gross+0.02, RankIC 0.016/t=3.82）均 FAIL，"
                 "{1,3,5} 分支关闭。毛 alpha 快速衰减，扣费不可交易。",
    "factor_family": "liquidity",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "large_move",
              "statement": "日内最早的高额成交下跌 bar（q≥当日80%分位 且 r<0）作为卖压冲击事件"},
    "context": None,
    "qualities": [{"id": "taker_confirm",
                   "statement": "事件后 taker 流量均值回正 = 压力消退确认"}],
    "direction": {"id": "reversal",
                  "statement": "暂时性卖压方向的后续恢复，消退确认后沿恢复方向做多、持续卖压做空，符号事前固定"},
    "output": {"id": "rank", "statement": "R×F 的每日每币分数"},
    "mechanism": "高成交下跌 bar 是流动性压力签名（止损连锁/做市撤单），压力消退后价格向冲击前共识回归；"
                 "流量未转正说明卖压是信息性的，延续下跌。与 liquidation_cascade 词的区别："
                 "本地无强平数据，事件只用成交额+下跌签名，是压力代理。",
    "fields": ["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "trade_count"],
    "expected_horizon": "1d",
    "invalidation": "恢复×消退结构稳定给出负号或零结构（事件主效应与条件结构无差异）即局部反证；"
                    "不显著先检查事件日期支持与测量质量。",
    "search_mode": "explore",
    "semantic_key": "large_move|-|taker_confirm|reversal|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "temporary_pressure_recovery",
    "proxy_id": "post_shock_recovery_x_flow_fade",
    "actors_and_constraint": "暂时压力来源：止损单连锁、做市商撤单后的流动性真空、非知情出货；"
                             "约束：承接方要求库存风险补偿且重建头寸需要时间。身份不可由 OHLCV 验证。",
    "payoff_channel": "价格偏离共识后套利资金拉回，恢复在 D+1 日内兑现；不能瞬时消除因为识别压力消退"
                      "需要事件后窗口的数据（至少 60 分钟）。",
    "state_and_timing": "仅在 D 日已观测到事件+消退信号后生效；信息性卖压（流量持续为负）反向。"
                        "早到事件有更多恢复观察窗口，晚到事件（末小时）不硬凑，按事前规则 NaN。",
    "observable_mapping": "5m bar 成交额分位+负收益 = 压力冲击事件（代理，非强平直接观测）；"
                          "事件后低价/close 恢复 = 消退幅度；事件后 taker 净流量 = 压力持续性。"
                          "证据级别：proxy。",
    "competing_explanation": "事件本身就是新信息（利空释放未完）→ 恢复弱、次日续跌。区分预测："
                             "F 已转正但 R 低的币，暂时压力解释下次日应最强（补偿最大），"
                             "信息解释下应最弱。",
    "novel_prediction": "事件币日内，恢复幅度与事件后流量均值的乘积对次日开盘收益的排序力为正；"
                        "区别于 unconditional 反转（库内 price_momentum/alpha 反转家族）。",
    "minimal_test": {
        "batch_id": "batch_5m_20261004",
        "candidates": ["post_shock_recovery_factor"],
        "controls": ["事件主效应（所有事件币日 R 主效应，DIAGNOSTIC_ONLY，缓存相关性诊断）",
                     "全市场同日冲击占比作为时间状态（设计检查，不评估）"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "整日 288 根有效 bar；事件后窗口 ≥12 根；阈值=当日 80% 成交额分位（事前固定）；"
                   "事件日期数与每日事件币数随报告归档。",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01）。",
    },
    "source_and_transfer": "流动性压力后恢复的微观结构推演（与 liquidity_spiral/liquidation_cascade 家族"
                           "共享压力叙事但测量不同：这里是事件后路径恢复，不是水平/变化率）；"
                           "无强平/OI 数据，事件签名是代理。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 bars required; event = earliest bar with q>=day-local 80% quantile and r<0",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=1; n_groups=5",
    "window_units": {"intraday": "5m bars (day-local event + post-event window)", "smoothing": "none"},
    "quality_policy": "complete-day 288 valid bars (finite, q>0, trades>0, 0<=b<=q); "
                      ">=12 post-event bars else NaN; day-local thresholds only; no fill",
    "aggregation_version": "custom raw_5m event study v1 (factor_analyse/factor_mining/post_shock_recovery_factor.py)",
}

TYPE = "regular"

META = {"factor_name": "post_shock_recovery_factor", "author": "local",
        "level": "daily", "category": "liquidity",
        "description": "Post-shock recovery amplitude x taker-flow fade from raw 5m bars"}

SETTING = {"data_needed": ["open", "high", "low", "close", "quote_volume",
                           "taker_buy_quote_volume", "trade_count"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 0,
           "preprocessing": "none", "params": {}, "factor_direction": 1}

_QUANTILE = 0.80
_MIN_POST_BARS = 12


def calc_factor(data_ctx):
    q = data_ctx["quote_volume"]
    b = data_ctx["taker_buy_quote_volume"]
    trades = data_ctx["trade_count"]
    close = data_ctx["close"]
    low = data_ctx["low"]
    open_ = data_ctx["open"]

    day = q.index.normalize()
    days = pd.DatetimeIndex(day.unique(), name="date")
    valid = (np.isfinite(q) & np.isfinite(b) & np.isfinite(trades)
             & np.isfinite(close) & np.isfinite(low) & np.isfinite(open_)
             & (q > 0) & (trades > 0) & (b >= 0) & (b <= q)
             & (close > 0) & (low > 0) & (open_ > 0))
    codes, _uniques = pd.factorize(day.values, sort=True)
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    ends = np.r_[starts[1:], len(codes)]

    c_all = close.to_numpy(dtype="float64")
    l_all = low.to_numpy(dtype="float64")
    o_all = open_.to_numpy(dtype="float64")
    q_all = q.to_numpy(dtype="float64")
    b_all = b.to_numpy(dtype="float64")
    good_all = valid.to_numpy(dtype=bool)

    factor = pd.DataFrame(np.nan, index=days, columns=q.columns)
    bars_per_day = 288
    bar_index = np.arange(bars_per_day)[:, None]
    for row, (s, e) in enumerate(zip(starts, ends)):
        d = days[row]
        if e - s != bars_per_day:
            continue
        good = good_all[s:e]
        if not good.all(axis=0).any():
            continue
        c, l, o = c_all[s:e], l_all[s:e], o_all[s:e]
        qq, bb = q_all[s:e], b_all[s:e]
        prev = np.empty_like(c)
        prev[0] = o[0]
        prev[1:] = c[:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = c / prev - 1.0
            f = 2 * bb / qq - 1
        thr = np.nanquantile(np.where(good, qq, np.nan), _QUANTILE, axis=0)
        event = good & (qq >= thr) & (r < 0)
        has_event = event.any(axis=0)
        if not has_event.any():
            continue
        k = np.argmax(event, axis=0)  # earliest event bar per column
        k = np.where(has_event, k, bars_per_day)
        post = bar_index > k[None, :]
        post_count = post.sum(axis=0)
        post_ok = has_event & (post_count >= _MIN_POST_BARS)
        if not post_ok.any():
            continue
        low_post = np.where(post & good, l, np.inf).min(axis=0)
        f_post_sum = np.where(post & good, f, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            recovery = c[-1] / low_post - 1.0
            fade = f_post_sum / post_count
        value = recovery * fade
        value = np.where(post_ok & np.isfinite(value) & (low_post > 0), value, np.nan)
        factor.iloc[row] = value

    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
