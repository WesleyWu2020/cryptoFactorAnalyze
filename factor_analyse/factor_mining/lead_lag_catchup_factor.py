"""Intraday lead-lag catch-up factor (raw 5m cross-asset propagation).

Hypothesis H5 of batch_5m_20261004: within the Binance USDT perp complex,
high-attention coins move first and low-attention coins follow with a lag
(attention/execution constraints delay arbitrage). The un-responded part of
today's market move — proportional to each coin's lagged sensitivity — keeps
converging after the D+1 open. factor = (ret_i,D - mkt_D) * beta_lag_i where
beta_lag is the coin's average correlation between its 5m returns and the
equal-weight market return lagged 1..4 bars (20 minutes). Direction fixed
a priori (+1): positive factor = under-responded coin, expected to catch up
along the market direction. If evidence shows beta_lag adds no ordering
beyond contemporaneous beta or residual is pure reversal, record it; do not
re-sign.

Market return per bar = equal-weight mean of member coins' bar returns,
excluding the coin itself, using only bars valid at that time (q>0,
trades>0, finite positive close) — concurrent data only, no future members.
Daily residual ret_i,D - mkt_D uses close-to-close returns with D-1 warmup.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "top50 内部价格发现存在先后梯度：领先币（BTC/高关注）先动，滞后币因注意力/下单延迟未"
                  "完成响应；信息最终反映到全市场，滞后币的未响应部分在 D+1 完成收敛。收益来源是注意力"
                  "约束下套利的时滞，不是新信息。与纯残余动量的区分：用 lagged beta 加权，不是裸 residual。",
    "change": "新建因子（raw 5m）：每 bar 等权市场收益 m_k（剔除自身，仅用当时有效 bar）；"
              "beta_lag_i = mean_{l=1..4} corr(m_{k-l}, r_{i,k})（日内 ≥240 有效配对）；"
              "factor = (ret_i,D − mkt_D) × beta_lag_i；warmup=1 日。",
    "expected": "滞后响应强且残余未收敛的币沿市场方向延续；与同期 beta 水平的 rank 相关应低"
                "（区分检验，不读未来）。若 beta_lag 全截面近似常数则因子退化为 residual，"
                "记为代理无增量。",
    "is_result": "REJECTED (STATISTICAL_REJECT, batch_5m_20261004): rb=1 IS 全门槛 FAIL——"
                  "RankIC 0.0034 / ICIR 0.017 / t=-0.41；gross 年化 -0.15 / sharpe -0.71；"
                  "trading_net 年化 -0.64 / sharpe -4.97 / maxdd 0.87 / turnover 1.56。"
                  "排序无预期方向也无统计功效：top50 内部 5~20min 滞后响应结构对次日开盘无可区分收敛信号。"
                  "区分对照（同期 beta rank 相关、裸 residual）因主候选已拒未消耗预算，记 remaining_unknowns。",
    "factor_family": "momentum",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "intraday_structure",
              "statement": "个币 5m 收益对市场等权收益的 1~4 bar 滞后响应结构（日内先后依赖）"},
    "context": None,
    "qualities": [{"id": "multi_horizon_consistency",
                   "statement": "4 个 lag（5~20 分钟）响应的一致平均，非单 lag 噪声"}],
    "direction": {"id": "relative_value",
                  "statement": "相对市场冲击的未响应部分沿市场方向收敛，符号事前固定 +1"},
    "output": {"id": "rank", "statement": "残余动量×滞后响应的每日每币分数"},
    "mechanism": "注意力与执行约束使部分交易者延迟对市场价格发现的响应；先行币已完成定价，滞后币的"
                 "收敛在 D+1 继续。区别于市场 beta：载荷是滞后响应而非同期暴露。",
    "fields": ["open", "close", "quote_volume", "trade_count"],
    "expected_horizon": "1d",
    "invalidation": "beta_lag 与次日收益的预设正关系稳定为负，或因子排序与同期 beta 主效应恒等"
                    "（无增量）即局部反证；不显著先检查测量与样本。",
    "search_mode": "explore",
    "semantic_key": "intraday_structure|-|multi_horizon_consistency|relative_value|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "intraday_lead_lag_convergence",
    "proxy_id": "lagged_beta_x_residual_momentum",
    "actors_and_constraint": "滞后币的边际交易者：关注/执行受限（ alert 驱动、跨市场搬砖、人工下单）；"
                             "约束：注意力有限与下单延迟，不能逐 bar 同步响应市场。属推测，无账户数据。",
    "payoff_channel": "价格发现的跨币传导时滞使滞后币价格暂时偏离其对市场状态的合理响应；套利者"
                      "收敛它需时，1 日内兑现。",
    "state_and_timing": "市场有显著共同移动时传导最明显；全日聚合的 lagged beta 条件化残余；"
                        "D+1 开盘执行，预测 1 日收敛。",
    "observable_mapping": "5m 等权市场收益（剔除自身，当时有效成员）与个币收益的滞后相关 = 传导速度代理；"
                          "日残余 = 已未响应程度。证据级别：proxy。",
    "competing_explanation": "就是市场 beta 的时变相乘——区分检验：因子排序与同期 beta 水平 rank 相关"
                             "应低；若 ρ 高则并入 beta 机制按冗余处理。另一竞争解释：残余是纯短期反转"
                             "（应方向为负）——登记为方向反证的判别条件。",
    "novel_prediction": "滞后响应高的币中，正残余次日继续（收敛），负残余次日反弹（反向收敛）；"
                        "排序不同于裸 residual 与裸 beta。",
    "minimal_test": {
        "batch_id": "batch_5m_20261004",
        "candidates": ["lead_lag_catchup_factor"],
        "controls": ["裸残余动量 residual 主效应（DIAGNOSTIC_ONLY，缓存相关性诊断）",
                     "同期 beta 水平（库内 beta_exposure 家族缓存相关性诊断）"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "beta_lag 需日内 ≥240 有效配对；残余需 D 与 D-1 日 valid close；"
                   "每 bar 市场收益需 ≥20 有效成员。",
        "decision": "过 IS 全门槛才跑一次 OOS；对照只诊断。",
    },
    "source_and_transfer": "Hou-Moskowitz 价格延迟与跨资产传导的日内代理化推演；本地无账户注意力数据，"
                           "lagged beta 只是传导速度的测量，不识别交易者身份。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00); market return uses concurrent valid bars only",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=1; n_groups=5",
    "window_units": {"intraday": "5m bars, lags 1..4 (=20 min)", "smoothing": "1 calendar day (daily residual)"},
    "quality_policy": "bar valid = finite positive close & q>0 & trades>0; beta_lag needs >=240 valid pairs/day; "
                      "market bar needs >=20 valid members; residual needs D and D-1 close; no fill",
    "aggregation_version": "custom raw_5m lead-lag v1 (factor_analyse/factor_mining/lead_lag_catchup_factor.py)",
}

TYPE = "regular"

META = {"factor_name": "lead_lag_catchup_factor", "author": "local",
        "level": "daily", "category": "momentum",
        "description": "Residual momentum weighted by intraday lagged market-response beta"}

SETTING = {"data_needed": ["open", "close", "quote_volume", "trade_count"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 1,
           "preprocessing": "none", "params": {}, "factor_direction": 1}

_LAGS = (1, 2, 3, 4)
_MIN_PAIRS = 240
_MIN_MEMBERS = 20


def _lagged_beta(returns, market, good):
    """Mean over lags of per-column corr between lagged market and coin returns."""
    betas = []
    for lag in _LAGS:
        m_lag = np.full_like(market, np.nan)
        m_lag[lag:] = market[:-lag]
        valid = good & np.isfinite(m_lag)[:, None] & np.isfinite(returns)
        n = valid.sum(axis=0)
        mx = np.where(valid, m_lag[:, None], 0.0).sum(axis=0)
        rx = np.where(valid, returns, 0.0).sum(axis=0)
        mx2 = np.where(valid, m_lag[:, None] ** 2, 0.0).sum(axis=0)
        rx2 = np.where(valid, returns ** 2, 0.0).sum(axis=0)
        mrx = np.where(valid, m_lag[:, None] * returns, 0.0).sum(axis=0)
        count = np.maximum(n, 1)
        cov = mrx / count - (mx / count) * (rx / count)
        vm = mx2 / count - (mx / count) ** 2
        vr = rx2 / count - (rx / count) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = cov / np.sqrt(np.maximum(vm * vr, 0.0))
        corr = np.where((n >= _MIN_PAIRS) & (vm > 0) & (vr > 0), corr, np.nan)
        betas.append(corr)
    return np.nanmean(np.stack(betas), axis=0)


def calc_factor(data_ctx):
    q = data_ctx["quote_volume"]
    trades = data_ctx["trade_count"]
    close = data_ctx["close"]
    open_ = data_ctx["open"]

    day = q.index.normalize()
    days = pd.DatetimeIndex(day.unique(), name="date")
    good = (np.isfinite(q) & np.isfinite(trades) & np.isfinite(close) & np.isfinite(open_)
            & (q > 0) & (trades > 0) & (close > 0) & (open_ > 0)).to_numpy(dtype=bool)
    codes, _ = pd.factorize(day.values, sort=True)
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    ends = np.r_[starts[1:], len(codes)]

    c_all = close.to_numpy(dtype="float64")
    o_all = open_.to_numpy(dtype="float64")

    factor = pd.DataFrame(np.nan, index=days, columns=q.columns)
    last_close = np.full(len(q.columns), np.nan)
    for row, (s, e) in enumerate(zip(starts, ends)):
        n_bars = e - s
        g = good[s:e]
        c = c_all[s:e]
        o = o_all[s:e]
        if n_bars < 2 or not g.any():
            last_close = np.where(np.isfinite(c[-1]), c[-1], last_close)
            continue
        prev = np.empty_like(c)
        prev[0] = o[0]
        prev[1:] = c[:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = c / prev - 1.0
        member = g & np.isfinite(r)
        counts = member.sum(axis=1)
        r_masked = np.where(member, r, np.nan)
        with np.errstate(invalid="ignore"):
            m_sum = np.nansum(r_masked, axis=1)
            market = np.where(counts >= _MIN_MEMBERS,
                              m_sum / np.maximum(counts, 1), np.nan)

        beta_lag = _lagged_beta(r, market, member)

        daily_close = c[-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = daily_close / last_close - 1.0
        valid_ret = np.isfinite(ret) & member.any(axis=0)
        with np.errstate(invalid="ignore"):
            mkt_ret = np.nanmean(np.where(valid_ret, ret, np.nan))
        resid = ret - mkt_ret
        value = resid * beta_lag
        ok = np.isfinite(value) & valid_ret
        factor.iloc[row] = np.where(ok, value, np.nan)
        last_close = np.where(np.isfinite(daily_close), daily_close, last_close)

    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
