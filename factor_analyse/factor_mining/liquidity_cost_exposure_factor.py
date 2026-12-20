"""Own trading-cost proxy exposure to market returns, known at daily close.

This is an observational Amihud/log-cost proxy, not a quoted spread or a
replication of the liquidity-adjusted CAPM. No future return enters the score.
"""
import numpy as np
import pandas as pd

TYPE = "regular"
META = {"factor_name": "liquidity_cost_exposure_factor", "author": "local",
        "level": "daily", "category": "liquidity",
        "description": "60d own log-Amihud sensitivity to falling LOO PIT market returns"}
SETTING = {
    "data_needed": ["close", "quote_volume"], "universe": "historical_top50",
    "context_eligible": True, "warmup_bars": 62, "preprocessing": "mad_rank",
    "params": {"window": 60, "min_observations": 40, "min_other_members": 20,
               "denominator_floor": 1e-12}, "factor_direction": 1,
}
ITER_NOTE = {
    "op_type": "add_factor",
    "hypothesis": "Coins whose liquidity-cost proxy rises when the market falls may require compensation beyond their ordinary illiquidity level",
    "change": "Reverse the old return-on-market-liquidity channel: centered OLS of own log Amihud on leave-own-out PIT market returns, negated,60d/40 paired observations",
    "expected": "Higher positive cost exposure predicts higher next-open returns; within positive exposure, slope exceeds matched mean log-Amihud control. Confounding by volatility/return beta remains possible",
    "factor_family": "liquidity",
    "evidence_plan_ref": "outputs/factor_mine_liquidity_cost_20261022/plan_rb1.json#evidence",
}
MECHANISM_CARD = {
    "mechanism_id": "liquidity_cost_market_risk_compensation",
    "proxy_id": "neg_centered_beta60_log_amihud_on_loo_pit_market_return_min40",
    "actors_and_constraint": "Investors may demand compensation for assets costly to exit in market downturns; account identity, depth and actual execution costs are unobserved",
    "payoff_channel": "Exposure to poor liquidation opportunities in bad wealth states may lower price and raise required return; empirical one-day trading reward remains unproven",
    "state_and_timing": "Trailing60day structural exposure, not a transient jump; score available after D close, entryD+1. Exposure persistence motivates but does not prove survival to entry",
    "observable_mapping": "log(abs(close return)/quote volume) is a cost proxy; negative covariance with other PIT members' market return measures cost-market coupling, not a directly identified liquidity beta",
    "competing_explanation": "Ordinary illiquidity level or volatility/return-beta confounding explains ordering; compare matched mean log-Amihud. This one contrast does not eliminate all confounders",
    "novel_prediction": "Own cost versus market return differs from prior own return versus market liquidity, own liquidity trend, and jump/flow exhaustion",
    "minimal_test": ITER_NOTE["evidence_plan_ref"],
    "source_and_transfer": "Acharya-Pedersen(2005), Asset pricing with liquidity risk, doi:10.1016/j.jfineco.2004.06.007, own-liquidity/market-return channel. Equity theory translated to daily perpetual Amihud proxy; not established crypto alpha",
}
SEMANTIC_PLAN = {
    "event": {"id": "liquidity_cost_market_coupling", "statement": "Own liquidity-cost proxy exposure to market returns"},
    "context": None,
    "qualities": [{"id": "persistence", "statement": "Trailing60day exposure estimate with40 paired observations"}],
    "direction": {"id": "premium", "statement": "Positive compensation for costs worsening when the market falls"},
    "output": {"id": "rank", "statement": "One cross-sectional score per coin per day"},
    "fields": ["close", "quote_volume"], "expected_horizon": "1d",
    "semantic_key": "liquidity_cost_market_coupling|-|persistence|premium|rank",
    "search_mode": "explore", "MECHANISM_CARD": MECHANISM_CARD,
    "invalidation": "Reject fixed implementation if investment gates fail; valid conditional contrast can support or contradict only the registered relative prediction, not the entire risk mechanism",
}


def measurement_components(data_ctx):
    p = SETTING["params"]
    close = data_ctx["close"].astype(float)
    quote = data_ctx["quote_volume"].reindex_like(close).astype(float)
    eligible = data_ctx["__eligible__"].reindex_like(close).fillna(False).astype(bool)
    # A newly entering member's first return is omitted from market aggregation.
    prior = close.shift(1)
    good = (eligible & eligible.shift(1, fill_value=False)
            & np.isfinite(close) & np.isfinite(prior) & (close > 0) & (prior > 0))
    returns = (close / prior - 1).where(good)
    count = returns.notna().sum(axis=1).to_numpy()[:, None] - returns.notna().astype(int)
    total = returns.sum(axis=1, min_count=1).to_numpy()[:, None]
    other = (total - returns.fillna(0)) / count.where(count >= p["min_other_members"])
    cost = np.log((returns.abs() / quote).where(
        np.isfinite(quote) & (quote > 0) & returns.abs().gt(0)))
    cost = cost.where(np.isfinite(cost))
    paired = np.isfinite(cost) & np.isfinite(other)
    # Zeroed accumulators are sums over the paired mask, not imputed features.
    x, y = other.where(paired, 0.), cost.where(paired, 0.)
    window = p["window"]
    total_window = lambda value: value.rolling(window, min_periods=1).sum()
    n = total_window(paired.astype(float))
    sx, sy = total_window(x), total_window(y)
    denominator = total_window(x*x) - sx*sx/n.where(n > 0)
    numerator = total_window(x*y) - sx*sy/n.where(n > 0)
    supported = (n >= p["min_observations"]) & (denominator > p["denominator_floor"])
    score = (-numerator/denominator.where(supported)).where(eligible)
    control = (sy/n.where(supported)).where(eligible)
    return {"candidate": score, "control": control, "state": score.clip(lower=0.),
            "market": other.where(eligible), "n_observations": n.where(eligible)}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)["candidate"]
