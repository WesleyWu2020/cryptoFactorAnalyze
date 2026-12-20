"""Persistent sell-versus-buy impact asymmetry, daily and strictly causal."""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPE = "regular"
META = {"factor_name": "asymmetric_flow_fragility_factor", "author": "local",
        "level": "daily", "category": "order_flow",
        "description": "Short persistent sell-side price-impact asymmetry relative to buy-side impact"}
SETTING = {"data_needed": ["close", "quote_volume", "taker_buy_quote_volume"],
           "universe": "historical_top50", "warmup_bars": 90,
           "preprocessing": "mad_rank", "factor_direction": -1,
           "params": {"window": 60, "smoothing": 20, "min_side_dates": 10,
                      "variance_floor": 1e-12}}

SEMANTIC_PLAN = {
    "event": {"id": "kyle_lambda", "statement": "Separate sell/buy aggressive-flow price-response slopes"},
    "context": {"id": "-", "statement": "Unconditional score; sell-pressure state only for registered evidence"},
    "qualities": [{"id": "persistence", "statement": "20-day mean of 60-day asymmetry"}],
    "direction": {"id": "premium", "statement": "Short sell-side fragility; fixed direction -1"},
    "output": {"id": "rank", "statement": "Daily MAD-rank of bounded raw asymmetry"},
    "fields": SETTING["data_needed"], "expected_horizon": "1d",
    "semantic_key": "kyle_lambda|-|persistence|premium|rank",
    "search_mode": "explore", "mechanism": "Persistent bid-side fragility may precede further selling losses",
    "invalidation": "Original fixed IS gates; local prediction only, no global family exclusion",
    "MECHANISM_CARD": {
        "mechanism_id": "directional_liquidity_supply_asymmetry",
        "proxy_id": "rolling60_two_sided_flow_slopes_relative_gap_mean20",
        "actors_and_constraint": "Hypothesized constrained liquidity suppliers; participant identities unobserved",
        "payoff_channel": "Persistent weak bid response may leave sell-exposed coins overvalued; not guaranteed compensation",
        "state_and_timing": "All inputs known at UTC day end; persistence hypothesized to survive next open",
        "observable_mapping": "Taker-volume imbalance is a trade-flow proxy, not order-book OFI, depth or liquidation data",
        "competing_explanation": "Symmetric volatility/liquidity or temporary inventory dislocation followed by reversal",
        "novel_prediction": "Relative sell-buy slope gap, unlike total impact, predicts underperformance, especially after net selling",
        "minimal_test": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence",
        "source_and_transfer": "Cont et al. arXiv:1011.6402 and Gerig arXiv:0804.3818 motivate impact; daily crypto prediction is an unverified extrapolation",
    },
}
ITER_NOTE = {
    "op_type": "add_factor",
    "hypothesis": "Old IS flow/recovery proxies were noisy or costly; persistent directional impact may distinguish fragility from two-sided volatility",
    "change": "60-day OLS return on positive and negative imbalance with intercept; normalized sell-buy slope gap, then 20-day mean",
    "expected": "Higher asymmetry predicts lower next-open returns; symmetric impact is the registered control; no sign/window search",
    "evidence_plan_ref": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence",
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    w, smooth, minimum = p["window"], p["smoothing"], p["min_side_dates"]
    close = data_ctx["close"].astype(float)
    amount = data_ctx["quote_volume"].astype(float)
    buy = data_ctx["taker_buy_quote_volume"].astype(float)
    valid = (close > 0) & (amount > 0) & (buy >= 0) & (buy <= amount)
    q = (2 * buy / amount.where(amount > 0) - 1).where(valid)
    ret = (close / close.shift(1) - 1).where(valid)
    q = q.where(np.isfinite(ret))
    positive, negative = q.clip(lower=0), q.clip(upper=0)
    rp, rn = positive.rolling(w, min_periods=w), negative.rolling(w, min_periods=w)
    vp, vn, cross = rp.var(), rn.var(), rp.cov(negative)
    cp, cn = rp.cov(ret), rn.cov(ret)
    determinant = vp * vn - cross * cross
    stable = (determinant > p["variance_floor"])
    stable &= (q > 0).rolling(w, min_periods=w).sum() >= minimum
    stable &= (q < 0).rolling(w, min_periods=w).sum() >= minimum
    buy_slope = ((cp * vn - cn * cross) / determinant.where(stable))
    sell_slope = ((cn * vp - cp * cross) / determinant.where(stable))
    scale = buy_slope.abs() + sell_slope.abs()
    gap = (sell_slope - buy_slope) / scale.where(scale > p["variance_floor"])
    return gap.rolling(smooth, min_periods=smooth).mean().where(valid)
