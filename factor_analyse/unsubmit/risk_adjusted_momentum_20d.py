"""20-day return scaled by realized daily return volatility, measured at close."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEMANTIC_PLAN = {
    "event": {"id": "large_move", "statement": "20-day cumulative log return"},
    "context": None,
    "qualities": [{"id": "path_cleanliness", "statement": "scale return by realized daily volatility"}],
    "direction": {"id": "continuation", "statement": "higher risk-adjusted momentum predicts higher returns"},
    "output": {"id": "rank", "statement": "daily cross-sectional rank"},
    "mechanism": "Gradual persistent price discovery may continue, while scaling by realized volatility reduces the weight of noisy large moves.",
    "fields": ["close"], "expected_horizon": "1d",
    "invalidation": "The fixed proxy fails the stated IS predictive, trading or redundancy gates; this does not establish the cause of returns.",
    "search_mode": "explore", "semantic_key": "large_move|-|path_cleanliness|continuation|rank",
}
MECHANISM_CARD = {
    "mechanism_id": "risk_adjusted_price_momentum", "proxy_id": "log_return_20d_over_daily_log_return_std_20d",
    "actors_and_constraint": "Trend followers and slow information incorporation are conjectures; positions and investor identities are unobserved.",
    "payoff_channel": "Delayed price adjustment can leave continuation after costs; fast arbitrage and reversals compete.",
    "state_and_timing": "The 20 completed daily closes through t are known after close; execution is at t+1 open.",
    "observable_mapping": "Close prices directly measure returns; volatility is a noisy proxy for trend quality, not fundamental information.",
    "competing_explanation": "High normalized returns can reflect temporary overreaction, predicting reversal rather than continuation.",
    "novel_prediction": "Standard-deviation scaling alters rankings relative to raw momentum and existing high-low range efficiency.",
    "minimal_test": "Batch risk_momentum_20261102: one candidate, positive direction, daily rebalance, five groups, IS 2024-2025; full 20 returns required; daily cross-section >=20 for correlation, report coverage; one formal IS and one label look; cached existing factors are redundancy controls; OOS only after all IS gates pass.",
    "source_and_transfer": "Economic mechanism is a prior hypothesis; local implementation and predictive transfer are unproven.",
}
ITER_NOTE = {
    "op_type": "add_factor", "factor_family": "momentum",
    "hypothesis": "Risk-normalized persistent price advances reflect slower adjustment and predict stronger subsequent relative returns.",
    "change": "20-day log close return divided by sample standard deviation of 20 daily log returns.",
    "expected": "Positive cross-sectional RankIC and cost-adjusted spread; overreaction or correlated existing efficiency signals may invalidate the candidate.",
}
TYPE = "regular"
META = {"factor_name": "risk_adjusted_momentum_20d", "author": "local", "level": "daily", "category": "momentum", "description": "20-day log return divided by realized daily log-return volatility"}
SETTING = {"data_needed": ["close"], "universe": "historical_top50", "warmup_bars": 21, "preprocessing": "mad_rank", "params": {"window": 20}, "factor_direction": 1}

def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    window = SETTING["params"]["window"]
    close = data_ctx["close"].astype("float64")
    log_close = np.log(close.where(close > 0))
    returns = log_close.diff()
    volatility = returns.rolling(window, min_periods=window).std(ddof=1)
    return (log_close - log_close.shift(window)).div(volatility.where(volatility > 0))
