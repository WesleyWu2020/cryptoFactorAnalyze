"""Positive jump-like variation after a causal leave-self-out market projection.

This is a residual-based proxy, not an identified firm-specific news or jump test.
"""
from collections import deque

import numpy as np

from factor_analyse.factor_mining._intraday_sequence import FIELDS, panels

TYPE = "regular"
META = {"factor_name": "intraday_idiosyncratic_upside_jump_factor", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "20d positive residual jump-like variance share after lagged market beta"}
SETTING = {"data_needed": FIELDS.copy(), "data_frequency": "5m", "context_eligible": True,
           "intraday_window_minutes": 1440, "universe": "historical_top50",
           "warmup_bars": 40, "preprocessing": "mad_rank", "factor_direction": -1,
           "params": {"smoothing": 20, "beta_days": 20, "min_other_members": 20,
                      "jump_sigma": 3., "bars_per_day": 288,
                      "epsilon": 1e-12, "vwap_tolerance": 1e-6}}
ITER_NOTE = {
    "op_type": "add_factor",
    "hypothesis": "Total upside jump share failed IS; common market jumps may obscure asset-specific lottery overpricing, whereas private information predicts continuation",
    "change": "Remove lagged20d OLS beta times concurrent leave-self-out PIT market return before computing the same3sigma bipower positive jump share and20d average",
    "expected": "Higher residual positive jump share predicts lower next-open returns, with stronger negative slope than frozen total-jump control in own high-activity state; fixed direction -1",
    "evidence_plan_ref": "outputs/factor_mine_idiosyncratic_jump_20261021/plan.json#evidence",
}
MECHANISM_CARD = {
    "mechanism_id": "lottery_demand_extreme_upside_overpricing",
    "proxy_id": "lagged20_beta_loo_market_residual_positive_3sigma_jump_share_mean20",
    "actors_and_constraint": "Speculators may overpay for salient coin-specific upside; attention, investor identity and news are unavailable",
    "payoff_channel": "Coin-specific excess optimism may unwind after next open; limited arbitrage is a hypothesis, not observed inventory",
    "state_and_timing": "20d residual composition; beta fit uses strictly previous20 complete days; full D known after UTC close for D+1 open",
    "observable_mapping": "PIT contemporaneous equal-weight market excludes self, >=20 other complete valid coins; ri-beta*m is only market-projection residual, not fully idiosyncratic economic information",
    "competing_explanation": "Asset-specific bursts reveal persistent positive information, or observed variation is generic volatility rather than lottery demand",
    "novel_prediction": "Residual-jump negative association exceeds total-jump control in the registered own-activity state; existing lead-lag gaps instead measure delayed response and do not measure residual jump composition",
    "minimal_test": ITER_NOTE["evidence_plan_ref"],
    "source_and_transfer": "arXiv2110.09429 documents crypto high-frequency jump patterns; arXiv2506.21100 motivates separating common and idiosyncratic exposure; neither proves this next-open short-side premium. Lottery hypothesis inherited from NBERw14804 equities evidence",
}
SEMANTIC_PLAN = {
    "event": {"id": "tail_asymmetry", "statement": "Positive jump-like residual variation"},
    "context": None,
    "qualities": [{"id": "persistence", "statement": "20 complete calendar days, causal20d beta"}],
    "direction": {"id": "reversal", "statement": "Coin-specific lottery overpricing reversal"},
    "output": {"id": "rank", "statement": "Daily MAD rank"},
    "fields": FIELDS.copy(), "expected_horizon": "1d", "MECHANISM_CARD": MECHANISM_CARD,
}
DATA_PLAN = {
    "input_mode": "raw_5m_to_daily", "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "outputs/factor_mine_idiosyncratic_jump_20261021/plan.json#snapshot",
    "source_bar_frequency": "5m", "output_frequency": "daily",
    "bar_scope_utc": "D 00:00..23:55 exactly288 closed bars; first return close/open, later close/previous close within D",
    "signal_available_at": "After D 23:59:59.999UTC", "execution": "D+1 open; rb1",
    "window_units": {"beta": "previous20 calendar days pooled5m pairs", "smoothing": "20 calendar days"},
    "quality_policy": "Reuse panels exact grid, all8fields OHLC/activity/taker/VWAP and PIT; benchmark uses only complete valid daily coins; >=20 others; all20prior days required for own beta; no fill; flat residual NaN and valid no-jump0",
    "aggregation_version": "lagged_loo_market_residual_bipower_positive_share_v1",
}


def _jump_share(r, good, params):
    squared = r * r
    rv = squared.sum(axis=0)
    n = params["bars_per_day"]
    bv = np.pi / 2 * n / (n - 1) * (np.abs(r[1:]) * np.abs(r[:-1])).sum(axis=0)
    threshold = params["jump_sigma"] * np.sqrt(bv / n)
    supported = good & np.isfinite(rv) & (rv > params["epsilon"] ** 2)
    return np.where(r > threshold, squared, 0.).sum(axis=0) / np.where(supported, rv, np.nan)


def measurement_components(data_ctx):
    p = SETTING["params"]
    history = deque(maxlen=p["beta_days"])
    result = None
    for day, a, good, result in panels(data_ctx, p):
        if a is None:
            history.append(None)
            continue
        r = a["r"]
        count = good.sum() - good.astype(int)
        total = np.where(good[None, :], r, 0.).sum(axis=1, keepdims=True)
        market = (total - np.where(good[None, :], r, 0.)) / np.maximum(count, 1)[None, :]
        paired = good & (count >= p["min_other_members"])
        beta = np.full(r.shape[1], np.nan)
        if len(history) == p["beta_days"] and all(h is not None for h in history):
            # Only previous calendar days enter this fit. Sum sufficient statistics
            # rather than repeatedly concatenating all20 days of raw bar arrays.
            stats = np.stack(history)
            complete = np.isfinite(stats).all(axis=(0, 1))
            totals = np.sum(stats, axis=0)
            n, sx, sy, sxx, sxy = totals
            with np.errstate(divide="ignore", invalid="ignore"):
                var = sxx / n - (sx / n) ** 2
                cov = sxy / n - sx * sy / n ** 2
                beta = np.where(complete & (var > p["epsilon"] ** 2), cov / var, np.nan)
        residual = r - market * beta[None, :]
        result["candidate"].loc[day] = _jump_share(residual, paired, p)
        result["control"].loc[day] = _jump_share(r, good, p)
        result["state"].loc[day] = np.where(paired, beta, np.nan)
        stats = np.array([np.full(r.shape[1], p["bars_per_day"]), market.sum(axis=0),
                          r.sum(axis=0), (market * market).sum(axis=0), (market * r).sum(axis=0)])
        history.append(np.where(paired[None, :], stats, np.nan))
    if result is None:
        raise ValueError("nonempty five-minute context required")
    return result


def calc_factor(data_ctx):
    daily = measurement_components(data_ctx)["candidate"]
    window = SETTING["params"]["smoothing"]
    return daily.rolling(window, min_periods=window).mean()
