"""Persistent positive jump-like variation: a lottery-demand proxy, not observed news."""
import numpy as np

from factor_analyse.factor_mining._intraday_sequence import FIELDS, panels

TYPE = "regular"
META = {"factor_name": "intraday_upside_jump_lottery_factor", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "20d positive 5m jump-like variance share; short concentrated upside lottery exposure"}
SETTING = {"data_needed": FIELDS, "data_frequency": "5m", "context_eligible": True,
           "intraday_window_minutes": 1440, "universe": "historical_top50",
           "warmup_bars": 20, "preprocessing": "mad_rank", "factor_direction": -1,
           "params": {"smoothing": 20, "jump_sigma": 3., "bars_per_day": 288,
                      "epsilon": 1e-12, "vwap_tolerance": 1e-6}}
ITER_NOTE = {
    "op_type": "add_factor",
    "hypothesis": "Prior IS semivariance/volatility structure did not isolate sparse upside jumps; lottery demand may overprice concentrated positive moves while information arrival predicts continuation",
    "change": "New 5m positive squared-return share above 3 times a bipower-based bar scale, averaged over 20 complete days; no flow-impact inputs in the score",
    "expected": "Higher persistent upside jump share predicts lower next-open returns, beyond broad positive semivariance; direction -1 fixed before labels",
    "evidence_plan_ref": "outputs/factor_mine_upside_jump_20261021/plan.json#evidence",
}
MECHANISM_CARD = {
    "mechanism_id": "lottery_demand_extreme_upside_overpricing",
    "proxy_id": "closed_day_positive_3sigma_bipower_jump_share_mean20",
    "actors_and_constraint": "Lottery-seeking speculators may pay for salient upside; identity, attention and holdings are not observed",
    "payoff_channel": "Overpricing unwinds after salient bursts; limits to arbitrage may delay correction beyond next open",
    "state_and_timing": "Persistent 20-day composition; stronger contrast predicted when own daily quote activity exceeds its lagged 60-day baseline",
    "observable_mapping": "Positive 5m returns above 3*sqrt(BV/288), squared contribution/RV; proxy for jump-like upside, not a formal jump test, news, or liquidation observation",
    "competing_explanation": "Sparse large positive moves reveal durable information and continue; alternatively ordinary upside semivariance alone explains returns",
    "novel_prediction": "Within the preregistered attention proxy state, candidate's negative rank-return slope is stronger than all-positive-bar semivariance control",
    "minimal_test": ITER_NOTE["evidence_plan_ref"],
    "source_and_transfer": "Bali-Cakici-Whitelaw NBER w14804 motivates lottery overpricing; Bollerslev Semi_JFEC_2022 motivates signed high-frequency variation; equities evidence, not demonstrated crypto daily alpha",
}
SEMANTIC_PLAN = {
    "event": {"id": "tail_asymmetry", "statement": "Sparse positive jump-like contribution within realized variation"},
    "context": None,
    "qualities": [{"id": "persistence", "statement": "20 complete calendar days"}],
    "direction": {"id": "reversal", "statement": "Lottery overpricing correction, negative raw score direction"},
    "output": {"id": "rank", "statement": "Daily MAD rank"},
    "fields": FIELDS, "expected_horizon": "1d", "MECHANISM_CARD": MECHANISM_CARD,
}
DATA_PLAN = {
    "input_mode": "raw_5m_to_daily", "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "outputs/factor_mine_upside_jump_20261021/plan.json#snapshot",
    "source_bar_frequency": "5m", "output_frequency": "daily",
    "bar_scope_utc": "D 00:00..23:55, 288 closed bars; first return close/open, later close/previous close within D",
    "signal_available_at": "after D 23:59:59.999 UTC", "execution": "D+1 open, rb1; only registered cost branch may use rb3/5",
    "window_units": {"bipower": "287 within-day adjacent bar pairs", "smoothing": "20 calendar days"},
    "quality_policy": "Reuse _intraday_sequence.panels: exact grid, coherent OHLC, valid positive activity, taker/VWAP, PIT context; invalid/flat coin-days NaN; no imputation; no-jump valid days are zero",
    "aggregation_version": "positive_bipower_3sigma_share_v1",
}


def _daily_components(data_ctx):
    p = SETTING["params"]
    result = None
    for day, arrays, good, result in panels(data_ctx, p):
        if arrays is None:
            continue
        r = arrays["r"]
        squared = r * r
        rv = squared.sum(axis=0)
        n = p["bars_per_day"]
        bv = np.pi / 2 * n / (n - 1) * (np.abs(r[1:]) * np.abs(r[:-1])).sum(axis=0)
        threshold = p["jump_sigma"] * np.sqrt(bv / n)
        supported = good & np.isfinite(rv) & (rv > p["epsilon"] ** 2)
        denominator = np.where(supported, rv, np.nan)
        upside_jump = np.where(r > threshold, squared, 0.).sum(axis=0) / denominator
        upside_all = np.where(r > 0, squared, 0.).sum(axis=0) / denominator
        result["candidate"].loc[day] = upside_jump
        result["control"].loc[day] = upside_all
        result["state"].loc[day] = np.where(supported, arrays["quote_volume"].sum(axis=0), np.nan)
    if result is None:
        raise ValueError("nonempty five-minute context required")
    return result


def calc_factor(data_ctx):
    daily = _daily_components(data_ctx)["candidate"]
    window = SETTING["params"]["smoothing"]
    return daily.rolling(window, min_periods=window).mean()
