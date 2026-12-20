"""Registered diagnostic control: total return/flow slope, not a new accepted alpha."""
import pandas as pd

TYPE = "regular"
META = {"factor_name": "symmetric_flow_impact_control", "author": "local", "level": "daily",
        "category": "order_flow", "description": "Diagnostic symmetric flow-impact slope"}
SETTING = {"data_needed": ["close", "quote_volume", "taker_buy_quote_volume"],
           "universe": "historical_top50", "warmup_bars": 90,
           "preprocessing": "mad_rank", "factor_direction": -1,
           "params": {"window": 60, "smoothing": 20, "variance_floor": 1e-12}}
SEMANTIC_PLAN = {
    "event": {"id": "kyle_lambda", "statement": "Symmetric aggressive-flow price slope"},
    "context": {"id": "-", "statement": "No condition"},
    "qualities": [{"id": "persistence", "statement": "20-day smoothing"}],
    "direction": {"id": "premium", "statement": "Fragility control"},
    "output": {"id": "rank", "statement": "MAD-rank"},
    "semantic_key": "kyle_lambda|-|persistence|premium|rank", "search_mode": "explore",
    "MECHANISM_CARD": {"mechanism_id": "directional_liquidity_supply_asymmetry",
        "proxy_id": "rolling60_symmetric_flow_slope_mean20", "role": "diagnostic_control_only",
        "minimal_test": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence"},
}
ITER_NOTE = {"op_type": "add_factor", "hypothesis": "Asymmetry must add to symmetric impact",
             "change": "Same 60/20 windows, one flow slope with intercept",
             "expected": "Diagnostic control; no independent acceptance claim",
             "evidence_plan_ref": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence"}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close, amount, buy = (data_ctx[k].astype(float) for k in SETTING["data_needed"])
    valid = (close > 0) & (amount > 0) & (buy >= 0) & (buy <= amount)
    q = (2 * buy / amount.where(amount > 0) - 1).where(valid)
    ret = (close / close.shift(1) - 1).where(valid)
    q = q.where(ret.notna())
    variance = q.rolling(p["window"], min_periods=p["window"]).var()
    slope = q.rolling(p["window"], min_periods=p["window"]).cov(ret) / variance.where(variance > p["variance_floor"])
    return slope.rolling(p["smoothing"], min_periods=p["smoothing"]).mean().where(valid)
