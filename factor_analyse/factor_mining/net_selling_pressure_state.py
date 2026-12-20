"""Predeclared mechanism state; positive means trailing net aggressive selling."""
import pandas as pd

TYPE = "regular"
META = {"factor_name": "net_selling_pressure_state", "author": "local", "level": "daily",
        "category": "order_flow", "description": "Diagnostic signed 20-day net selling state"}
SETTING = {"data_needed": ["quote_volume", "taker_buy_quote_volume"],
           "universe": "historical_top50", "warmup_bars": 20,
           "preprocessing": "none", "factor_direction": 1, "params": {"window": 20}}
SEMANTIC_PLAN = {"event": {"id": "taker_imbalance", "statement": "Negative net taker buying"},
    "context": {"id": "-", "statement": "No condition"},
    "qualities": [{"id": "persistence", "statement": "20-day mean"}],
    "direction": {"id": "reversal", "statement": "State only, not a return forecast"},
    "output": {"id": "bounded_score", "statement": "Signed raw state, no cross-sectional rank"},
    "semantic_key": "taker_imbalance|-|persistence|reversal|bounded_score",
    "MECHANISM_CARD": {"mechanism_id": "directional_liquidity_supply_asymmetry",
        "proxy_id": "negative_mean20_taker_imbalance", "role": "mechanism_state_only",
        "minimal_test": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence"}}
ITER_NOTE = {"op_type": "add_factor", "hypothesis": "Fragility should matter more under own-coin sell pressure",
             "change": "Negative mean20 of signed taker imbalance; zero separates selling and buying",
             "expected": "Positive identifies selling state; no independent alpha claim",
             "evidence_plan_ref": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence"}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    amount, buy = (data_ctx[k].astype(float) for k in SETTING["data_needed"])
    valid = (amount > 0) & (buy >= 0) & (buy <= amount)
    q = (2 * buy / amount.where(amount > 0) - 1).where(valid)
    return -q.rolling(SETTING["params"]["window"], min_periods=SETTING["params"]["window"]).mean().where(valid)
