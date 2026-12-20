"""Matched input/quality/smoothing control, without a jump threshold."""
from copy import deepcopy

from factor_analyse.factor_mining.intraday_upside_jump_lottery_factor import (
    DATA_PLAN as CANDIDATE_DATA_PLAN, SETTING as CANDIDATE_SETTING,
    SEMANTIC_PLAN as CANDIDATE_PLAN, _daily_components,
)

TYPE = "regular"
META = {"factor_name": "intraday_upside_semivariance_control", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "Diagnostic control: all positive 5m variance share, same20d smoothing"}
SETTING = deepcopy(CANDIDATE_SETTING)
DATA_PLAN = deepcopy(CANDIDATE_DATA_PLAN)
ITER_NOTE = {"op_type": "add_factor", "hypothesis": "Broad upside composition may explain apparent jump specificity",
             "change": "Replace threshold-positive bars with all positive bars; same quality and smoothing",
             "expected": "Diagnostic only, not a separately selected investment candidate",
             "evidence_plan_ref": "outputs/factor_mine_upside_jump_20261021/plan.json#evidence"}
SEMANTIC_PLAN = deepcopy(CANDIDATE_PLAN)
SEMANTIC_PLAN["MECHANISM_CARD"].update(
    proxy_id="closed_day_all_positive_semivariance_share_mean20",
    novel_prediction="Registered matched control for broad upside composition, no separate investment claim")


def calc_factor(data_ctx):
    daily = _daily_components(data_ctx)["control"]
    window = SETTING["params"]["smoothing"]
    return daily.rolling(window, min_periods=window).mean()
