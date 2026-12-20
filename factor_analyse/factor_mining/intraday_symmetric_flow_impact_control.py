"""Same-bar symmetric impact control for the registered intraday asymmetry study."""
from copy import deepcopy

from factor_analyse.factor_mining.intraday_asymmetric_flow_fragility_factor import (
    DATA_PLAN as PARENT_DATA, SEMANTIC_PLAN as PARENT_PLAN,
    SETTING as PARENT_SETTING, _daily_impacts,
)

TYPE = "regular"
META = {"factor_name": "intraday_symmetric_flow_impact_control", "author": "local", "level": "daily",
        "category": "order_flow", "description": "Diagnostic symmetric intraday flow slope, same quality and 20-day smoothing"}
SETTING = deepcopy(PARENT_SETTING)
DATA_PLAN = deepcopy(PARENT_DATA)
SEMANTIC_PLAN = deepcopy(PARENT_PLAN)
SEMANTIC_PLAN["MECHANISM_CARD"].update(proxy_id="closed_day_5m_symmetric_flow_slope_mean20", role="diagnostic_control_only")
ITER_NOTE = {"op_type": "add_factor", "hypothesis": "Asymmetry must differ from symmetric impact",
             "change": "Same bars/quality/smoothing; replace directional gap by one signed-flow slope",
             "expected": "Diagnostic control only; no independent alpha acceptance claim",
             "evidence_plan_ref": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence"}


def calc_factor(data_ctx):
    _, symmetric = _daily_impacts(data_ctx)
    window = SETTING["params"]["smoothing"]
    return symmetric.rolling(window, min_periods=window).mean()
