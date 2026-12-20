"""Own-coin activity expansion state; raw sign is preserved for mechanism contrast."""
from copy import deepcopy

import numpy as np

from factor_analyse.factor_mining.intraday_upside_jump_lottery_factor import (
    DATA_PLAN as CANDIDATE_DATA_PLAN, SETTING as CANDIDATE_SETTING,
    SEMANTIC_PLAN as CANDIDATE_PLAN, _daily_components,
)

TYPE = "regular"
META = {"factor_name": "intraday_jump_attention_state", "author": "local",
        "level": "daily", "category": "activity",
        "description": "Diagnostic state: log own daily quote activity over prior60d mean"}
SETTING = deepcopy(CANDIDATE_SETTING)
SETTING.update(warmup_bars=61, preprocessing="none", factor_direction=1)
SETTING["params"]["baseline"] = 60
DATA_PLAN = deepcopy(CANDIDATE_DATA_PLAN)
DATA_PLAN["window_units"] = {"baseline": "60 prior calendar days, excludes current day"}
ITER_NOTE = {"op_type": "add_factor", "hypothesis": "Salient upside pricing may be stronger during own-coin activity expansion",
             "change": "Daily log quote volume versus strictly lagged60d mean; state>0 only for diagnostic contrast",
             "expected": "Not an investment candidate and never masks original acceptance sample",
             "evidence_plan_ref": "outputs/factor_mine_upside_jump_20261021/plan.json#evidence"}
SEMANTIC_PLAN = deepcopy(CANDIDATE_PLAN)
SEMANTIC_PLAN["MECHANISM_CARD"].update(
    proxy_id="log_own_quote_volume_over_prior60d_mean",
    novel_prediction="Registered state>0 for jump versus semivariance contrast; not observed external attention")


def calc_factor(data_ctx):
    amount = _daily_components(data_ctx)["state"]
    window = SETTING["params"]["baseline"]
    baseline = amount.shift(1).rolling(window, min_periods=window).mean()
    return np.log(amount / baseline.where(baseline > 0))
