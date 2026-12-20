"""Native positive cost exposure state for the registered conditional contrast."""
from copy import deepcopy
from factor_analyse.factor_mining import liquidity_cost_exposure_factor as main

TYPE = "regular"
META = dict(main.META, factor_name="liquidity_cost_exposure_state",
            description="Positive own-cost/down-market exposure state")
SETTING = deepcopy(main.SETTING)
SETTING["preprocessing"] = "none"
ITER_NOTE = dict(main.ITER_NOTE, hypothesis="Native positive exposure defines the state; no separate alpha selection")
SEMANTIC_PLAN = deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD = deepcopy(main.MECHANISM_CARD)


def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)["state"]
