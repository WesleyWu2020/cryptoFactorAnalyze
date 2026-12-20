"""Matched ordinary log-Amihud level; a diagnostic control, not selected alpha."""
from copy import deepcopy
from factor_analyse.factor_mining import liquidity_cost_exposure_factor as main

TYPE = "regular"
META = dict(main.META, factor_name="liquidity_cost_exposure_control",
            description="Matched60day mean log-Amihud level control")
SETTING = deepcopy(main.SETTING)
ITER_NOTE = dict(main.ITER_NOTE, hypothesis="Necessary ordinary illiquidity level control; no independently selected return hypothesis")
SEMANTIC_PLAN = deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD = deepcopy(main.MECHANISM_CARD)


def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)["control"]
