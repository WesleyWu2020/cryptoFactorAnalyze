"""Matched state for the preregistered residual-jump flow-response experiment."""
from copy import deepcopy
from factor_analyse.factor_mining import intraday_jump_flow_exhaustion_factor as main
TYPE = 'regular'
META = dict(main.META, factor_name='intraday_jump_flow_exhaustion_state', description='Matched state of jump flow exhaustion')
SETTING = deepcopy(main.SETTING)
# The mechanism engine tests state>0: preserve native zero/positive meaning.
SETTING["preprocessing"] = "none"
ITER_NOTE = dict(main.ITER_NOTE, hypothesis='Necessary state, not a separately selected alpha')
SEMANTIC_PLAN = deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD = deepcopy(main.MECHANISM_CARD)
DATA_PLAN = deepcopy(main.DATA_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
