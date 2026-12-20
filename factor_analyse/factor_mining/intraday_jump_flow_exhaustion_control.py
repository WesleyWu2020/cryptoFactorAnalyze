"""Matched control for the preregistered residual-jump flow-response experiment."""
from copy import deepcopy
from factor_analyse.factor_mining import intraday_jump_flow_exhaustion_factor as main
TYPE = 'regular'
META = dict(main.META, factor_name='intraday_jump_flow_exhaustion_control', description='Matched control of jump flow exhaustion')
SETTING = deepcopy(main.SETTING)
ITER_NOTE = dict(main.ITER_NOTE, hypothesis='Necessary control, not a separately selected alpha')
SEMANTIC_PLAN = deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD = deepcopy(main.MECHANISM_CARD)
DATA_PLAN = deepcopy(main.DATA_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
