"""Matched relative momentum control; no independently selected alpha."""
from copy import deepcopy
from factor_analyse.factor_mining import funding_price_conflict_factor as main
TYPE = 'regular'
META = dict(main.META,factor_name='funding_price_conflict_control',description='Matched5d relative momentum control')
SETTING = deepcopy(main.SETTING)
ITER_NOTE = dict(main.ITER_NOTE,hypothesis='Necessary ordinary relative momentum comparison')
SEMANTIC_PLAN = deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD = deepcopy(main.MECHANISM_CARD)
def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
