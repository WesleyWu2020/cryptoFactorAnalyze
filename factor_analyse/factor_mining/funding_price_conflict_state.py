"""Native opposition magnitude; zero non-events remain zero."""
from copy import deepcopy
from factor_analyse.factor_mining import funding_price_conflict_factor as main
TYPE = 'regular'
META = dict(main.META,factor_name='funding_price_conflict_state',description='Native funding-price opposition state')
SETTING = deepcopy(main.SETTING)
SETTING['preprocessing'] = 'none'
ITER_NOTE = dict(main.ITER_NOTE,hypothesis='Opposed funding and relative price signs define registered state')
SEMANTIC_PLAN = deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD = deepcopy(main.MECHANISM_CARD)
def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
