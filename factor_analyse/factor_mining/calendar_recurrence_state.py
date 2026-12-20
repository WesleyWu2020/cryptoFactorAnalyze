"""Matched state for the calendar recurrence experiment; not separately selected alpha."""
from copy import deepcopy
from factor_analyse.factor_mining import calendar_recurrence_factor as main
TYPE='regular'
META=dict(main.META,factor_name='calendar_recurrence_state',description='Calendar recurrence state')
SETTING=deepcopy(main.SETTING)
SETTING['preprocessing']='none'
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Necessary pre-registered state; no independent alpha selection')
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)
def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
