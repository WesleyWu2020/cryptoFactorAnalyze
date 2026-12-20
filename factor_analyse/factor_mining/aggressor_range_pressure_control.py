"""Same-mask ordinary range-weighted signed flow, necessary diagnostic control."""
from copy import deepcopy
from factor_analyse.factor_mining import aggressor_price_pressure_factor as main
TYPE='regular'
META=dict(main.META,factor_name='aggressor_range_pressure_control',description='Mean20 flow times log high/low control')
SETTING=deepcopy(main.SETTING)
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Necessary amplitude-weighted flow comparator; no independent alpha selection')
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
