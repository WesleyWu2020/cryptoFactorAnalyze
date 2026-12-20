"""Native positive mean side-VWAP separation state."""
from copy import deepcopy
from factor_analyse.factor_mining import aggressor_price_pressure_factor as main
TYPE='regular'
META=dict(main.META,factor_name='aggressor_price_separation_state',description='Positive mean20 buy/sell log price separation')
SETTING=deepcopy(main.SETTING)
SETTING['preprocessing']='none'
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Native positive separation defines the registered state; no separate alpha claim')
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
