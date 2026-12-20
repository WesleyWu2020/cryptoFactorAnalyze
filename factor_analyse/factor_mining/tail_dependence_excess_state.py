"""Native positive excess over Gaussian rank tail dependence; zero stays zero."""
from copy import deepcopy
from factor_analyse.factor_mining import tail_dependence_excess_factor as main
TYPE='regular'
META=dict(main.META,factor_name='tail_dependence_excess_state',description='Positive empirical-minus-Gaussian tail dependence state')
SETTING=deepcopy(main.SETTING);SETTING['preprocessing']='none'
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Native positive tail-excess measurement state, not separately selected alpha')
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN);MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
