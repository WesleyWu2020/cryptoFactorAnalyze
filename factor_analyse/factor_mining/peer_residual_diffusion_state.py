"""Native target/peer opposed-sign state, no rank transformation."""
from copy import deepcopy
from factor_analyse.factor_mining import peer_residual_diffusion_factor as main
TYPE='regular'
META=dict(main.META,factor_name='peer_residual_diffusion_state',description='Native opposed peer and own momentum magnitude')
SETTING=deepcopy(main.SETTING)
SETTING['preprocessing']='none'
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Opposing peer and own price signs define conditional diagnostic')
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)
def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
