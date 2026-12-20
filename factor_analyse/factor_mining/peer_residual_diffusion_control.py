"""Matched own relative-price reversal; necessary diagnostic comparison."""
from copy import deepcopy
from factor_analyse.factor_mining import peer_residual_diffusion_factor as main
TYPE='regular'
META=dict(main.META,factor_name='peer_residual_diffusion_control',description='Matched negative own5day LOO residual momentum')
SETTING=deepcopy(main.SETTING)
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Necessary own-reversal control, no selected independent alpha')
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)
def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
