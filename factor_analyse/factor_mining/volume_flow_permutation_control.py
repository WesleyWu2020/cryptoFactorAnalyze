"""Exact prefix permutation expectation, fixed tail and imbalance distribution."""
from copy import deepcopy
from factor_analyse.factor_mining import volume_flow_sequence_factor as main
TYPE='regular'
META=dict(main.META,factor_name='volume_flow_permutation_control',description='Conditional prefix-order permutation baseline')
SETTING=deepcopy(main.SETTING)
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Necessary sequence-order ablation; no separately selected alpha')
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD);SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN);DATA_PLAN=deepcopy(main.DATA_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
