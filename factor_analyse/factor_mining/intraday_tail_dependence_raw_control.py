"""Matched raw intrabar lower-tail co-occurrence, without Gaussian adjustment."""
from copy import deepcopy
from factor_analyse.factor_mining import intraday_tail_dependence_excess_factor as main
TYPE='regular'
META=dict(main.META,factor_name='intraday_tail_dependence_raw_control',description='Mean20 unadjusted finite intrabar lower-tail control')
SETTING=deepcopy(main.SETTING)
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Necessary raw-tail ablation, not independently selected alpha')
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD);SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN);DATA_PLAN=deepcopy(main.DATA_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
