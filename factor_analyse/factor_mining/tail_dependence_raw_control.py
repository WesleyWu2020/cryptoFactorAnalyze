"""Raw finite10pct co-crash probability; necessary excess-adjustment ablation."""
from copy import deepcopy
from factor_analyse.factor_mining import tail_dependence_excess_factor as main
TYPE='regular'
META=dict(main.META,factor_name='tail_dependence_raw_control',description='Unadjusted finite lower-tail co-occurrence control')
SETTING=deepcopy(main.SETTING)
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Necessary raw lower-tail ablation, not independently selected alpha')
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN);MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
