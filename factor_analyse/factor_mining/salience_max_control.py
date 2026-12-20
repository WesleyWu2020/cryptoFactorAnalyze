"""Same-mask seven-day MAX lottery control; no separate alpha selection."""
from copy import deepcopy
from factor_analyse.factor_mining import salience_distortion_factor as main
TYPE='regular'
META=dict(main.META,factor_name='salience_max_control',description='Matched MAX7 control')
SETTING=deepcopy(main.SETTING)
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Necessary MAX lottery comparison, not independently selected alpha')
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['control']
