"""Native nonzero distortion state, no rank transformation of zero masks."""
from copy import deepcopy
from factor_analyse.factor_mining import salience_distortion_factor as main
TYPE='regular'
META=dict(main.META,factor_name='salience_active_state',description='Native absolute ST state')
SETTING=deepcopy(main.SETTING)
SETTING['preprocessing']='none'
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Native abs(ST)>0 defines supported contrast, no independent alpha claim')
SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN)
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
