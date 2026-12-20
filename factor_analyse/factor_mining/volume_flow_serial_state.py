"""Native positive mean serial excess beyond fixed-tail permutation comparator."""
from copy import deepcopy
from factor_analyse.factor_mining import volume_flow_sequence_factor as main
TYPE='regular'
META=dict(main.META,factor_name='volume_flow_serial_state',description='Positive5daymean adjacent-product excess')
SETTING=deepcopy(main.SETTING);SETTING['preprocessing']='none'
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Native serial excess positive defines state, not an independent alpha')
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD);SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN);DATA_PLAN=deepcopy(main.DATA_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
