"""Native positive20calendar-day intrabar tail-excess state; zero stays zero."""
from copy import deepcopy
from factor_analyse.factor_mining import intraday_tail_dependence_excess_factor as main
TYPE='regular'
META=dict(main.META,factor_name='intraday_tail_dependence_state',description='Native positive mean20 intrabar tail excess')
SETTING=deepcopy(main.SETTING);SETTING['preprocessing']='none'
ITER_NOTE=dict(main.ITER_NOTE,hypothesis='Native positive intrabar tail-excess state, not independently selected alpha')
MECHANISM_CARD=deepcopy(main.MECHANISM_CARD);SEMANTIC_PLAN=deepcopy(main.SEMANTIC_PLAN);DATA_PLAN=deepcopy(main.DATA_PLAN)

def calc_factor(data_ctx):
    return main.measurement_components(data_ctx)['state']
