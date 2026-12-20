"""Native positive historical skew state; diagnostic only."""
from copy import deepcopy
from factor_analyse.factor_mining.prospect_probability_wedge_factor import SETTING as BASE,measurement_components
TYPE='regular'
META={'factor_name':'prospect_probability_skew_state','author':'local','level':'daily',
      'category':'diagnostic','description':'Positive population-moment historical return skew on candidate support'}
SETTING=deepcopy(BASE);SETTING['preprocessing']='none'


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['state']
