"""Matched historical MAX; necessary diagnostic control, no alpha admission."""
from copy import deepcopy
from factor_analyse.factor_mining.prospect_probability_wedge_factor import SETTING as BASE,measurement_components
TYPE='regular'
META={'factor_name':'prospect_probability_max_control','author':'local','level':'daily',
      'category':'diagnostic','description':'MAX60 on exact probability-wedge support'}
SETTING=deepcopy(BASE)


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['control']
