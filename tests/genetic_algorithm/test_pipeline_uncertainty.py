import numpy as np
import pandas as pd
import pytest
from factor_common.labels import label_dates
from Genetic_Algorithm.pressure_diagnostic import diagnose
from scripts.check_ga_pressure_support import diagnostic_contract
from scripts.calibrate_ga_pressure_temporal import world
from scripts.stress_ga_pressure_inference import build_world
from scripts.diagnose_ga_pipeline_uncertainty import (conditioned_inputs,history_hash,
    PREFIX_END,variance_components,null_thresholds,benchmark_inputs)


@pytest.mark.parametrize('scenario',['weak_effect','null_response_common_shock'])
def test_shared_history_mature_labels_and_first_fit_fixed_but_later_fit_changes(scenario):
    a,b=conditioned_inputs(1030001,0),conditioned_inputs(1030001,1)
    assert history_hash(a)==history_hash(b)
    pa,ya,oa=build_world(a,scenario);pb,yb,ob=build_world(b,scenario)
    for name in pa:pd.testing.assert_frame_equal(pa[name].loc[:PREFIX_END],pb[name].loc[:PREFIX_END],check_exact=True)
    pd.testing.assert_frame_equal(oa.loc[:'2024-10-01'],ob.loc[:'2024-10-01'],check_exact=True)
    _,exits=label_dates(ya.index,3)
    pd.testing.assert_frame_equal(ya.loc[exits<=pd.Timestamp('2024-10-01')],yb.loc[exits<=pd.Timestamp('2024-10-01')],check_exact=True)
    assert (np.abs(ya-yb).to_numpy()>1e-5).any()
    ra=diagnose(pa,ya,diagnostic_contract());rb=diagnose(pb,yb,diagnostic_contract())
    assert ra['folds'][0]['fit']==rb['folds'][0]['fit']
    assert ra['folds'][3]['fit']!=rb['folds'][3]['fit']
    assert all(pd.Timestamp(f['max_train_exit'])<pd.Timestamp(f['prediction_start']) for f in ra['folds']+rb['folds'])


def test_different_histories_and_reproducible_branches():
    a=conditioned_inputs(1030001,0);b=conditioned_inputs(1030001,0);c=conditioned_inputs(1030002,0)
    assert history_hash(a)!=history_hash(c)
    for x,y in zip(a[2:],b[2:]):np.testing.assert_array_equal(x,y)


def test_known_null_replays_original_price_null_exactly():
    panels,target,_=benchmark_inputs(1030002,'matched_null');other,y=world(1030002,False)
    for name in panels:pd.testing.assert_frame_equal(panels[name],other[name],check_exact=True)
    pd.testing.assert_frame_equal(target,y,check_exact=True)


def test_nested_variance_on_random_intercept_and_future_noise():
    rng=np.random.default_rng(1030001)
    x=2*rng.normal(size=(2048,1,1))+3*rng.normal(size=(2048,16,1))
    r=variance_components(x)[0]
    assert r['between_history_variance_unclipped']==pytest.approx(4,rel=.15)
    assert r['within_future_variance']==pytest.approx(9,rel=.05)
    assert r['estimated_total_variance']==pytest.approx(13,rel=.1)
    assert r['independent_history_units']==2048


def test_negative_between_component_is_retained_not_clipped():
    x=np.tile(np.arange(8,dtype=float)-3.5,(24,1))[:,:,None]
    r=variance_components(x)[0]
    assert r['between_history_variance_unclipped']<0 and r['history_fraction'] is None
    assert r['status']=='INCONCLUSIVE_MONTE_CARLO_COMPONENT'


@pytest.mark.parametrize('x',[np.zeros((1,8,1)),np.zeros((24,1,1)),np.full((24,8,1),np.nan)])
def test_invalid_variance_inputs_not_silently_filtered(x):
    with pytest.raises(ValueError):variance_components(x)


def test_order_calibration_has_correct_finite_rank_bound():
    values=np.arange(513,dtype=float)
    exceed=0
    for held in range(513):
        reference=np.tile(np.delete(values,held)[:,None],(1,3))
        r=null_thresholds(reference)
        exceed+=values[held]>r['thresholds'][0]
    assert exceed==8 and r['order_one_based']==505
    assert r['family_union_bound']==pytest.approx(24/513)
    assert r['family_union_bound']<=.05


def test_order_ties_zero_floor_and_nonfinite_rejection():
    r=null_thresholds(np.zeros((512,3)))
    assert r['thresholds']==[0,0,0] and not (np.array([0,0,0])>r['thresholds']).any()
    assert null_thresholds(-np.ones((512,3)))['thresholds']==[0,0,0]
    for values in (np.zeros((511,3)),np.full((512,3),np.nan)):
        with pytest.raises(ValueError):null_thresholds(values)
