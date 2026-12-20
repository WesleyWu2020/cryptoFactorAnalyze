import numpy as np
import pandas as pd
import pytest
from Genetic_Algorithm.pressure_diagnostic import diagnose
from Genetic_Algorithm.pressure_inference_guard import guarded_interval
from factor_common.labels import label_dates
from scripts.calibrate_ga_pressure_temporal import world,sequences
from scripts.check_ga_pressure_support import diagnostic_contract
from scripts.stress_ga_pressure_inference import draws,build_world,stress_world


def test_base_extension_replays_original_world_exactly():
    panels,target,_=stress_world(990001,'baseline_reference')
    expected,y=world(990001,True)
    for name in panels:pd.testing.assert_frame_equal(panels[name],expected[name],check_exact=True)
    pd.testing.assert_frame_equal(target,y,check_exact=True)


@pytest.mark.parametrize('scenario',['weak_effect','regime_flip','null_response_common_shock'])
def test_future_noise_perturbation_leaves_features_and_mature_labels_unchanged(scenario):
    inputs=list(draws(990002));panels,target,_=build_world(inputs,scenario)
    cutoff=pd.Timestamp('2024-12-31')
    inputs[4]=inputs[4].copy();inputs[4][inputs[0]>cutoff+pd.Timedelta(days=1)]+=.02
    changed,y,_=build_world(inputs,scenario)
    for name in panels:pd.testing.assert_frame_equal(panels[name].loc[:cutoff],changed[name].loc[:cutoff],check_exact=True)
    _,exits=label_dates(target.index,3)
    pd.testing.assert_frame_equal(target.loc[exits<=cutoff+pd.Timedelta(days=1)],y.loc[exits<=cutoff+pd.Timedelta(days=1)],check_exact=True)
    assert np.nanmax(np.abs(target-y))>1e-4


def test_regime_change_uses_signal_date_with_two_day_price_lag():
    inputs=draws(990001)
    panels,_,base=build_world(inputs,'baseline_reference')
    _,_,flip=build_world(inputs,'regime_flip')
    delta=np.log(flip).diff()-np.log(base).diff()
    assert delta.loc[:'2025-01-02'].abs().max().max()==0
    date=pd.Timestamp('2025-01-03');source=pd.Timestamp('2025-01-01')
    state=inputs[3][inputs[0].get_loc(source)]
    expected=-2*.012*np.where(state,1.,-1.)*panels['response20'].loc[source].fillna(0).to_numpy()/.23
    np.testing.assert_allclose(delta.loc[date],expected,atol=1e-14,rtol=0)


def test_missing_whole_days_retains_calendar_and_refuses_even_dropna():
    panels,target,_=stress_world(990001,'missing_days')
    assert len(target)==361 and not panels['quality'].loc['2025-01-12'].any()
    r=diagnose(panels,target,diagnostic_contract())
    for seq in sequences(r):
        assert seq.isna().any()
        assert guarded_interval(seq)['status']=='UNAVAILABLE'
        assert guarded_interval(seq.dropna())['status']=='UNAVAILABLE'


def test_public_factor_is_heterogeneous_and_residual_response_input_independent():
    inputs=draws(990001)
    a,_,price=build_world(inputs,'null_response_common_shock')
    modified=list(inputs);modified[5]=np.zeros_like(inputs[5])
    b,_,no_shock=build_world(modified,'null_response_common_shock')
    for key in ('pressure','response','response20'):
        pd.testing.assert_frame_equal(a[key],b[key],check_exact=True)
    diff=np.log(price).diff()-np.log(no_shock).diff()
    expected=inputs[5][1:,None]*np.linspace(.3,1.7,50)[None,:]
    np.testing.assert_allclose(diff.iloc[1:],expected,atol=1e-14,rtol=0)


def test_unknown_scenario_refused():
    with pytest.raises(ValueError):stress_world(990001,'chosen_after_results')
