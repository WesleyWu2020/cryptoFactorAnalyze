import numpy as np
import pandas as pd
from scripts import calibrate_ga_pressure_temporal as sim
from Genetic_Algorithm.daily_intraday.operators import rolling_mean_available


def test_real_overlapping_label_recipe_and_determinism(monkeypatch):
    real=sim.make_labels
    saved=[]
    def capture(opens,hold):
        assert hold==3
        saved.append(opens)
        return real(opens,hold)
    monkeypatch.setattr(sim,'make_labels',capture)
    panels,target=sim.world(910000)
    other,y=sim.world(910000)
    pd.testing.assert_frame_equal(target,y,check_exact=True)
    for key in panels:pd.testing.assert_frame_equal(panels[key],other[key],check_exact=True)
    opens=saved[0]
    expected=opens.shift(-4)/opens.shift(-1)-1
    pd.testing.assert_frame_equal(target,expected.loc[target.index])
    logchanges=np.log(opens).diff()
    expected_log=sum(logchanges.shift(-i) for i in (2,3,4))
    np.testing.assert_allclose(np.log1p(target),expected_log.loc[target.index],atol=1e-14)


def test_true_ma20_state_transitions_missing_and_cutoff():
    panels,_=sim.world(910001,True)
    raw=panels['response']
    score=panels['response20']
    reconstructed=rolling_mean_available(raw,20).iloc[19:]
    pd.testing.assert_frame_equal(reconstructed,score.iloc[19:])
    cutoff='2025-03-31'
    pd.testing.assert_frame_equal(rolling_mean_available(raw.loc[:cutoff],20).iloc[19:],reconstructed.loc[:cutoff])
    assert raw.isna().to_numpy().any()
    assert score['S00'].autocorr()>.85
    state=np.sign(panels['pressure'])==np.sign(raw)
    valid=raw.notna() & raw.shift(1).notna()
    flips=(state!=state.shift(1)).where(valid).stack().astype(float).mean()
    assert .04<flips<.08


def test_wilson_reports_uncertainty():
    lower,upper=sim.wilson(0,64)
    assert lower<1e-15 and .05<upper<.06
    assert sim.wilson(64,64)[0]>.94
