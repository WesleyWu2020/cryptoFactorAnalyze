from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from Genetic_Algorithm.pressure_diagnostic import diagnose
from scripts.diagnose_ga_pressure_inference import fixed_model_losses
from scripts.calibrate_ga_pressure_temporal import world
from scripts.check_ga_pressure_support import diagnostic_contract


@pytest.fixture(scope='module')
def donor():
    panels,target=world(960001,True)
    result=diagnose(panels,target,diagnostic_contract())
    return panels,target,result


def test_fixed_fit_replay_matches_original_monthly_predictions(donor):
    panels,target,result=donor
    sequence,cells=fixed_model_losses(panels,target,result['folds'])
    np.testing.assert_allclose(sequence,result['daily_losses'].delta_loss,atol=1e-16,rtol=1e-12)
    expected=result['predictions'].sort_values(['date','instrument']).reset_index(drop=True)
    cells=cells.sort_values(['date','instrument']).reset_index(drop=True)
    for key in ('baseline_prediction','augmented_prediction'):
        np.testing.assert_allclose(cells[key],expected[key],atol=1e-16,rtol=1e-12)


def test_evaluation_targets_never_refit_donor_model(donor):
    _,_,result=donor
    panels,target=world(960002,True)
    seq,pred=fixed_model_losses(panels,target,result['folds'])
    changed=-target
    new_seq,new_pred=fixed_model_losses(panels,changed,result['folds'])
    pd.testing.assert_frame_equal(pred[['date','instrument','baseline_prediction','augmented_prediction']],
        new_pred[['date','instrument','baseline_prediction','augmented_prediction']],check_exact=True)
    assert np.max(np.abs(new_seq-seq))>1e-5


def test_donor_immature_training_label_refused(donor):
    panels,target,result=donor
    folds=deepcopy(result['folds'])
    folds[0]['max_train_exit']=folds[0]['prediction_start']
    with pytest.raises(ValueError,match='immature'):
        fixed_model_losses(panels,target,folds)
