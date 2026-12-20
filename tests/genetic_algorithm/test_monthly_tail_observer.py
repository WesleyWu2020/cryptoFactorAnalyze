import numpy as np
import pytest
from scripts.diagnose_ga_monthly_tails import monthly_parts,covariance_identity


def test_random_month_mass_and_mean_reconstruct_without_equal_month_weight():
    loss=np.array([[1,3,9],[2,4,8]],float);weights=np.array([[1,2,8],[3,1,2]],float)
    names,mass,mean,contribution=monthly_parts(loss,weights,['A','A','B'])
    np.testing.assert_allclose(contribution,mass*mean)
    np.testing.assert_allclose(contribution.sum(axis=1),(loss*weights).sum(axis=1)/weights.sum(axis=1))
    assert not np.allclose(contribution.sum(axis=1),mean.mean(axis=1))
    assert names.tolist()==['A','B']


def test_negative_covariance_retained_and_identity():
    x=np.column_stack([np.arange(20),-np.arange(20)*.9])
    r=covariance_identity(x)
    assert r['cross_month_covariance_share']<0
    assert r['total_variance']==pytest.approx(x.sum(axis=1).var(ddof=1))


@pytest.mark.parametrize('w',[np.zeros((1,3)),np.ones((1,2)),np.full((1,3),np.nan)])
def test_bad_month_weights_rejected(w):
    with pytest.raises(ValueError):monthly_parts(np.ones((1,3)),w,['A','A','B'])
