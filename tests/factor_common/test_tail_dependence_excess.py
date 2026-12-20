import importlib
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr,ndtri
from factor_common.loader import load_factor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
NAME='factor_analyse.factor_mining.tail_dependence_excess_factor'

def module():return importlib.import_module(NAME)

def context(days=270,assets=25):
 rng=np.random.default_rng(1049);idx=pd.date_range('2023-01-01',periods=days)
 common=rng.normal(0,.02,(days,1));r=common+rng.normal(0,.03,(days,assets))
 close=pd.DataFrame(100*np.cumprod(1+r,axis=0),index=idx,columns=[f'C{j:02}' for j in range(assets)])
 return {'close':close,'__eligible__':pd.DataFrame(True,index=idx,columns=close.columns)}

def test_fractional_tail_ties_are_name_independent():
 f=module().tail_weights
 x=np.array([0.,0.,1.,2.,3.]);np.testing.assert_allclose(f(x,.3),[.75,.75,0,0,0]);assert f(x,.3).sum()==1.5
 perm=[4,0,3,1,2];np.testing.assert_allclose(f(x[perm],.3),f(x,.3)[perm])

def test_gaussian_analytic_and_independent_integral():
 f=module().gaussian_tail_conditional
 assert f(0.,.1)==pytest.approx(.1,abs=1e-13)
 assert f(1.,.1)==pytest.approx(1.)
 assert f(-1.,.1)==pytest.approx(0.,abs=1e-13)
 assert f(.5,.5)==pytest.approx(2/3,abs=1e-12)
 for rho in (-.9,-.2,.3,.8,.999):
  z=ndtri(.1);oracle=quad(lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)*ndtr((z-rho*x)/np.sqrt(1-rho*rho)),-np.inf,z,epsabs=1e-12)[0]/.1
  assert f(rho,.1)==pytest.approx(oracle,abs=2e-10)

def test_pair_statistic_hand_tail_and_monotone_invariance():
 f=module().pair_statistics
 x=np.arange(20,dtype=float);y=np.array([0,1,10,11,12,13,14,15,16,17,18,19,2,3,4,5,6,7,8,9.])
 a=f(x,y,.1);assert a['tail']==pytest.approx(1.)
 assert a['excess']==pytest.approx(a['tail']-a['gaussian'])
 b=f(np.exp(x/10),y**3,.1)
 for k in ('tail','gaussian','excess'):assert a[k]==pytest.approx(b[k],abs=1e-13)
 assert np.isnan(f(np.ones(20),y,.1)['excess'])

def test_common_mask_and_no_filling():
 f=module().pair_statistics
 x=np.arange(25,dtype=float);y=x.copy();x[2]=np.nan;y[3]=np.nan
 a=f(x,y,.1);b=f(np.delete(x,[2,3]),np.delete(y,[2,3]),.1)
 assert a['n']==23
 for k in ('tail','gaussian','excess'):assert a[k]==pytest.approx(b[k])

def test_loo_market_and_pit_lag():
 m=module();ctx=context(days=12);out=m.measurement_components(ctx)
 r=ctx['close'].pct_change(fill_method=None)
 for j in (0,4,24):np.testing.assert_allclose(out['market'].iloc[1:,j],r.drop(columns=ctx['close'].columns[j]).iloc[1:].mean(axis=1))
 altered=deepcopy(ctx);altered['close'].iloc[:,0]*=np.linspace(1,3,len(r))
 b=m.measurement_components(altered);np.testing.assert_allclose(out['market'].iloc[:,0],b['market'].iloc[:,0])
 ctx['__eligible__'].iloc[5,0]=False;c=m.measurement_components(ctx)
 expected=r.drop(columns='C01').copy();expected.loc[r.index[5:7],'C00']=np.nan
 np.testing.assert_allclose(c['market'].loc[r.index[5:7],'C01'],expected.loc[r.index[5:7]].mean(axis=1))

def test_minimum_paired_support_current_pair_and_native_state():
 m=module();ctx=context(days=205);a=m.measurement_components(ctx)
 assert a['candidate'].iloc[:200].isna().all().all()
 assert a['candidate'].iloc[200:].notna().all().all()
 np.testing.assert_allclose(a['state'],a['candidate'].clip(lower=0),equal_nan=True)
 bad=deepcopy(ctx);bad['close'].iloc[-1,0]=np.nan;b=m.measurement_components(bad);assert np.isnan(b['candidate'].iloc[-1,0])
 small=context(days=205,assets=20);assert m.calc_factor(small).isna().all().all()

def test_prefix_column_order_and_price_units():
 m=module();ctx=context(days=215);full=m.calc_factor(ctx)
 for stop in (205,211):
  cut={k:v.iloc[:stop].copy() for k,v in ctx.items()};pd.testing.assert_frame_equal(full.iloc[:stop],m.calc_factor(cut))
 scaled=deepcopy(ctx);scaled['close']*=np.arange(1,26);np.testing.assert_allclose(full,m.calc_factor(scaled),equal_nan=True,atol=1e-12)
 rev={k:v.iloc[:,::-1].copy() for k,v in ctx.items()};np.testing.assert_allclose(full,m.calc_factor(rev).reindex_like(full),equal_nan=True,atol=1e-12)

def test_contract_control_state_and_no_input_mutation():
 m=module();ctx=context(days=205);before=deepcopy(ctx);parts=m.measurement_components(ctx)
 for stem,key in [('tail_dependence_excess_factor','candidate'),('tail_dependence_raw_control','control'),('tail_dependence_excess_state','state')]:
  spec=load_factor(ROOT/'factor_analyse/factor_mining'/f'{stem}.py');assert spec.meta['factor_name']==stem
  assert spec.setting['group_tie_policy']=='symmetric_fractional'
  if key=='state':assert spec.setting['preprocessing']=='none'
  pd.testing.assert_frame_equal(spec.calc_factor(ctx),parts[key])
 for k in ctx:pd.testing.assert_frame_equal(ctx[k],before[k])
