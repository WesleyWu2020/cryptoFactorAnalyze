import importlib
from copy import deepcopy
import numpy as np
import pandas as pd
from pathlib import Path
from factor_common.loader import load_factor
ROOT=Path(__file__).resolve().parents[2]
NAME='factor_analyse.factor_mining.intraday_tail_dependence_excess_factor'

def module():return importlib.import_module(NAME)

def context(days=23,assets=22):
 rng=np.random.default_rng(912);idx=pd.date_range('2024-01-01',periods=days*288,freq='5min');cols=[f'C{j:02}' for j in range(assets)]
 r=rng.normal(0,.002,(len(idx),1))+rng.normal(0,.003,(len(idx),assets))
 op=np.full_like(r,100.);cl=op*np.exp(r)
 def frame(a):return pd.DataFrame(a,index=idx,columns=cols)
 return {'open':frame(op),'close':frame(cl),'high':frame(np.maximum(op,cl)*1.001),'low':frame(np.minimum(op,cl)*.999),'quote_volume':frame(np.full_like(r,1000.)),'trade_count':frame(np.full_like(r,20.)),'__eligible__':frame(np.ones_like(r,dtype=bool))}

def test_independent_one_day_oracle_and_smoothing():
 m=module();ctx=context();out=m.measurement_components(ctx)
 from factor_analyse.factor_mining.tail_dependence_excess_factor import pair_statistics
 daily=[];controls=[]
 for d in range(20):
  own=np.log(ctx['close'].iloc[d*288:(d+1)*288,0]/ctx['open'].iloc[d*288:(d+1)*288,0]).to_numpy()
  others=np.log(ctx['close'].iloc[d*288:(d+1)*288,1:]/ctx['open'].iloc[d*288:(d+1)*288,1:]).mean(axis=1).to_numpy()
  s=pair_statistics(own,others,.1);daily.append(s['excess']);controls.append(s['tail'])
 assert out['candidate'].iloc[:19].isna().all().all()
 np.testing.assert_allclose(out['candidate'].iloc[19,0],np.mean(daily),atol=1e-13)
 np.testing.assert_allclose(out['control'].iloc[19,0],np.mean(controls),atol=1e-13)
 np.testing.assert_allclose(out['state'],out['candidate'].clip(lower=0),equal_nan=True)

def test_full_grid_ohlc_activity_pit_and_recovery():
 m=module();ctx=context(days=41);base=m.calc_factor(ctx)
 for field,value in [('quote_volume',0.),('trade_count',0.),('high',1.),('low',200.),('close',np.nan),('__eligible__',False)]:
  bad=deepcopy(ctx);bad[field].iloc[20,0]=value;out=m.calc_factor(bad)
  assert out.iloc[:20,0].isna().all();assert np.isfinite(out.iloc[20,0]);np.testing.assert_allclose(out.iloc[20:,0],base.iloc[20:,0],atol=1e-12)
 missing={k:v.drop(v.index[20]) for k,v in ctx.items()};out=m.calc_factor(missing);assert out.iloc[19,0]!=out.iloc[19,0];assert np.isfinite(out.iloc[20,0])

def test_other_member_boundary_and_loo_own_change():
 m=module();ctx=context(days=20,assets=21);a=m.calc_factor(ctx);assert a.iloc[-1].notna().all()
 small={k:v.iloc[:,:20].copy() for k,v in ctx.items()};assert m.calc_factor(small).isna().all().all()
 # Independent reference with a self-only extreme: selected own-day comparator
 # must still use the other20, never self-inclusive average.
 bad=deepcopy(ctx);bad['close'].iloc[:288,0]*=1.05;bad['high'].iloc[:288,0]=np.maximum(bad['high'].iloc[:288,0],bad['close'].iloc[:288,0])*1.001
 from factor_analyse.factor_mining.tail_dependence_excess_factor import pair_statistics
 out=m.measurement_components(bad);daily=[]
 for d in range(20):
  sl=slice(d*288,(d+1)*288);r=np.log(bad['close'].iloc[sl]/bad['open'].iloc[sl]);s=pair_statistics(r.iloc[:,0],r.iloc[:,1:].mean(axis=1),.1);daily.append(s['excess'])
 np.testing.assert_allclose(out['candidate'].iloc[-1,0],np.mean(daily),atol=1e-12)

def test_prefix_units_columns_loader_and_no_mutation():
 m=module();ctx=context(days=22);before=deepcopy(ctx);out=m.measurement_components(ctx)
 for stop in (20,21):
  cut={k:v.iloc[:stop*288].copy() for k,v in ctx.items()};np.testing.assert_allclose(out['candidate'].iloc[:stop],m.calc_factor(cut),equal_nan=True,atol=1e-13)
 scale=deepcopy(ctx)
 for k in ('open','high','low','close'):scale[k]*=np.arange(1,23)
 np.testing.assert_allclose(out['candidate'],m.calc_factor(scale),equal_nan=True,atol=1e-12)
 for stem,key in [('intraday_tail_dependence_excess_factor','candidate'),('intraday_tail_dependence_raw_control','control'),('intraday_tail_dependence_state','state')]:
  spec=load_factor(ROOT/'factor_analyse/factor_mining'/f'{stem}.py');assert spec.setting['group_tie_policy']=='symmetric_fractional';assert spec.meta['factor_name']==stem
  if key=='state':assert spec.setting['preprocessing']=='none'
  np.testing.assert_allclose(spec.calc_factor(ctx),out[key],equal_nan=True,atol=1e-13)
 for k in ctx:pd.testing.assert_frame_equal(ctx[k],before[k])
