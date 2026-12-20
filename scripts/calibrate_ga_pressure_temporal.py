"""Preregistered pure-simulation calibration of the existing v1 pressure estimator."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from statistics import NormalDist
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.daily_intraday.operators import rolling_mean_available
from Genetic_Algorithm.pressure_diagnostic import diagnose, STATISTICS
from factor_common.labels import make_labels
from factor_common.research.evidence import block_interval
from scripts.check_ga_pressure_support import diagnostic_contract


def world(seed, positive=False):
    """Features known at day end; future daily price increments generated causally."""
    rng=np.random.default_rng(seed)
    dates=pd.date_range('2024-04-01','2025-06-30',name='date')
    cols=pd.Index(['S%02d'%i for i in range(50)],name='instrument')
    n,k=len(dates),len(cols)
    response=rng.normal(size=(n,k))
    state=np.empty((n,k),bool)
    state[0]=rng.random(k)<.5
    for t in range(1,n):
        state[t]=np.logical_xor(state[t-1],rng.random(k)<.06)
    missing=(np.arange(n)[:,None]+7*np.arange(k)[None,:])%53==0
    observed=response.copy(); observed[missing]=np.nan
    def frame(v):return pd.DataFrame(v,index=dates,columns=cols)
    raw=frame(observed)
    smooth=rolling_mean_available(raw,20)
    # open[t] is already observed at start t. Close[t] and open[t+1] coincide in this
    # ideal continuous synthetic market; return(t+2) depends only on end-of-day t.
    logopen=np.zeros((n,k)); close=np.zeros((n,k))
    noise=rng.normal(0,.015,size=(n,k))
    for t in range(n):
        if t:
            drift=0.
            if positive and t>=2:
                drift=.012*np.where(state[t-2],1.,-1.)*np.nan_to_num(smooth.iloc[t-2].to_numpy())/.23
            logopen[t]=logopen[t-1]+noise[t]+drift
        close[t]=np.exp(logopen[t])
    # End t close equals open t+1: this is data known at end t, not an input leak.
    known_close=frame(np.exp(np.vstack([logopen[1:],logopen[-1:]])))
    momentum=rolling_mean_available(known_close.pct_change(fill_method=None),20)
    pressure=.5*np.sign(observed)*np.where(state,1.,-1.)
    pit=frame(np.ones((n,k),bool))
    quality=frame((np.arange(n)[:,None]+11*np.arange(k)[None,:])%97!=0)
    panels=dict(pressure=frame(pressure),response=raw,response20=smooth,momentum20=momentum,pit=pit,quality=quality)
    signal=pd.date_range('2024-07-01','2025-06-26',name='date')
    target=make_labels(frame(np.exp(logopen)),3).loc[signal]  # evaluation only
    return {name:f.loc[signal] for name,f in panels.items()},target


def wilson(k,n):
    z=NormalDist().inv_cdf(.975)
    p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-half),float(mid+half)]


def sequences(result):
    return [result['daily_slopes'].response_state_contrast,
        result['daily_slopes'].beta_response_aligned,result['daily_losses'].delta_loss]


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__),Path('Genetic_Algorithm/pressure_diagnostic.py'),Path('factor_common/research/evidence.py'),
        Path('Genetic_Algorithm/daily_intraday/operators.py'),Path('factor_common/labels.py'),Path('scripts/check_ga_pressure_support.py')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    plan={'kind':'pressure_temporal_calibration_v1','source_hashes':hashes,
        'reference_seeds':list(range(910000,910064)),'evaluation_seeds':list(range(920000,920064)),
        'scenarios':['independent_prices_null','causal_conditional_positive'],
        'block_days':[10,20,40],'bootstrap_replicates':999,'bootstrap_seed':42001,'family_alpha':.05,
        'generator':'50 assets; true available MA20; Markov state flip .06; fixed missing every53/quality every97; real next-open3day overlapping labels; monthly purged expanding estimator unchanged',
        'truth':'null daily slopes exactly zero by independent symmetric future price ranks; all other finite-calendar expected statistics independently estimated from64 reference worlds; 99% Monte Carlo bands, not exact truth',
        'acceptance':{'coverage_screen':'each scenario family possible-noncoverage Wilson95 upper <= .10; possible means CI does not contain entire independent truth band',
            'power_screen':'positive scenario simultaneous lower>0 fraction Wilson95 lower >= .50, only if independent truth bands all positive',
            'nominal_claim':'a finite-simulation screening criterion, not proof of exact95% family coverage',
            'failure':'preserve; no seed replacement, criterion/block tuning, market label reread or old-result revision'},
        'market_label_queries':0,'physical_backtest_calls':0,'market_data_read':False}
    write_artifact(output/'plan.json',plan,immutable=True)
    summaries={}
    for positive,name in ((False,'independent_prices_null'),(True,'causal_conditional_positive')):
        ref=[]
        for seed in plan['reference_seeds']:
            result=diagnose(*world(seed,positive),diagnostic_contract())
            ref.append([float(s.mean()) for s in sequences(result)])
        ref=np.asarray(ref)
        truth=ref.mean(axis=0);se=ref.std(axis=0,ddof=1)/np.sqrt(len(ref))
        band=np.column_stack([truth-2.576*se,truth+2.576*se])
        if not positive:
            truth[:2]=0.;band[:2]=0.
        pd.DataFrame(ref,columns=STATISTICS).to_parquet(output/(name+'_reference.parquet'))
        write_artifact(output/(name+'_truth.json'),{'point':truth.tolist(),'band99':band.tolist(),
            'reference_mc_se':se.tolist(),'not_exact_truth':True},immutable=True)
        observations=[]
        for seed in plan['evaluation_seeds']:
            result=diagnose(*world(seed,positive),diagnostic_contract())
            ss=sequences(result)
            for block in plan['block_days']:
                intervals=np.asarray([block_interval(s,repeats=999,block_days=block,alpha=.05/3,seed=42001) for s in ss],float)
                observed=np.asarray([float(s.mean()) for s in ss])
                possible=(intervals[:,0]>band[:,0]) | (intervals[:,1]<band[:,1])
                definite=(intervals[:,0]>band[:,1]) | (intervals[:,1]<band[:,0])
                observations.append({'seed':seed,'block':block,'family_possible_noncoverage':bool(possible.any()),
                    'family_definite_noncoverage':bool(definite.any()),'all_positive_lower':bool((intervals[:,0]>0).all()),
                    **{stat+'_estimate':float(observed[i]) for i,stat in enumerate(STATISTICS)},
                    **{stat+'_point_covered':bool(intervals[i,0]<=truth[i]<=intervals[i,1]) for i,stat in enumerate(STATISTICS)},
                    **{stat+'_lower':float(intervals[i,0]) for i,stat in enumerate(STATISTICS)},
                    **{stat+'_upper':float(intervals[i,1]) for i,stat in enumerate(STATISTICS)}})
            print(name,seed,'complete',flush=True)
        table=pd.DataFrame(observations)
        table.to_parquet(output/(name+'_evaluation.parquet'),index=False)
        rows=[]
        for block,group in table.groupby('block'):
            n=len(group);fail=int(group.family_possible_noncoverage.sum());power=int(group.all_positive_lower.sum())
            coverage_ok=wilson(fail,n)[1]<=.10
            truth_positive=bool((band[:,0]>0).all())
            power_ok=(not positive) or (truth_positive and wilson(power,n)[0]>=.50)
            rows.append({'block':int(block),'worlds':n,'possible_family_noncoverage':fail,
                'possible_noncoverage_wilson95':wilson(fail,n),'definite_family_noncoverage':int(group.family_definite_noncoverage.sum()),
                'individual_point_coverage':{s:float(group[s+'_point_covered'].mean()) for s in STATISTICS},
                'all_positive':power,'power_wilson95':wilson(power,n),'reference_truth_all_positive':truth_positive,
                'coverage_screen_passed':coverage_ok,'power_screen_passed':power_ok,'screen_passed':coverage_ok and power_ok})
        summaries[name]=rows
        write_artifact(output/(name+'_summary.json'),{'rows':rows},immutable=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    old_pass=all(next(r for r in rows if r['block']==10)['screen_passed'] for rows in summaries.values())
    write_artifact(output/'summary.json',{'status':'complete','original_block10_calibration':'PASSED_SCREEN' if old_pass else 'FAILED_SCREEN',
        'scenarios':summaries,'no_method_selected_automatically':True,'old_market_result_unchanged':True,
        'market_label_queries':0,'physical_backtest_calls':0,'market_data_read':False,
        'limits':['64 independent evaluation worlds per scenario; Monte Carlo uncertainty explicit',
            'synthetic DGP is not a complete market model; passing is not exact nominal coverage',
            'block20/40 are preregistered sensitivity observations, no automatic new market authorization'],
        'artifact_hashes':{str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}},immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output.resolve())
