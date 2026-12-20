"""Replay registered synthetic paths; observe monthly contributions, never tune."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot,verify_runtime_snapshot
from Genetic_Algorithm.pressure_diagnostic import diagnose,STATISTICS
from scripts.calibrate_ga_weighted_pipeline import context,block_weights,refit_loss
from scripts.diagnose_ga_pipeline_uncertainty import benchmark_inputs
from scripts.check_ga_pressure_support import diagnostic_contract
from scripts.calibrate_ga_pressure_temporal import sequences


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def monthly_parts(loss, weights, months):
    """Random mass x within-month mean, retaining covariance between months."""
    loss=np.asarray(loss,float);w=np.asarray(weights,float);months=np.asarray(months)
    if loss.shape!=w.shape or loss.ndim!=2 or len(months)!=loss.shape[1] or not np.isfinite(loss).all() or not np.isfinite(w).all() or not (w>0).all():
        raise ValueError('finite losses, positive weights, same complete calendar required')
    names=np.unique(months);denom=w.sum(axis=1);mass=[];means=[];contributions=[]
    for month in names:
        mask=months==month;amount=w[:,mask].sum(axis=1)
        value=(w[:,mask]*loss[:,mask]).sum(axis=1)
        mass.append(amount/denom);means.append(value/amount);contributions.append(value/denom)
    mass,means,contributions=[np.column_stack(v) for v in (mass,means,contributions)]
    if not np.allclose(contributions.sum(axis=1),(w*loss).sum(axis=1)/denom,atol=1e-14,rtol=0):raise ValueError('monthly identity failed')
    return names,mass,means,contributions


def covariance_identity(values):
    x=np.asarray(values,float)
    if x.ndim!=2 or x.shape[0]<2 or not np.isfinite(x).all():raise ValueError('finite repeated monthly contributions required')
    covariance=np.cov(x,rowvar=False,ddof=1);total=float(x.sum(axis=1).var(ddof=1))
    if not np.isclose(covariance.sum(),total,atol=1e-18,rtol=1e-10):raise ValueError('covariance identity failed')
    return {'covariance':covariance.tolist(),'total_variance':total,'diagonal_sum':float(np.trace(covariance)),
        'cross_month_covariance_share':float((total-np.trace(covariance))/total) if total>0 else None}


def prepare(output):
    output.mkdir(parents=True,exist_ok=False)
    origin=ROOT/'outputs/ga_weighted_pipeline_20261102';old=read_verified_manifest(origin/'plan.json')
    verify_runtime_snapshot(origin/'runtime')
    source=Path(__file__)
    paths=[origin/'plan.json',origin/'study/summary.json',origin/'study/weak_effect_replicates.parquet',
        origin/'study/weak_effect_evaluation.parquet',origin/'study/weak_effect_truth.json',
        ROOT/'outputs/ga_next_optimization_review_20261103/audit.json']
    paths += [ROOT/rel for rel in old['closed_artifacts']]
    plan={'kind':'closed_path_monthly_tail_observer_v1','frozen_at':datetime.now(timezone.utc).isoformat(),
        'origin':str(origin),'source_root':str(ROOT),'result_root':str(output/'study'),
        'original_plan_sha256':digest(origin/'plan.json'),'observer_sha256':digest(source),
        'source_hashes':old['source_hashes'],'closed_hashes':{str(p):digest(p) for p in paths},
        'seeds':old['evaluation_seeds'],'scenario':'weak_effect','repeats':999,'weight_seed':42002,
        'scope':'64 registered paths replayed; no new sampling streams, decisions, intervals, coverage tests or methods',
        'checks':'all original/999 replicate point statistics <=1e-14; monthly weighted reconstruction; covariance identity; maturity; first-fit future-weight invariance',
        'market_label_queries':0,'physical_backtest_calls':0,'new_research_worlds':0}
    write_artifact(output/'plan.json',plan,immutable=True);(output/'plan.json').chmod(0o444)
    runtime=output/'runtime';create_runtime_snapshot(origin/'runtime',runtime,output/'plan.json')
    for rel,sha in old['source_hashes'].items():
        src=origin/'runtime'/rel;assert digest(src)==sha
        dst=runtime/rel
        if not dst.exists():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);dst.chmod(0o444)
        assert digest(dst)==sha
    dest=runtime/'scripts/diagnose_ga_monthly_tails.py';shutil.copyfile(source,dest);dest.chmod(0o444)
    return runtime


def worker(plan_path):
    plan=read_verified_manifest(plan_path);verify_runtime_snapshot(ROOT)
    assert digest(Path(__file__))==plan['observer_sha256']
    for rel,sha in plan['source_hashes'].items():assert digest(ROOT/rel)==sha
    for rel,sha in plan['closed_hashes'].items():assert digest(rel)==sha
    from factor_common import data_provider,backtest
    def forbidden(*a,**kw):raise AssertionError('market providers and account calls prohibited')
    data_provider.DataProvider=backtest.run_backtest=forbidden
    out=Path(plan['result_root']);out.mkdir(parents=True,exist_ok=False)
    saved=pd.read_parquet(Path(plan['origin'])/'study/weak_effect_replicates.parquet')
    evaluations=pd.read_parquet(Path(plan['origin'])/'study/weak_effect_evaluation.parquet')
    original_parts=[];diagnostics=[];covariances=[];bias_parts=[];max_diff=0.
    for i,seed in enumerate(plan['seeds']):
        panels,target,_=benchmark_inputs(seed,'weak_effect');result=diagnose(panels,target,diagnostic_contract())
        ctx=context(panels,target,result);w=block_weights(361,999,42002);sw=w[:,ctx['score_mask']]
        loss,fits=refit_loss(ctx,w,return_fits=True)
        names,mass,mean,contribution=monthly_parts(loss,sw,ctx['dates'][ctx['score_mask']].strftime('%Y-%m'))
        _,fmass,fmean,fcontribution=monthly_parts(np.broadcast_to(ctx['loss'],loss.shape),sw,ctx['dates'][ctx['score_mask']].strftime('%Y-%m'))
        points=np.array([float(s.mean()) for s in sequences(result)])
        slopes=w@ctx['slopes']/w.sum(axis=1,keepdims=True)
        for method,last in (('full_refit',contribution.sum(axis=1)),('fixed_fit_control',fcontribution.sum(axis=1))):
            expected=saved[(saved.seed==seed)&(saved.method==method)].sort_values('replicate')[list(STATISTICS)].to_numpy()
            error=float(np.max(np.abs(expected-np.column_stack([slopes,last]))));max_diff=max(max_diff,error)
            if error>1e-14:raise ValueError('registered replicate changed')
            row=evaluations[(evaluations.seed==seed)&(evaluations.method==method)].iloc[0]
            assert np.max(np.abs(points-np.array([row[s+'_point'] for s in STATISTICS])))<=1e-14
        base,base_fits=refit_loss(ctx,np.ones((1,361)),return_fits=True)
        assert np.max(np.abs(base[0]-ctx['loss']))<=1e-14
        _,_,base_mean,base_contribution=monthly_parts(base,np.ones_like(base),ctx['dates'][ctx['score_mask']].strftime('%Y-%m'))
        before=w[:1];after=before.copy();after[:,ctx['dates']>='2024-10-01']*=37
        _,a=refit_loss(ctx,before,return_fits=True);_,b=refit_loss(ctx,after,return_fits=True)
        for ac,bc in zip(a[0]['raw_coefficients'],b[0]['raw_coefficients']):np.testing.assert_array_equal(ac,bc)
        sub=out/str(seed);sub.mkdir()
        monthly=[];parameters=[];original=[]
        for j,month in enumerate(names):
            fold=result['folds'][j]
            assert pd.Timestamp(fold['max_train_exit'])<pd.Timestamp(fold['prediction_start'])
            original.append({'month':month,'mean_delta_loss':base_mean[0,j],
                'contribution':base_contribution[0,j],'fit':fold['fit'],
                'maturity':{k:fold[k] for k in ('prediction_start','max_train_signal','max_train_exit','n_train_dates')}})
            for r in range(999):
                monthly.append({'replicate':r,'month':month,'mass':mass[r,j],'mean_delta_loss':mean[r,j],
                    'contribution':contribution[r,j],'fixed_mean_delta_loss':fmean[r,j],'fixed_contribution':fcontribution[r,j]})
                fit=fits[j]
                parameters.append({'replicate':r,'month':month,
                    **{'mean_'+str(k):float(v) for k,v in enumerate(fit['means'][r])},
                    **{'scale_'+str(k):float(v) for k,v in enumerate(fit['scales'][r])},
                    **{'baseline_raw_'+str(k):float(v) for k,v in enumerate(fit['raw_coefficients'][0][r])},
                    **{'augmented_raw_'+str(k):float(v) for k,v in enumerate(fit['raw_coefficients'][1][r])}})
        pd.DataFrame(monthly).to_parquet(sub/'monthly_replicates.parquet',index=False)
        pd.DataFrame(parameters).to_parquet(sub/'monthly_parameters.parquet',index=False)
        write_artifact(sub/'original.json',{'seed':seed,'months':original,'point':points.tolist()},immutable=True)
        cov=covariance_identity(contribution);covariances.append(np.array(cov['covariance']))
        bias=contribution.mean(axis=0)-base_contribution[0];bias_parts.append(bias);original_parts.append(base_contribution[0])
        diagnostics.append({'seed':seed,'replicate_covariance':cov,'monthly_replication_bias':bias.tolist(),
            'loss_point':points[2],'first_fit_future_weights_invariant':True})
        if (i+1)%8==0:
            print(i+1,'/64 registered paths replayed',flush=True)
            write_artifact(out/'progress.json',{'replayed':i+1,'registered_paths':64})
    truth=read_verified_manifest(Path(plan['origin'])/'study/weak_effect_truth.json')
    original_parts=np.array(original_parts);bias_parts=np.array(bias_parts);avg_cov=np.mean(covariances,axis=0)
    empirical=covariance_identity(original_parts)
    summary={'status':'complete','kind':plan['kind'],'registered_paths_replayed':64,'new_research_worlds':0,
        'new_seed_streams':0,'replicates_per_path':999,'month_names':names.tolist(),
        'max_registered_replicate_abs_diff':max_diff,'reference_loss_mean':truth['point'][2],
        'replication_monthly_bias_mean':bias_parts.mean(axis=0).tolist(),
        'replication_monthly_bias_median':np.median(bias_parts,axis=0).tolist(),
        'original_monthly_contribution_mean':original_parts.mean(axis=0).tolist(),
        'mean_conditional_replication_covariance':avg_cov.tolist(),
        'mean_conditional_replication_variance':float(avg_cov.sum()),
        'conditional_cross_month_covariance_share':float((avg_cov.sum()-np.trace(avg_cov))/avg_cov.sum()),
        'empirical_64_path_covariance':empirical,'path_diagnostics':diagnostics,
        'limits':['post-result description; no new coverage/power claims',
            'month contributions use random weights; means alone do not reconstruct the statistic',
            'cross-month covariance includes shared paths and weights, not pure training causality',
            '64 evaluation paths are not new truth calibration; no monthly population truth estimated',
            'old FAILED_SCREEN/CONTRADICTED unchanged; no candidate deployed'],
        'market_label_queries':0,'physical_backtest_calls':0,'ga_training_launched':False}
    for rel,sha in plan['closed_hashes'].items():assert digest(rel)==sha
    for rel,sha in plan['source_hashes'].items():assert digest(ROOT/rel)==sha
    assert digest(Path(__file__))==plan['observer_sha256'];verify_runtime_snapshot(ROOT)
    summary['artifact_hashes']={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}
    write_artifact(out/'summary.json',summary,immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--output',type=Path);g.add_argument('--worker-plan',type=Path);a=p.parse_args()
    if a.worker_plan:worker(a.worker_plan.resolve())
    else:
        out=a.output.resolve();runtime=prepare(out)
        r=subprocess.run([sys.executable,'-u','-B',str(runtime/'scripts/diagnose_ga_monthly_tails.py'),
            '--worker-plan',str(runtime/'launch_config.json')],cwd=runtime,
            env={**os.environ,'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1'})
        write_artifact(out/'worker_exit.json',{'exit_code':r.returncode},immutable=True);raise SystemExit(r.returncode)
