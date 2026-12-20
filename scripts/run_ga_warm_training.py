"""One bounded full GA search reusing a verified, independently copied prep bundle.

This script remains outside the business-source inventory, so the already
verified raw-account identity is preserved. Never modifies an old run.
"""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.runtime_snapshot import _inventory,create_runtime_snapshot,verify_runtime_snapshot
from Genetic_Algorithm.source_snapshot import create_snapshot
from Genetic_Algorithm.preparation_reuse_experiment import digest,canonical,value_digest,experiment_config,verify_inputs
from Genetic_Algorithm.frozen_preparation import preparation_account_bundle,_canonical as identity_json

FULL_KIND = 'ga_warm_preparation_full_training_v1'
SMOKE_KIND = 'ga_warm_preparation_smoke_v1'
SMOKE_CAP = 24


class FrozenScopeViolation(BaseException):
    """Fatal boundary violation must not become an ordinary invalid candidate."""


class PhysicalGuard:
    def __init__(self,cap=128):
        self.cap=cap;self.calls=0;self.preparation_verified=False
    def before(self,budget):
        if budget is None or budget.preparing:raise FrozenScopeViolation('warm preparation unexpectedly requested a physical account; stop before charge')
        if not self.preparation_verified:raise FrozenScopeViolation('search account requested before preparation equality checkpoint')
        if self.calls>=self.cap:raise FrozenScopeViolation(f'frozen physical search-call cap exceeded ({self.cap})')
        self.calls+=1


def preparation_payload(data):
    return {'baseline_evidence':data.baseline_evidence,'fitness':data.fitness_diagnostics,
        'selection':data.selection_evidence,
        'reference':[record for bank in data.reference_evidence.values() for record in bank]}


def check_preparation(data,budget,expected_digest):
    if budget is None or budget.used!=0 or budget.preparation_used!=0 or not data.baseline_evidence.get('ready'):
        raise FrozenScopeViolation('preparation checkpoint incomplete or consumed calls')
    actual=value_digest(preparation_payload(data),economic=True)
    if actual!=expected_digest:raise FrozenScopeViolation('preparation economic evidence differs from verified warm run')
    reuse=budget.report().get('preparation_bundle_reuse',{})
    if reuse.get('hits',0)<1 or reuse.get('misses',0) or reuse.get('stores',0):
        raise FrozenScopeViolation('preparation bundle was not fully inherited without misses/writes')
    return actual


def inventory_files(root):
    return {str(p.relative_to(root)):digest(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def verified_parent(parent, *, short_search):
    design_path=parent/'design.json'
    previous=read_verified_manifest(design_path)
    legacy=ROOT/'outputs/ga_preparation_market_test_20261103_delivery'
    proof_path=parent/'verification.json' if short_search else legacy/'verification.json'
    proof=read_verified_manifest(proof_path)
    if proof['status']!='passed' or proof['warm_calls']!=0 or proof['design_sha256']!=digest(parent/'design.json'):
        raise ValueError('verified preparation-only parent required')
    warm_path=parent/'warm/performance.json'
    warm=read_verified_manifest(warm_path)
    closed=[design_path,proof_path,warm_path]
    if short_search:
        cold_path=parent/'cold/performance.json'
        inventory_path=parent/'cold_bundle_inventory.json'
        cold=read_verified_manifest(cold_path)
        entries=read_verified_manifest(inventory_path)['entries']
        if (previous['kind']!='ga_preparation_cold_warm_v1'
                or previous.get('enforced_arm_caps',{}).get('warm')!=0
                or proof['raw_accounts_and_qualification_equal'] is not True
                or proof['validation_access'] is not False or proof['new_diagnostic_label_queries']!=0
                or proof['search_calls']!=0 or proof['fixed_baselines']!=116
                or warm['physical_calls']!=0 or warm['search_calls']!=0
                or cold['physical_calls']!=proof['cold_calls'] or cold['search_calls']!=0
                or cold['qualification_digest']!=warm['qualification_digest']
                or cold['raw_window_digest']!=warm['raw_window_digest']
                or sorted(warm['baseline_ids'])!=previous['expected_fixed_baseline_ids']
                or len(entries)!=proof['bundle_entries'] or not entries):
            raise ValueError('current preparation proof or baseline evidence mismatch')
        expected_bundle={f'{key}/{name}':sha for key, files in entries.items() for name,sha in files.items()}
        closed.extend((cold_path,inventory_path))
    else:
        expected_bundle=None
        closed.extend((parent/'summary.json',legacy/'completion.json',
            ROOT/'outputs/ga_weighted_pipeline_20261102/study/summary.json',
            ROOT/'Genetic_Algorithm/runs/gp_pressure_diagnostic_prepared_20261102/summary.json',
            ROOT/'outputs/ga_pressure_label_queries/ba133a0128bab4dbd3fd7ecebab34224360c0547ea4e40b51d1a37af95b8303b.json'))
    return previous,warm,closed,expected_bundle


def prepare(output,parent,*,short_search=False):
    previous,warm,closed,expected_bundle=verified_parent(parent,short_search=short_search)
    source=parent/'warm.runtime'
    source_manifest=verify_runtime_snapshot(source)
    if source_manifest is None or source_manifest['config_sha256']!=digest(parent/'design.json'):
        raise ValueError('parent warm runtime does not match its frozen design')
    core=source_manifest['files']
    if _inventory(ROOT)!=core:raise ValueError('business sources/library changed; cannot silently inherit old preparation')
    cfg=experiment_config(source);config=canonical(asdict(cfg))
    if config!=previous['config']:raise ValueError('full training must preserve the verified complete config')
    original_inputs=Path(previous['inputs']);verify_inputs(original_inputs,previous['input_manifest_sha256'])
    origin_bundle=Path(previous['bundle_dir']);bundle_hashes=inventory_files(origin_bundle)
    if expected_bundle is not None and bundle_hashes!=expected_bundle:
        raise ValueError('source preparation package differs from the verified inventory')
    for entry in origin_bundle.iterdir():
        m=read_verified_manifest(entry/'manifest.json')
        if (m['identity']['runtime_sources']!=core or m['identity']['config']!=json.loads(identity_json(asdict(cfg)))
                or m['identity']['python']!=sys.version or m['campaign_id']!=previous['campaign_id']):
            raise ValueError('preparation provenance/config mismatch')
        for name,version in m['identity']['dependencies'].items():
            if importlib.metadata.version(name)!=version:raise ValueError('dependency changed')
    output.mkdir(parents=True,exist_ok=False)
    cap=SMOKE_CAP if short_search else 128
    registration={'kind':'warm_preparation_search_registration_v1','at':datetime.now(timezone.utc).isoformat(),
        'authorization':'user OK，进行下一步操作 after the warm-search compatibility proposal',
        'parent_run':str(parent),'config':config,'core_hashes':core,
        'search_cap':cap,'physical_cap':cap,'preparation_physical_cap':0,
        'stop_after_training':True,'new_diagnostic_label_queries':0,'uses_2026':False,
        'failure_policy':'stop at first scope/checkpoint mismatch; no retries/reseed/refill/cap increase',
        'purpose':'full-pipeline preparation reuse compatibility; not new search superiority or alpha efficacy proof'}
    write_artifact(output/'registration.json',registration,immutable=True)
    inputs=output/'inputs'
    create_snapshot(original_inputs/'crypto_quant.h5',inputs,cfg,cfg.research_stage_plan.independent_start,
                    cfg.research_stage_plan.independent_end,training_only=True)
    original=read_verified_manifest(original_inputs/'snapshot.json');copied=read_verified_manifest(inputs/'snapshot.json')
    if [(r['path'],r['sha256']) for r in original['files']]!=[(r['path'],r['sha256']) for r in copied['files']]:
        raise ValueError('private input content differs')
    bundle=output/'preparation_accounts';shutil.copytree(origin_bundle,bundle,copy_function=shutil.copy2)
    if inventory_files(bundle)!=bundle_hashes or inventory_files(origin_bundle)!=bundle_hashes:
        raise ValueError('preparation packet changed while copying')
    for p in bundle.rglob('*'):
        if p.is_file():
            if p.stat().st_nlink!=1:raise ValueError('preparation inputs must not be hardlinked')
            p.chmod(0o444)
    expected=warm['qualification_digest']
    design={**registration,'kind':SMOKE_KIND if short_search else FULL_KIND,'frozen_at':datetime.now(timezone.utc).isoformat(),
        'run_dir':str(output),'inputs':str(inputs),'input_manifest_sha256':digest(inputs/'snapshot.json'),
        'bundle_dir':str(bundle),'bundle_hashes':bundle_hashes,'campaign_id':previous['campaign_id'],
        'expected_preparation_digest':expected,'driver_sha256':digest(__file__),
        'closed_hashes':{str(p):digest(p) for p in closed},
        'limitations':['one seed, exposed historical training only','warm raw LRU history may differ from old cold search; not a randomized speed or discovery comparison',
            'old failed statistical candidates remain disconnected; no automatic admission/export/Q3Q4/2026']}
    write_artifact(output/'design.json',design,immutable=True);(output/'design.json').chmod(0o444)
    runtime=output/'runtime';create_runtime_snapshot(source,runtime,output/'design.json')
    dst=runtime/'scripts/run_ga_warm_training.py';dst.parent.mkdir(exist_ok=True);shutil.copyfile(__file__,dst);dst.chmod(0o444)
    assert _inventory(runtime)==core and _inventory(ROOT)==core and digest(dst)==design['driver_sha256']
    verify_inputs(inputs,design['input_manifest_sha256'])
    write_artifact(output/'prepared.json',{'status':'prepared','design_sha256':digest(output/'design.json'),
        'input_files':len(copied['files']),'bundle_files':len(bundle_hashes),'core_identical_to_verified_parent':True,
        'physical_calls':0},immutable=True)


def worker(design_path):
    from Genetic_Algorithm import baseline_protocol as protocol,search_budget
    from Genetic_Algorithm.temporal import calibrate_state_risk
    design=read_verified_manifest(design_path);runtime=verify_runtime_snapshot(ROOT)
    cap={FULL_KIND:128,SMOKE_KIND:SMOKE_CAP}.get(design['kind'])
    if cap is None or design['physical_cap']!=cap or design['search_cap']!=cap or design['preparation_physical_cap']!=0:
        raise ValueError('wrong frozen training scope')
    if _inventory(ROOT)!=design['core_hashes'] or digest(__file__)!=design['driver_sha256']:
        raise ValueError('private runtime/driver changed')
    cfg=experiment_config(ROOT)
    if canonical(asdict(cfg))!=design['config']:raise ValueError('configuration changed')
    verify_inputs(design['inputs'],design['input_manifest_sha256'])
    if inventory_files(Path(design['bundle_dir']))!=design['bundle_hashes']:raise ValueError('bundle changed')
    out=Path(design['run_dir'])/'worker';out.mkdir(parents=True,exist_ok=False)
    write_artifact(out/'started.json',{'at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),
        'runtime_sha256':runtime['sha256']},immutable=True)
    start=perf_counter();guard=PhysicalGuard(cap);timings=[]
    real_physical=search_budget.run_accounted_backtest;real_search=protocol.search
    def physical(data,function,*args,**kwargs):
        budget=search_budget.current_budget()
        if budget is not None and (budget.data is not data or data.stage!=cfg.research_stage_plan.training_stage):
            raise FrozenScopeViolation('account data/stage differs from frozen training budget')
        guard.before(budget)
        write_artifact(out/'physical_progress.json',{'phase':'search_call_start','started_search_calls':guard.calls,
            'at':datetime.now(timezone.utc).isoformat(),'budget':budget.report()})
        result=real_physical(data,function,*args,**kwargs)
        write_artifact(out/'physical_progress.json',{'phase':'search_call_complete','completed_search_calls':guard.calls,
            'at':datetime.now(timezone.utc).isoformat(),'budget':budget.report()})
        return result
    def measured_search(data,config,**kwargs):
        previous=kwargs.pop('progress_callback',None);begin=perf_counter()
        def progress(log):
            if log.get('phase')=='fixed_baselines':
                budget=search_budget.current_budget()
                actual=check_preparation(data,budget,design['expected_preparation_digest'])
                guard.preparation_verified=True
                write_artifact(out/'preparation_checkpoint.json',{'status':'verified','economic_digest':actual,
                    'elapsed_search_entry_seconds':perf_counter()-begin,'budget':budget.report(),
                    'baseline_count':len(data.baseline_evidence['fixed_ids']),'physical_calls':0},immutable=True)
            if previous:previous(log)
        result=real_search(data,config,progress_callback=progress,**kwargs)
        timings.append(perf_counter()-begin);return result
    protocol.search=measured_search;search_budget.run_accounted_backtest=physical
    try:
        calibration=calibrate_state_risk(cfg);write_artifact(out/'state_risk_calibration.json',calibration,immutable=True)
        if calibration['status']!='passed':raise ValueError('state-risk calibration failed; no market accounts')
        with preparation_account_bundle(design['bundle_dir'],campaign_id=design['campaign_id'],run_id=str(out)):
            protocol.run_baseline_protocol(Path(design['inputs'])/'crypto_quant.h5',out/'training',cfg,
                first_outer=cfg.research_stage_plan.independent_start,last_outer=cfg.research_stage_plan.independent_end,
                diagnostic_repeats=0,search_configs={'genetic_s42001':cfg},record_training_telemetry=True,
                stop_after_training=True,total_backtest_limit=cap)
        observed=read_verified_manifest(out/'training/controls_01/observed_genetic_s42001.json')
        research=observed['research'];budget=research['backtest_budget']
        if not guard.preparation_verified or budget['preparation_used']!=0 or budget['used']!=guard.calls or guard.calls>cap:
            raise ValueError('physical/checkpoint accounting mismatch')
        if budget['telemetry']['physical_calls_started']!=guard.calls or not budget['telemetry']['complete']:
            raise ValueError('incomplete telemetry')
        if inventory_files(Path(design['bundle_dir']))!=design['bundle_hashes']:
            raise ValueError('read-only inherited preparation packet was modified')
        verify_inputs(design['inputs'],design['input_manifest_sha256']);verify_runtime_snapshot(ROOT)
        for p,sha in design['closed_hashes'].items():
            if digest(p)!=sha:raise ValueError('closed history changed')
        ids={v.get('behavior_account_id') for v in observed['fitness'].values()}-{None,''}
        positions={v.get('position_membership_id') for v in observed['fitness'].values()}-{None,''}
        write_artifact(out/'performance.json',{'status':'training_complete','worker_seconds':perf_counter()-start,
            'search_entry_seconds':timings,'preparation_checkpoint_verified':True,'budget':budget,
            'evaluations':observed['evaluations'],'generation_records':len(observed['generations']),
            'certified_count':len(observed['candidates']),'pending_count':len(observed['pending_candidates']),
            'distinct_behavior_account_ids':sorted(ids),'distinct_position_membership_ids':sorted(positions),
            'feedback':research.get('feedback_schedule'),'cycle_budget':research.get('research_cycle_budget'),
            'strategy':research.get('search_strategy'),'new_diagnostic_label_queries':0,
            'screen_or_joint_outcomes_loaded':False,'uses_2026':False,'automatic_export_or_admission':False},immutable=True)
    except BaseException as exc:
        write_artifact(out/'failure.json',{'error':str(exc),'type':type(exc).__name__,'search_calls_started':guard.calls,
            'preparation_verified':guard.preparation_verified,'no_retry':True,'at':datetime.now(timezone.utc).isoformat()},immutable=True)
        raise
    finally:
        protocol.search=real_search;search_budget.run_accounted_backtest=real_physical


def review(output):
    design=read_verified_manifest(output/'design.json');out=output/'worker'
    report=read_verified_manifest(out/'performance.json');budget=report['budget']
    checkpoint=read_verified_manifest(out/'preparation_checkpoint.json')
    observed=read_verified_manifest(out/'training/controls_01/observed_genetic_s42001.json')
    events=[json.loads(line) for line in (out/'training/controls_01/observed_genetic_s42001.telemetry.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['event']=='call_start'];ends=[r for r in events if r['event']=='call_end'];charges=[r for r in events if r['event']=='budget_charge']
    cap=design['search_cap']
    assert len(starts)==len(ends)==len(charges)==budget['used']==budget['actual_calls']<=cap
    if design['kind']==SMOKE_KIND:
        assert starts and budget['total_limit']==cap
    assert all(r['phase']=='search' for r in starts+ends+charges) and all(r['outcome']=='returned' for r in ends)
    assert budget['preparation_used']==0 and budget['telemetry']['complete']
    assert checkpoint['economic_digest']==design['expected_preparation_digest'] and checkpoint['baseline_count']==116
    assert checkpoint['budget']['preparation_bundle_reuse']['misses']==0
    assert checkpoint['budget']['preparation_bundle_reuse']['stores']==0
    assert inventory_files(Path(design['bundle_dir']))==design['bundle_hashes']
    verify_inputs(design['inputs'],design['input_manifest_sha256']);verify_runtime_snapshot(output/'runtime')
    assert _inventory(output/'runtime')==design['core_hashes']
    assert digest(output/'runtime/scripts/run_ga_warm_training.py')==design['driver_sha256']
    for p,sha in design['closed_hashes'].items():assert digest(p)==sha
    cycle=report.get('cycle_budget') or {};feedback=report.get('feedback') or {}
    assert sum(budget['calls_by_category'].values())==budget['actual_calls']
    assert sum(budget['preparation_calls_by_category'].values())==0
    assert feedback['pending_at_end']==0
    assert cycle['held_calls']==0 and cycle['incomplete_cohorts']==0 and not cycle['pending']
    assert cycle['real_search_calls']==budget['used'] and cycle['actual_calls']<=budget['used']
    assert budget['preparation_bundle_reuse']==checkpoint['budget']['preparation_bundle_reuse']
    write_artifact(output/'verification.json',{'status':'passed','at':datetime.now(timezone.utc).isoformat(),
        'preparation_physical_calls':0,'search_physical_calls':len(starts),'search_limit':cap,
        'preparation_economic_evidence_equal':True,'inherited_bundle_unchanged':True,
        'input_and_core_hashes_verified':True,'certified_count':len(observed['candidates']),
        'pending_count':len(observed['pending_candidates']),
        'feedback_report':feedback,'cycle_report':cycle,'strategy':report['strategy'],
        'search_superiority_or_market_profit_proved':False,'new_diagnostic_label_queries':0,
        'independent_validation_executed':False,'uses_2026':False,
        'report_sha256':digest(out/'performance.json'),'design_sha256':digest(output/'design.json')},immutable=True)
    return report


def execute(output,session):
    design=read_verified_manifest(output/'design.json');prepared=read_verified_manifest(output/'prepared.json')
    if digest(__file__)!=design['driver_sha256'] or digest(output/'design.json')!=prepared['design_sha256']:
        raise ValueError('driver/design changed')
    write_artifact(output/'execution_started.json',{'at':datetime.now(timezone.utc).isoformat(),'session':session},immutable=True)
    pointer={'kind':design['kind'],'status':'running','run_dir':str(output),'tmux_session':session,
        'started_at':datetime.now(timezone.utc).isoformat(),'search_cap':design['search_cap'],'preparation_cap':0,
        'progress':str(output/'worker/training/progress.json'),'physical_progress':str(output/'worker/physical_progress.json')}
    def update(**values):
        pointer.update(values)
        for name in ('/tmp/ga_current_training_latest.json','/tmp/ga_warm_training_latest.json'):
            p=Path(name);temp=p.with_suffix('.tmp');temp.write_text(json.dumps(pointer,ensure_ascii=False,indent=2)+'\n');temp.replace(p)
    update();runtime=output/'runtime'
    env={**os.environ,'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1',
        **{n:'1' for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}
    try:
        command=[sys.executable,'-u','-B',str(runtime/'scripts/run_ga_warm_training.py'),'worker','--output',str(output)]
        with (output/'console.log').open('x') as log:result=subprocess.run(command,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
        write_artifact(output/'worker_exit.json',{'exit_code':result.returncode},immutable=True)
        if result.returncode:raise RuntimeError('worker failed; preserve and stop without retry')
        report=review(output)
        text=(f"准备包训练入口验收通过。准备真实调用 0 次，搜索 {report['budget']['used']}/{design['search_cap']} 次。"
              f"训练认证 {report['certified_count']} 项，待状态验证 {report['pending_count']} 项。")
        if design['kind']==FULL_KIND:
            with (ROOT/'docs/ga_warm_preparation_training_20261103.md').open('a') as f:
                f.write('\n\n## 完成结果\n\n'+text+'\n\n[独立核验](../Genetic_Algorithm/runs/'+output.name+'/verification.json)。\n')
        write_artifact(output/'completion.json',{'status':'complete_verified','at':datetime.now(timezone.utc).isoformat(),
            'verification_sha256':digest(output/'verification.json'),'report_sha256':digest(output/'worker/performance.json'),
            'summary':text,'new_diagnostic_label_queries':0,'uses_2026':False},immutable=True)
        update(status='training_complete_verified',exit_code=0,completed_at=datetime.now(timezone.utc).isoformat(),
            search_calls=report['budget']['used'],preparation_calls=0,certified_count=report['certified_count'],pending_count=report['pending_count'])
    except BaseException as exc:
        text='准备包训练失败并停止。'+str(exc)
        write_artifact(output/'failure.json',{'error':str(exc),'type':type(exc).__name__,'no_retry':True},immutable=True)
        update(status='failed',exit_code=1,error=str(exc));raise
    finally:
        if design['kind']==SMOKE_KIND:
            status=ROOT/'Genetic_Algorithm/PROJECT_STATUS.md'
            heading,remainder=status.read_text().split('\n\n',1)
            receipt='completion.json' if pointer['status']=='training_complete_verified' else 'failure.json'
            at=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M（Asia/Shanghai）')
            status.write_text(f'{heading}\n\n{at} {text} [运行收据](runs/{output.name}/{receipt})\n\n{remainder}')
        else:
            status=ROOT/'Genetic_Algorithm/PROJECT_STATUS.md';s=status.read_text();a=s.index('更新日期：');b=s.index('\n',a)
            s=s[:a]+'更新日期：2026-11-03（Asia/Shanghai；准备包完整训练已关闭）。'+text+s[b:]
            marker='当前运行：[准备包完整训练]'
            if marker in s:
                a=s.index(marker);b=s.index('\n\n',a)
                s=s[:a]+'当前完成：[准备包完整训练](../docs/ga_warm_preparation_training_20261103.md)。'+text+s[b:]
            status.write_text(s)
            with (ROOT/'docs/ga_efficiency_robust_factor_tasks.md').open('a') as f:f.write('\n\n准备包完整训练关闭：'+text+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','execute','worker','review'))
    p.add_argument('--output',required=True,type=Path);p.add_argument('--parent',type=Path)
    p.add_argument('--short-search',action='store_true',help='Use a verified current cold/warm parent with a 24-call search cap')
    p.add_argument('--session',default='ga_warm_training_20261103');a=p.parse_args();output=a.output.resolve()
    if a.action=='prepare':prepare(output,a.parent.resolve(),short_search=a.short_search)
    elif a.action=='execute':execute(output,a.session)
    elif a.action=='worker':worker(ROOT/'launch_config.json')
    else:review(output)
