"""Separate-process synthetic cold/warm preparation proof; no market data."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.frozen_preparation import preparation_account_bundle
from Genetic_Algorithm.cost_fitness import evaluate_dual_window
from Genetic_Algorithm.search_budget import accounting_budget,backtest_category,backtest_telemetry
from scripts.verify_ga_telemetry import synthetic_case


def result_digest(value):
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,(pd.Series,pd.DataFrame)):
            h.update(pd.util.hash_pandas_object(v,index=True).to_numpy().tobytes())
            h.update(repr((type(v).__name__,v.index.names,getattr(v,'columns',None),getattr(v,'name',None),
                str(v.index.dtype),getattr(v.index,'freqstr',None),getattr(v,'dtypes',None))).encode())
        elif isinstance(v,dict):
            for k in sorted(v):h.update(str(k).encode());visit(v[k])
        else:h.update(repr(v).encode())
    visit(value);return h.hexdigest()


def worker(out,phase):
    data,cfg,values=synthetic_case();cfg.behavior_account_search=False
    with backtest_telemetry(out/(phase+'.jsonl'),arm='synthetic_'+phase,seed=cfg.seed),preparation_account_bundle(
            out/'bundle',campaign_id='synthetic-cold-warm-v1',run_id=phase),accounting_budget(data,4,separate_preparation=True) as budget:
        budget.preparing=True
        with backtest_category('fixed_baselines'):
            result=evaluate_dual_window(values,data,cfg,1,data.stage.start,data.stage.end,include_positions=True)
        report=budget.report()
    write_artifact(out/(phase+'.json'),{'phase':phase,'result_sha256':result_digest(result),'budget':report,
        'synthetic_data_only':True,'pid':os.getpid()},immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=('cold','warm'))
    a=p.parse_args();out=a.output.resolve()
    if a.phase:worker(out,a.phase)
    else:
        out.mkdir(parents=True,exist_ok=False)
        for phase in ('cold','warm'):
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--output',str(out),'--phase',phase],check=True)
        cold=read_verified_manifest(out/'cold.json');warm=read_verified_manifest(out/'warm.json')
        assert cold['pid']!=warm['pid'] and cold['result_sha256']==warm['result_sha256']
        assert cold['budget']['actual_calls']==1 and warm['budget']['actual_calls']==0
        assert warm['budget']['preparation_bundle_reuse']['source_runs']=={'cold':1}
        events=[json.loads(x) for x in (out/'warm.jsonl').read_text().splitlines()]
        assert not any(r['event'] in ('budget_charge','call_start','call_end') for r in events)
        assert any(r['event']=='cache' and r.get('cache_kind')=='frozen_preparation' and r.get('status')=='hit' for r in events)
        write_artifact(out/'verification.json',{'status':'passed','cold_synthetic_calls':1,'warm_synthetic_calls':0,
            'separate_processes':True,'dual_ledgers_metrics_returns_positions_digest_equal':True,
            'origin_physical_call_charged_once':True,'warm_telemetry_no_physical_call':True,
            'market_accounts':0,'market_label_queries':0,'speed_benchmark':False,
            'training_search_or_final_admission_not_cached':True},immutable=True)
        print('separate-process synthetic proof: cold1 warm0, outputs equal; no market calls')
