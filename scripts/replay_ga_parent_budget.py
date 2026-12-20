"""Counterfactual parent-budget eligibility on saved training evidence only."""
from pathlib import Path
from collections import Counter
from dataclasses import replace
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.research import parent_budget_evidence


def replay(root, output):
    root=Path(root).resolve();market=root/'market'
    plan=read_verified_manifest(market/'experiment.json')
    rows=[];hashes={str(market/'experiment.json'):plan['sha256']}
    for arm,raw in plan['arms'].items():
        if raw['search_strategy']!='genetic':continue
        cfg=replace(SearchConfig(**raw),route_aware_parent_budget=True)
        file=market/'controls_01'/f'observed_{arm}.json';data=read_verified_manifest(file)
        hashes[str(file)]=data['sha256'];counts=Counter();records=[]
        for generation in data['generations']:
            for child in generation.get('variation_lineage',[]):
                if not child.get('first_evaluation'):continue
                for identifier,kind in zip(child['parents'],child.get('parent_pool_classes',[])):
                    if kind not in {'research','elite'}:continue
                    counts['recorded_main_contributions']+=1
                    e=parent_budget_evidence(data['fitness'][identifier],cfg)
                    counts['main_eligible' if e['main_budget_eligible'] else 'repair_only']+=1
                    counts.update(e['reasons'])
                    records.append({'generation':generation['generation'],'child':child['child'],
                        'parent':identifier,'recorded_class':kind,'new_budget_evidence':e})
        rows.append({'arm':arm,'counts':dict(counts),'contributions':records})
    totals=dict(sum((Counter(r['counts']) for r in rows),Counter()))
    assert totals.get('recorded_main_contributions',0)==totals.get('main_eligible',0)+totals.get('repair_only',0)
    return write_artifact(output,{'kind':'parent_budget_training_evidence_counterfactual_v1',
        'source_run':str(root),'artifacts':hashes,'rows':rows,'totals':totals,'uses_2026':False,
        'validation_outcomes_loaded':False,'search_trajectory_replayed':False,
        'scope':'recorded main-parent contributions and saved final training evidence; not distinct parents, actual freed calls, or predicted returns'},immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(replay(a.run_dir,a.output),flush=True)
