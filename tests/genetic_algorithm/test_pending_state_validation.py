from copy import deepcopy
from dataclasses import replace

import pytest

from Genetic_Algorithm.cli import load_config
from Genetic_Algorithm.temporal import pending_state_evidence, pending_regime_evidence
from Genetic_Algorithm.diagnostic_experiment import load_design, state_validation_calibration


def config():
    return load_config('Genetic_Algorithm/configs/pending_state_calibration_3d_library.json')


def record():
    state = dict(full_state_coverage=True, coverage_insufficient=False,
                 confirmed_loss_cells=[], admission_status='unverified')
    return dict(absolute_quality=1., exploration_validity_passed=True,
        temporal_state=deepcopy(state), training_parameter_stability=dict(
            applicable=True, absolute_stability_status='passed', variant_count=2,
            neighbor_state_stability_status='unverified',
            variants=[{'temporal_state': deepcopy(state)} for _ in range(2)]))


def accepts(r, reasons=('training neighboring time/state evidence unverified',), score=(1.,)):
    return pending_state_evidence(r, reasons, score, config())


def test_uncertain_profit_can_queue_but_is_never_certified():
    r=record()
    assert accepts(r)
    assert r['temporal_state']['admission_status']=='unverified'
    assert not pending_state_evidence(r, (), (1.,), replace(config(), pending_state_validation_limit=0))


@pytest.mark.parametrize('reason', ['training candidate too similar to fixed reference',
    'replacement lacks paired dual-ledger improvement', 'training worst quarter loss exceeds limit',
    'training neighboring parameters lack positive net stability', 'unknown new veto'])
def test_no_other_veto_is_suppressed(reason):
    assert not accepts(record(), (reason,))


@pytest.mark.parametrize('change', [dict(full_state_coverage=False),
    dict(coverage_insufficient=True), dict(confirmed_loss_cells=['loss']), dict(admission_status='failed')])
@pytest.mark.parametrize('neighbor', [False, True])
def test_missing_or_failed_state_never_enters(change, neighbor):
    r=record(); target=r['training_parameter_stability']['variants'][0]['temporal_state'] if neighbor else r['temporal_state']
    target.update(change)
    assert not accepts(r)


@pytest.mark.parametrize('value', [None, 0., -1., float('nan'), float('inf')])
def test_positive_finite_base_and_plateau_required(value):
    r=record();r['absolute_quality']=value
    assert not accepts(r)
    assert not accepts(record(),score=(value,))


def test_unchecked_parameters_and_missing_variants_rejected():
    r=record();r['training_parameter_stability']={}
    assert not accepts(r)
    r=record();r['training_parameter_stability']['variants'].pop()
    assert not accepts(r)


def test_full_window_state_gate_still_binding():
    r=dict(training_regimes={'status':'passed'}, temporal_state=record()['temporal_state'],status='unverified')
    assert pending_regime_evidence(r)
    r['training_regimes']['status']='failed'
    assert not pending_regime_evidence(r)
    assert not pending_regime_evidence({})


def test_calibration_configuration_does_not_enable_market():
    design,c=load_design('Genetic_Algorithm/configs/pending_state_calibration_experiment.json')
    assert design['synthetic_only'] and c.pending_state_validation_limit==3
    assert c.training_min_state_days==45 and c.temporal_state_min_days==30
    assert c.temporal_state_min_blocks==2
    assert load_config('Genetic_Algorithm/configs/explicit_calendar_progress_3d_library.json').pending_state_validation_limit==0
    with pytest.raises(ValueError):replace(c,pending_state_validation_limit=True)
    with pytest.raises(ValueError):replace(c,pending_state_validation_limit=c.validation_limit+1)
    with pytest.raises(ValueError):replace(c,state_risk_separation=False)


def test_three_zero_signal_runs_do_not_certify_five_percent_error_control():
    rows=[dict(strength=0, search_independent_pass_count=0,search_pipeline_pass_count=0) for _ in range(3)]
    report=state_validation_calibration(rows)
    assert report['by_signal_strength']['0']['wilson_95_interval'][1]>.5
    assert not report['automatic_market_enablement']


def test_pipeline_screen_failure_is_not_detection():
    report=state_validation_calibration([dict(strength=.003,search_independent_pass_count=3,search_pipeline_pass_count=0)])
    assert report['by_signal_strength']['0.003']['runs_with_pass']==0

from test_explicit_calendar_protocol import rig


def test_pending_bank_is_separate_frozen_and_in_joint_family(rig, monkeypatch):
    from Genetic_Algorithm import baseline_protocol as bp
    from Genetic_Algorithm.artifacts import read_verified_manifest
    run,root,events,calls,candidates,state=rig
    original_search=bp.search
    original_run=bp.run_baseline_protocol
    def search(*args,**kwargs):
        result=original_search(*args,**kwargs)
        return replace(result,candidates=result.candidates[1:],
            pending_candidates=(replace(result.candidates[0],eligible=False),))
    def protocol(h5,root,base,**kwargs):
        base=replace(base,pending_state_validation_limit=1)
        kwargs['search_configs']={k:replace(v,pending_state_validation_limit=1)
                                  for k,v in kwargs['search_configs'].items()}
        return original_run(h5,root,base,**kwargs)
    monkeypatch.setattr(bp,'search',search)
    monkeypatch.setattr(bp,'run_baseline_protocol',protocol)
    run()
    bank=read_verified_manifest(root/'controls_01/candidate_bank.json')
    assert {e['training_certification'] for e in bank['entries'].values()}=={'certified','pending_state_profit'}
    assert len(calls)==1 and len(calls[0][0])==4
    gate=read_verified_manifest(root/'controls_01/independent_gate.json')
    pending=next(v for k,v in gate['records'].items() if k.startswith(candidates[0].expression_id))
    assert pending['status']=='rejected'
    assert 'screening quarter rejected' in ' '.join(pending['reasons'])


@pytest.mark.parametrize('design_name,expected_controls', [
    ('pending_state_calibration_experiment.json',12), ('pending_state_expanded_experiment.json',140),
    ('discovery_cycles_experiment.json',108), ('cold_start_discovery_experiment.json',48)])
def test_synthetic_only_suite_completes_without_market_or_certification(monkeypatch,tmp_path,design_name,expected_controls):
    from Genetic_Algorithm import diagnostic_experiment as suite, diagnostic_controls as dc
    from Genetic_Algorithm import runtime_snapshot, data, temporal
    from Genetic_Algorithm.artifacts import write_artifact,read_verified_manifest
    from Genetic_Algorithm.evolution import Candidate,SearchResult
    from Genetic_Algorithm.daily_intraday.expression import expression_hash
    from test_synthetic_suite_preflight import calendar
    design_path='Genetic_Algorithm/configs/'+design_name
    design,base=load_design(design_path)
    source=tmp_path/'inputs';root=tmp_path/'run'
    write_artifact(source/'snapshot.json',{'snapshot_stats':{}},immutable=True)
    monkeypatch.setattr(runtime_snapshot,'verify_runtime_snapshot',lambda *a:{'sha256':'runtime'})
    monkeypatch.setattr(suite,'_chronological_source_snapshot',lambda *a:{})
    monkeypatch.setattr(suite,'training_coverage_plan',lambda *a:{'certification_feasible':True})
    monkeypatch.setattr(temporal,'calibrate_state_risk',lambda *a:{'status':'passed'})
    monkeypatch.setattr(data,'load_stage',lambda *a,**kw:calendar(base))
    monkeypatch.setattr(suite,'synthetic_coverage_plan',lambda *a,**kw:{'controls':[], 'certification_feasible':True})
    monkeypatch.setattr(dc,'make_synthetic_stage',lambda template,spec:replace(template,audit={'spec':spec}))
    monkeypatch.setattr(dc,'cutoff_consistency',lambda *a:{'passed':True})
    def search(world,cfg,**kwargs):
        tree=dc.oracle_tree(world.audit['spec']);identifier=expression_hash(tree)
        return SearchResult((),(),1,fitness_diagnostics={identifier:{}},
            research_diagnostics={'backtest_budget':{'calls_by_category':{'fixed_baselines':1}}},
            pending_candidates=(Candidate(tree,identifier,(1.,),False,direction=1),))
    def oracle(world,cfg):
        tree=dc.oracle_tree(world.audit['spec']);identifier=expression_hash(tree)
        return dict(expression_id=identifier,direction=1,score=[1.],diagnostics={},
            admission_checks={'base_passed':True},training_admission_passed=bool(design.get('cold_start_comparison')),
            pending_state_validation=not design.get('cold_start_comparison'))
    monkeypatch.setattr(suite,'search',search)
    monkeypatch.setattr(dc,'evaluate_oracle',oracle)
    from Genetic_Algorithm import cost_fitness
    monkeypatch.setattr(cost_fitness,'training_regime_context',lambda *a:{'thresholds':{}})
    monkeypatch.setattr(suite,'_screen_chronological_candidate',lambda *a:{'status':'rejected','reasons':['screen fail']})
    counts=[]
    def promotion(world,candidates,*a,**kw):
        counts.append(len(candidates))
        return {'records':{c.expression_id:{'diagnostic_passed':True} for c in candidates}}
    monkeypatch.setattr(suite,'_control_promotion',promotion)
    from Genetic_Algorithm import baseline_protocol
    monkeypatch.setattr(baseline_protocol,'run_baseline_protocol',lambda *a,**kw:pytest.fail('market must not start'))
    assert suite.run_experiment(source/'crypto_quant.h5',root,design_path)==root
    assert (root/'status.txt').read_text().strip()=='complete'
    summary=read_verified_manifest(root/'summary.json')
    assert summary['market_search_started'] is False
    assert len(counts)==2*expected_controls and all(n==1 for n in counts)
    import json
    report=json.loads((root/'synthetic_summary.json').read_text())
    assert len(report['controls'])==expected_controls
    assert all(r['pending_state_count']==1 and r['search_pipeline_pass_count']==0 for r in report['controls'])
    assert all(r['oracle_independent_passed'] and not r['oracle_pipeline_passed'] for r in report['controls'])
    calibration=summary['state_validation_calibration']
    groups=calibration.get('groups',calibration.get('arms',{'single':calibration}))
    assert all(v['runs_with_pass']==0 for arm in groups.values() for v in arm['by_signal_strength'].values())
