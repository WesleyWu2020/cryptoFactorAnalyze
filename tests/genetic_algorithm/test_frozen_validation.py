"""Post-search continuation preserves candidates, routes, costs and failures."""
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm import frozen_validation as fv
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
from Genetic_Algorithm.data import Stage


def candidate(op):
    return dict(ast=dict(op=op, children=[], field=None, window=None),
                expression_id=expression_hash(Node(op)), direction=1, score=[1., 1., -1])


@pytest.fixture
def bank_rig(monkeypatch):
    from Genetic_Algorithm import cost_fitness, walk_forward
    from Genetic_Algorithm.daily_intraday import evaluator
    stage = Stage('walk_forward_promotion', pd.Timestamp('2025-10-01'), pd.Timestamp('2025-12-31'))
    dates = pd.date_range('2025-10-04', periods=88)
    frame = pd.DataFrame(1., index=dates, columns=['a'])
    data = SimpleNamespace(stage=stage, features={}, eligible=frame.notna(), opens=frame,
                           fingerprint='final-data', audit={'accounting_fingerprint': 'same-costs'})
    a, b, anchor = candidate('return_1d'), candidate('quote_volume'), candidate('close')
    bank = dict(sha256='bank', training_context={'frozen': True}, entries={
        'independent': dict(candidate=a, anchor=None, arms=['ga'], qualification=dict(
            route='independent', increment_required=False, status='frozen')),
        'replacement': dict(candidate=b, anchor=anchor, arms=['ga', 'random'], qualification=dict(
            route='replacement', increment_required=True, status='frozen'))})
    screen = dict(sha256='screen', records={'independent': {'status': 'rejected'},
                                           'replacement': {'status': 'accepted'}})
    config = SimpleNamespace(evidence_bootstrap_repeats=999, evidence_block_days=10,
        net_hac_lags=10, evidence_alpha=.05, evidence_seed=1049, min_quarter_days=45,
        baseline_min_daily_improvement=.00001, max_history=100)
    calls = []
    monkeypatch.setattr(evaluator, 'evaluate_tree', lambda *a: frame)
    def dual(values, panel, cfg, direction, start, end):
        calls.append((cfg, direction, start, end))
        return {name: {'returns': pd.Series(.001, index=dates)} for name in ('all_costs', 'trading_net')}
    monkeypatch.setattr(cost_fitness, 'evaluate_dual_window', dual)
    monkeypatch.setattr(walk_forward, '_screen_chronological_candidate', lambda c, d, cfg, ctx:
        dict(status='accepted', reasons=[], original_context=ctx))
    captured = {}
    def gate(accounts, **kwargs):
        captured.update(accounts=accounts, kwargs=kwargs)
        return dict(records={key: dict(passed=True) for key in accounts})
    checker = SimpleNamespace(simultaneous_mean_gate=gate,
                             calibrate_evidence_gate=lambda **kw: {'status': 'passed'})
    return SimpleNamespace(bank=bank, screen=screen, data=data, config=config,
                           checker=checker, calls=calls, captured=captured)


def test_all_frozen_hypotheses_tested_including_screen_failures_and_both_deltas(bank_rig):
    r = bank_rig
    joint, records, accounts = fv.evaluate_bank(r.bank, r.screen, r.data, r.config, r.checker)
    assert len(accounts) == 6 and len(joint['records']) == 6
    assert records['independent']['status'] == 'rejected'
    assert 'precommitted screening quarter rejected candidate' in records['independent']['reasons']
    assert records['replacement']['status'] == 'accepted'
    assert r.captured['kwargs']['minimums'] == {
        'replacement:all_costs:increment': .00001, 'replacement:trading_net:increment': .00001}
    assert len(r.calls) == 3
    assert all(cfg is r.config and direction == 1 for cfg, direction, _, _ in r.calls)
    assert all(v.index.equals(r.data.opens.index) for v in accounts.values())


def test_replacement_with_mismatched_anchor_calendar_fails_closed(bank_rig, monkeypatch):
    from Genetic_Algorithm import cost_fitness
    original = cost_fitness.evaluate_dual_window
    calls = 0
    def dual(*args):
        nonlocal calls
        calls += 1
        result = original(*args)
        if calls == 3:
            result['all_costs']['returns'] = result['all_costs']['returns'].iloc[:-1]
        return result
    monkeypatch.setattr(cost_fitness, 'evaluate_dual_window', dual)
    r = bank_rig
    with pytest.raises(ValueError, match='dates differ'):
        fv.evaluate_bank(r.bank, r.screen, r.data, r.config, r.checker)


@pytest.fixture
def continuation(monkeypatch, tmp_path, bank_rig):
    from Genetic_Algorithm import data, evolution, walk_forward
    from Genetic_Algorithm.daily_intraday import features
    r = bank_rig
    source = tmp_path / 'runs/source'
    source.mkdir(parents=True)
    (source / 'status.txt').write_text('failed\n')
    output = source.parent / 'validation'
    checker = tmp_path / 'checker.py'; checker.write_text('# frozen checker\n')
    holdouts = write_artifact(tmp_path / 'holdouts.json', dict(status='passed',
        kind='synthetic_final_evidence_holdouts_v1', evidence_sha256=fv.digest(checker),
        uses_market_data=False, uses_2026=False,
        settings=dict(alpha=.05, repeats=999, block_days=10, hac_lags=10),
        rows=[dict(passed=True, trials=400)] * 8), immutable=True)
    context = dict(source=source, config=r.config, bank=r.bank, screening=r.screen,
        artifacts={}, runtime={'sha256': 'original-runtime'}, market_plan={'arms': {'ga': {}, 'random': {}}},
        inputs={'files': []}, h5=tmp_path / 'original.h5', stage=SimpleNamespace(independent_stage=r.data.stage))
    monkeypatch.setattr(fv, 'verify_source', lambda s: context)
    monkeypatch.setattr(fv, 'load_checker', lambda p: r.checker)
    loaded = []
    def load(*args, **kwargs):
        loaded.append((args, kwargs))
        return r.data
    def forbidden(*args, **kwargs):
        raise AssertionError('a new search was called')
    monkeypatch.setattr(data, 'load_stage', load)
    monkeypatch.setattr(features, 'stage_fields', lambda cfg: ())
    monkeypatch.setattr(evolution, 'search', forbidden)
    monkeypatch.setattr(walk_forward, 'search', forbidden)
    return SimpleNamespace(rig=r, source=source, output=output, checker=checker,
                           holdouts=holdouts, loaded=loaded, context=context)


@pytest.mark.parametrize('signal_policy', [None, 'closed_bar_quality_v1'])
def test_continuation_completes_without_search_or_original_artifact_mutation(continuation, signal_policy):
    r = continuation
    if signal_policy is not None:
        r.context['market_plan']['signal_eligibility'] = signal_policy
    result = fv.run(r.source, r.output, r.checker, r.holdouts)
    summary = read_verified_manifest(result)
    assert summary['new_search_calls'] == 0 and summary['final_accepted'] == 1
    assert summary['statistical_protocol_changed_after_search']
    assert not summary['unseen_claim_permitted'] and not summary['automatic_export_or_admission']
    assert len(r.loaded) == 1
    args, kwargs = r.loaded[0]
    assert args[1] == r.rig.data.stage
    if signal_policy is None:
        assert 'signal_eligibility' not in kwargs
    else:
        assert kwargs['signal_eligibility'] == signal_policy
    assert (r.source / 'status.txt').read_text() == 'failed\n'
    assert list(r.source.iterdir()) == [r.source / 'status.txt']
    with pytest.raises(ValueError, match='sole-test reservation'):
        fv.run(r.source, r.source.parent / 'second_validation', r.checker, r.holdouts)
    assert len(r.loaded) == 1


def test_calibration_failure_never_loads_final_account_or_reserves_test(continuation):
    r = continuation
    r.rig.checker.calibrate_evidence_gate = lambda **kwargs: dict(status='failed')
    with pytest.raises(ValueError, match='calibration failed'):
        fv.run(r.source, r.output, r.checker, r.holdouts)
    assert not r.loaded
    assert not Path(str(r.source) + '.validation_commitment.json').exists()
    assert (r.source / 'status.txt').read_text() == 'failed\n'


@pytest.mark.parametrize('problem', ['checker', 'holdouts', 'source'])
def test_mismatched_checker_or_changed_frozen_inputs_stop_before_test(continuation, monkeypatch, problem):
    r = continuation
    if problem == 'checker':
        r.checker.write_text('# changed checker')
    elif problem == 'holdouts':
        r.holdouts.write_text('{}')
    else:
        calls = 0
        def changed(source):
            nonlocal calls
            calls += 1
            return dict(r.context, artifacts={} if calls == 1 else {'changed': 'source'})
        monkeypatch.setattr(fv, 'verify_source', changed)
    with pytest.raises(ValueError):
        fv.run(r.source, r.output, r.checker, r.holdouts)
    assert not r.loaded


def test_live_business_runtime_cannot_silently_replace_original_snapshot(tmp_path):
    with pytest.raises(ValueError, match='original frozen business/data runtime'):
        fv.verify_source(tmp_path / 'source')
