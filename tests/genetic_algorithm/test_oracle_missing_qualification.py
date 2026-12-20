"""Rejected synthetic oracles cannot acquire an invented qualification route."""
from types import SimpleNamespace

import pytest

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.daily_intraday.expression import Node
from Genetic_Algorithm.evolution import Candidate
from Genetic_Algorithm.diagnostic_experiment import _control_promotion


def failed_oracle():
    diagnostics = {'reasons': ['continuous profit concentration is undefined']}
    c = Candidate(Node('return_1d'), 'oracle', (None, None, -1), False, (), 1)
    return c, {'oracle': diagnostics}


def test_unqualified_rejected_oracle_is_not_tested_without_reading_promotion(monkeypatch):
    import Genetic_Algorithm.diagnostic_experiment as experiment
    monkeypatch.setattr(experiment, '_screen_chronological_candidate',
                        lambda *a: pytest.fail('unqualified oracle read promotion performance'))
    c, diagnostics = failed_oracle()
    cfg = load_config('Genetic_Algorithm/configs/absolute_parameter_3d_library.json')
    result = _control_promotion(SimpleNamespace(), (c,), diagnostics, cfg, {}, allow_unqualified_oracle=True)
    record = result['records']['oracle']
    assert record['status'] == 'not_tested' and not record['diagnostic_passed']
    assert record['qualification_status'] == 'unavailable_after_training_rejection'
    assert not record['independent_evidence'] and not result['business_admission_permitted']


def test_missing_route_in_an_admitted_search_bank_still_fails_closed():
    c, diagnostics = failed_oracle()
    cfg = load_config('Genetic_Algorithm/configs/absolute_parameter_3d_library.json')
    with pytest.raises(ValueError, match='frozen training qualification'):
        _control_promotion(SimpleNamespace(), (c,), diagnostics, cfg, {})


@pytest.mark.parametrize('oracle', [False, True])
def test_existing_qualified_route_keeps_exact_dual_net_hypotheses(monkeypatch, oracle):
    import pandas as pd
    import Genetic_Algorithm.diagnostic_experiment as experiment
    import Genetic_Algorithm.cost_fitness as fitness
    import Genetic_Algorithm.daily_intraday.evaluator as evaluator
    import Genetic_Algorithm.evidence as evidence
    c, diagnostics = failed_oracle()
    diagnostics['oracle']['qualification'] = {'status': 'frozen', 'route': 'independent', 'increment_required': False}
    values = pd.DataFrame(1., index=pd.date_range('2025-04-01', periods=88), columns=['A'])
    data = SimpleNamespace(opens=values, features={}, eligible=values.notna(),
                           stage=SimpleNamespace(start=values.index[0], end=values.index[-1]))
    monkeypatch.setattr(experiment, '_screen_chronological_candidate', lambda *a: {'status': 'accepted', 'reasons': []})
    monkeypatch.setattr(evaluator, 'evaluate_tree', lambda *a: values)
    monkeypatch.setattr(fitness, 'evaluate_dual_window', lambda *a, **kw: {
        k: {'returns': pd.Series(.001, index=values.index)} for k in ('all_costs','trading_net')})
    def joint(accounts, **kw):
        assert set(accounts) == {'oracle:all_costs','oracle:trading_net'}
        return {'records': {k: {'passed': True} for k in accounts}}
    monkeypatch.setattr(evidence, 'simultaneous_mean_gate', joint)
    cfg = load_config('Genetic_Algorithm/configs/absolute_parameter_3d_library.json')
    result = _control_promotion(data, (c,), diagnostics, cfg, {}, allow_unqualified_oracle=oracle)
    assert result['records']['oracle']['diagnostic_passed']


@pytest.mark.parametrize('value', ['bad', 'g'*64, 12, []])
def test_prior_evidence_commitment_is_validated(tmp_path, value):
    import json
    from pathlib import Path
    from Genetic_Algorithm.diagnostic_experiment import load_design
    raw = json.loads(Path('Genetic_Algorithm/configs/route_account_ablation.json').read_text())
    raw['prior_synthetic_evidence_sha256'] = value
    p=tmp_path/'design.json';p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='prior synthetic'):
        load_design(p)
