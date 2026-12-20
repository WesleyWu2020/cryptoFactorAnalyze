from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm import pressure_diagnostic as diagnostic
from factor_common.research.evidence import _ridge_predictions, block_interval
from scripts.check_ga_pressure_support import diagnostic_contract
from scripts.verify_ga_pressure_diagnostic import synthetic_case


@pytest.fixture(scope='module')
def outcomes():
    return {name: diagnostic.diagnose(*synthetic_case(name), diagnostic_contract())
            for name in ('supported', 'less_negative', 'reversed', 'no_interaction', 'momentum_only')}


def test_positive_interaction_is_supported_without_investment_admission(outcomes):
    summary = outcomes['supported']['summary']
    assert summary['status'] == 'SUPPORTED'
    assert all(s['interval'][0] > 0 and s['support_passed'] for s in summary['statistics'].values())
    assert summary['decision_class'] == 'DIAGNOSTIC_ONLY'
    assert not summary['new_factor_certified']
    assert summary['search_correction']['status'] == 'UNAVAILABLE'


def test_less_negative_is_not_positive_mechanism_support(outcomes):
    summary = outcomes['less_negative']['summary']
    assert summary['statistics']['response_state_contrast']['interval'][0] > 0
    assert summary['statistics']['aligned_response']['interval'][1] < 0
    assert summary['status'] == 'CONTRADICTED'


@pytest.mark.parametrize('case', ['reversed', 'no_interaction', 'momentum_only'])
def test_competing_cases_do_not_support_specific_positive_prediction(outcomes, case):
    assert outcomes[case]['summary']['status'] != 'SUPPORTED'


def test_purge_and_prediction_dates_are_exact(outcomes):
    result = outcomes['supported']
    for fold in result['folds']:
        assert fold['status'] == 'SCORED'
        assert pd.Timestamp(fold['max_train_exit']) < pd.Timestamp(fold['prediction_start'])
        assert pd.Timestamp(fold['max_train_signal']) + pd.Timedelta(days=4) == pd.Timestamp(fold['max_train_exit'])
        assert fold['n_train_dates'] >= 60 and fold['n_train_cells'] >= 600
        assert fold['weight_sum'] == pytest.approx(1.)
        assert fold['fit']['scale_floor'] == 0.
    assert result['daily_losses'].index[0] == pd.Timestamp('2024-10-01')
    assert result['daily_losses'].index[-1] == pd.Timestamp('2025-06-26')
    assert result['daily_losses'].index.equals(pd.date_range('2024-10-01', '2025-06-26'))


def test_unmatured_and_future_labels_cannot_change_october_fit_or_predictions(outcomes):
    panels, target = synthetic_case()
    target.loc['2024-09-27':'2024-10-31'] *= -1
    changed = diagnostic.diagnose(panels, target, diagnostic_contract())
    before, after = [x['predictions'].query("date >= '2024-10-01' and date <= '2024-10-31'")
                     for x in (outcomes['supported'], changed)]
    pd.testing.assert_frame_equal(before[['baseline_prediction', 'augmented_prediction']],
                                  after[['baseline_prediction', 'augmented_prediction']], check_exact=True)
    assert before.target_rank.tolist() != after.target_rank.tolist()
    assert outcomes['supported']['folds'][0]['fit'] == changed['folds'][0]['fit']
    assert outcomes['supported']['folds'][3]['fit'] != changed['folds'][3]['fit']


def test_label_attrition_zeros_missing_and_pit_are_common_to_all_comparisons():
    panels, target = synthetic_case()
    date = target.index[10]
    target.loc[date, 'S00'] = np.inf
    panels['pressure'].loc[date, 'S01'] = 0
    panels['response'].loc[date, 'S02'] = np.nan
    panels['quality'].loc[date, 'S03'] = False
    panels['pit'].loc[date, 'S04'] = False
    before = {k: v.copy() for k, v in panels.items()}
    result = diagnostic.diagnose(panels, target, diagnostic_contract())
    row = result['support'].loc[date]
    assert row.no_label_assets == 46 and row.with_label_assets == row.paired_assets == 45
    assert row.excluded_nonfinite_labels == 1
    for name in panels:
        pd.testing.assert_frame_equal(before[name], panels[name])


@pytest.mark.parametrize('failure', ['state_empty', 'state_short', 'constant_x', 'constant_y', 'quarter_missing'])
def test_low_support_never_becomes_evidence_against_mechanism(failure):
    panels, target = synthetic_case()
    if failure == 'state_empty': panels['pressure'][:] = panels['response'].apply(np.sign) * .5
    if failure == 'state_short': panels['pit'].iloc[:, 4:25] = False
    if failure == 'constant_x': panels['response20'].iloc[:, :25] = 1.
    if failure == 'constant_y': target[:] = 1.
    if failure == 'quarter_missing': target.loc['2024-07-01':'2024-09-30'] = np.nan
    result = diagnostic.diagnose(panels, target, diagnostic_contract())
    assert result['summary']['status'] == 'INCONCLUSIVE'
    assert not result['summary']['statistics']['response_state_contrast']['support_passed']
    assert len(result['daily_slopes']) == 361


def test_inference_reuses_full_calendar_and_family_adjustment(monkeypatch, outcomes):
    design = diagnostic_contract()
    seq = outcomes['supported']['daily_slopes'].response_state_contrast.copy()
    seq.iloc[10:50] = np.nan
    calls = []
    def wrapped(sequence, **kwargs):
        calls.append((sequence.copy(), kwargs))
        return block_interval(sequence, **kwargs)
    monkeypatch.setattr(diagnostic, 'block_interval', wrapped)
    result = diagnostic._statistic(seq, design, min_dates=180, min_quarter_dates=40)
    assert len(calls[0][0]) == 361 and calls[0][0].isna().sum() == 40
    assert calls[0][1]['alpha'] == pytest.approx(.05 / 3)
    assert result['interval'] == block_interval(seq, repeats=999, block_days=10, alpha=.05 / 3, seed=42001)


def test_failed_bootstrap_is_unavailable_without_redraw(monkeypatch, outcomes):
    calls = []
    def failed(*args, **kwargs):
        calls.append(1)
        return None
    monkeypatch.setattr(diagnostic, 'block_interval', failed)
    seq = outcomes['supported']['daily_slopes'].response_state_contrast
    result = diagnostic._statistic(seq, diagnostic_contract(), min_dates=180, min_quarter_dates=40)
    assert result['status'] == 'UNAVAILABLE' and calls == [1]


@pytest.mark.parametrize('key', ['direction', 'label_support', 'inference', 'incremental'])
def test_frozen_contract_cannot_silently_change(key):
    design = deepcopy(diagnostic_contract())
    design[key] = None
    with pytest.raises(ValueError, match='contract changed'):
        diagnostic.validate_design(design)


def test_axes_and_unknown_membership_rejected_before_fitting():
    panels, target = synthetic_case()
    with pytest.raises(ValueError, match='complete frozen signal calendar'):
        diagnostic.diagnose(panels, target.iloc[1:], diagnostic_contract())
    panels['pit'] = panels['pit'].astype(float)
    with pytest.raises(ValueError, match='boolean'):
        diagnostic.diagnose(panels, target, diagnostic_contract())


def test_ridge_intercept_and_training_only_scaling():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(100, 4))
    x[:, 1] = 1.
    weights = np.full(100, .01)
    pred, fit = _ridge_predictions(x, np.full(100, 7.), np.full((3, 4), 1e9), weights, 1., scale_floor=0.)
    assert fit['scales'][1] == 1.
    assert np.allclose(pred, 7.)
    other, changed = _ridge_predictions(x, np.full(100, 7.), np.full((3, 4), -1e9), weights, 1., scale_floor=0.)
    assert fit == changed
    assert np.allclose(other, 7.)


def test_query_reservation_is_global_to_design_and_never_retried(tmp_path):
    from scripts.run_ga_pressure_diagnostic import reserve_query
    from Genetic_Algorithm.artifacts import read_verified_manifest
    path = reserve_query(tmp_path / 'registry', 'same-design', 'plan-a', tmp_path / 'run-a')
    with pytest.raises(FileExistsError):
        reserve_query(tmp_path / 'registry', 'same-design', 'plan-b', tmp_path / 'run-b')
    assert read_verified_manifest(path)['plan_sha256'] == 'plan-a'


def test_frozen_file_guard_rejects_hardlinks_and_byte_changes(tmp_path):
    import os
    from scripts.run_ga_pressure_diagnostic import check_file, digest
    path = tmp_path / 'input.bin'
    path.write_bytes(b'original')
    sha = digest(path)
    path.chmod(0o444)
    check_file(path, sha, private=True)
    os.link(path, tmp_path / 'alias')
    with pytest.raises(ValueError, match='changed'):
        check_file(path, sha, private=True)
    (tmp_path / 'alias').unlink()
    path.chmod(0o644)
    path.write_bytes(b'modified')
    path.chmod(0o444)
    with pytest.raises(ValueError, match='changed'):
        check_file(path, sha, private=True)


def test_cli_has_no_implicit_label_execution(tmp_path):
    import subprocess
    import sys
    result = subprocess.run([sys.executable, '-B', 'scripts/run_ga_pressure_diagnostic.py', '--plan', str(tmp_path / 'absent.json')],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert '--prepare --execute-label-query' in result.stderr or '--execute-label-query' in result.stderr
    assert not list(tmp_path.iterdir())


def test_formal_labels_use_next_open_and_three_day_maturity():
    from factor_common.labels import make_labels
    opens = pd.DataFrame({'S': np.arange(1., 11.)}, index=pd.date_range('2025-06-21', periods=10))
    labels = make_labels(opens, 3)
    assert labels.loc['2025-06-21', 'S'] == 5. / 2. - 1
    assert labels.loc['2025-06-26', 'S'] == 10. / 7. - 1
    assert labels.loc['2025-06-27':].isna().all().all()


def test_fresh_private_worker_runs_once_on_offline_h5_only(gp_h5, tmp_path):
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
    from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot, verify_runtime_snapshot
    from scripts.run_ga_pressure_diagnostic import digest
    output = tmp_path / 'offline_worker'
    output.mkdir()
    design_path = output / 'diagnostic_design.json'
    write_artifact(design_path, diagnostic_contract(), immutable=True)
    design = read_verified_manifest(design_path)
    runtime = Path(str(output) + '.runtime')
    create_runtime_snapshot(Path.cwd(), runtime, design_path)
    runtime_sha = verify_runtime_snapshot(runtime)['sha256']
    panels, _ = synthetic_case()
    files = {}
    (output / 'signals').mkdir()
    for name, frame in panels.items():
        frame = frame.iloc[:, :30].copy()
        frame.columns = pd.Index([str(c) + 'USDT' for c in frame.columns], name='instrument')
        path = output / 'signals' / (name + '.parquet')
        frame.to_parquet(path)
        path.chmod(0o444)
        files[str(path.relative_to(output))] = digest(path)
    runner = output / 'runner.py'
    shutil.copyfile('scripts/run_ga_pressure_diagnostic.py', runner)
    for path in (runner, design_path):
        path.chmod(0o444)
        files[path.name] = digest(path)
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    h5 = inputs / 'offline.h5'
    shutil.copyfile(gp_h5, h5)
    h5.chmod(0o444)
    h5row = {'path': h5.name, 'sha256': digest(h5), 'size': h5.stat().st_size}
    write_artifact(inputs / 'snapshot.json', {'files': [h5row], 'synthetic_only': True}, immutable=True)
    im = read_verified_manifest(inputs / 'snapshot.json')
    write_artifact(output / 'execution_plan.json', {
        'output': str(output), 'runtime': str(runtime), 'runtime_sha256': runtime_sha,
        'label_query_cap': 1, 'physical_backtest_call_cap': 0, 'files': files,
        'design_sha256': design['sha256'], 'inputs': str(inputs), 'input_manifest_sha256': im['sha256'],
        'h5_file': h5row, 'query_registry': str(tmp_path / 'synthetic_query_registry')}, immutable=True)
    command = [sys.executable, '-B', str(runner), '--plan', str(output / 'execution_plan.json'), '--execute-label-query']
    result = subprocess.run(command, cwd=runtime, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    summary = read_verified_manifest(output / 'summary.json')
    assert summary['training_label_queries_charged'] == 1
    assert summary['physical_backtest_calls'] == 0 and not summary['uses_2026']
    assert summary['status'] == 'INCONCLUSIVE'  # Known synthetic listing gaps, no outcome inference.
    labels = pd.read_parquet(output / 'evaluation_only_labels.parquet')
    assert labels.index.max() == pd.Timestamp('2025-06-26')
    assert labels.notna().any().any()
    prior_digest = digest(output / 'summary.json')
    retried = subprocess.run(command, cwd=runtime, capture_output=True, text=True)
    assert retried.returncode != 0 and 'FileExistsError' in retried.stderr
    assert digest(output / 'summary.json') == prior_digest
    assert len(list((tmp_path / 'synthetic_query_registry').glob('*.json'))) == 1
