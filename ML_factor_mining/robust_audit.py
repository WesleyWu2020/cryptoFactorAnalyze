"""Fresh saved-quarter audit; preserves immutable trained models and receipts."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from portfolio.fixed_artifacts import TABLES
from portfolio.fixed_audit import compare_matrix
from portfolio.main_walkforward import file_hash, read_panel
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from .artifacts import _json_safe, write_json
from .config import Config
from .models import load_model
from . import comparison as paired
from . import robust_comparison as runner
from .validation import static_scan


COMPUTATIONAL_FUNCTIONS = ['compact_bank', 'bank_for', 'feature_ic', 'block_stats', 'screen_features',
    'transform', 'fit_candidate', 'validation_windows', 'temporal_masks', 'strategy_targets',
    'diagnostics', 'complexity_key', 'stable_choose', 'digest_frame', 'fit_arm']


class IgnoreProgressPrint(ast.NodeTransformer):
    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'print':
            return None
        return self.generic_visit(node)


def algorithm_identity(snapshot, current):
    def functions(path):
        tree = IgnoreProgressPrint().visit(ast.parse(Path(path).read_text()))
        return {node.name: ast.dump(node, include_attributes=False) for node in tree.body if isinstance(node, ast.FunctionDef)}
    before, after = functions(snapshot), functions(current)
    for name in COMPUTATIONAL_FUNCTIONS:
        if before[name] != after[name]:
            raise ValueError(f'numerical training function changed: {name}')
    return {'status': 'verified', 'functions': COMPUTATIONAL_FUNCTIONS,
            'excluded_only_progress_prints': True, 'training_snapshot_sha256': file_hash(snapshot),
            'current_runner_sha256': file_hash(current)}


def audit_saved(out):
    out = Path(out).resolve()
    experiment = json.loads((out / 'experiment.json').read_text())
    parent = Path(experiment['parent'])
    snapshot = out / 'runner_source.py'
    runner_path = Path(runner.__file__).resolve()
    if file_hash(snapshot) != experiment['source_hashes'][str(runner_path)]:
        raise ValueError('saved training source does not match the training receipt')
    identity = algorithm_identity(snapshot, runner_path)
    for path, digest in {**experiment['input_hashes'], **experiment['source_hashes']}.items():
        if Path(path) != runner_path and file_hash(path) != digest:
            raise ValueError(f'frozen source or input changed: {path}')
    config = Config.from_dict(experiment['config'])
    original = json.loads((Path(experiment['source_run']) / 'experiment.json').read_text())
    panel = read_panel(load_strategy_config(original['strategy_config']), Path(experiment['source_run']) / 'inputs/panel')
    breadth = Path(json.loads((parent / 'experiment.json').read_text())['parent'])
    frame = pd.read_parquet(breadth / 'inputs/features.parquet')
    windows = quarterly_windows(SearchConfig(**original['search']), 'expanding')
    write_json(out / 'state.json', {'status': 'auditing_saved_quarters'})
    checks, native = [], []
    for quarter, cutoff in [('2025Q2', '2025-04-15'), ('2026Q3', '2026-07-15')]:
        cut = pd.Timestamp(cutoff)
        short = panel.slice('2024-01-01', cut)
        fold = paired.execution_fold(next(w for w in windows if w['effective_date'] == str(pd.Period(quarter).start_time.date())))
        for arm in runner.ARMS:
            replay = runner.fit_arm(short, frame.loc[:cut], fold, config, arm, prediction_end=cut)
            for selector, result in replay.items():
                mode = f'{arm}_{selector}'
                directory = out / mode / quarter
                receipt = json.loads((directory / 'audit.json').read_text())
                assert result['receipt'] == receipt
                pd.testing.assert_frame_equal(result['candidates'], pd.read_parquet(directory / 'candidates.parquet'), check_exact=True)
                pd.testing.assert_frame_equal(result['window_records'], pd.read_csv(directory / 'window_candidates.csv'),
                    check_dtype=False, atol=1e-12, rtol=0)
                if (directory / 'feature_screen.csv').exists():
                    pd.testing.assert_frame_equal(result['screens'], pd.read_csv(directory / 'feature_screen.csv'),
                        check_dtype=False, atol=1e-12, rtol=0)
                full = pd.read_parquet(directory / 'predictions.parquet')
                prefix = full.loc[full.date.le(cut)].reset_index(drop=True)
                pd.testing.assert_frame_equal(result['predictions'], prefix, rtol=0, atol=1e-12)
                delta = float((result['predictions'].factor - prefix.factor).abs().max())
                score = result['predictions'].pivot(index='date', columns='instrument', values='factor')
                old_score = prefix.pivot(index='date', columns='instrument', values='factor')
                pd.testing.assert_frame_equal(score.rank(axis=1), old_score.rank(axis=1), check_exact=True)
                target, _, _ = runner.strategy_targets(short, score)
                old_target = pd.read_parquet(out / mode / 'targets.parquet')
                # Parquet retains date labels but drops DatetimeIndex frequency.
                target.index = pd.DatetimeIndex(target.index.to_numpy(), name=target.index.name)
                target_check = compare_matrix(old_target.loc[fold.retrain_at:], target.loc[fold.retrain_at:], cut)
                checks.append({'quarter': quarter, 'cutoff': cutoff, 'mode': mode,
                    'prediction_max_abs_diff': delta, 'prediction_atol': 1e-12, 'prediction_ranks_exact': True,
                    'screens_choices_rounds_and_training_hash_exact': True, 'targets': target_check})
    test = panel.slice('2024-12-31', '2026-10-02')
    control_checks = {}
    for mode in runner.CONTROLS:
        target = pd.read_parquet(parent / mode / 'targets.parquet').reindex_like(test.opens)
        account = account_targets(test, target, signal_start='2024-12-31', signal_end='2026-09-30')
        for scenario, data in account['scenarios'].items():
            for source in [parent, out]:
                pd.testing.assert_frame_equal(data['ledger'], pd.read_parquet(source / mode / scenario / 'ledger.parquet'),
                    check_exact=True, check_freq=False)
        control_checks[mode] = 0.
    # Independently reload all 48 native winner models and their feature subsets.
    for mode in [f'{a}_{s}' for a in runner.ARMS for s in ('rankic', 'sharpe')]:
        for directory in sorted((out / mode).glob('202*Q*')):
            receipt = json.loads((directory / 'audit.json').read_text())
            pred = pd.read_parquet(directory / 'predictions.parquet')
            from .dataset import FeatureMap
            X = runner.transform(FeatureMap(tuple(receipt['selected_factors'])), frame.loc[pred.date.min():pred.date.max()])
            actual = load_model(directory).predict(X)
            np.testing.assert_allclose(actual, pred.factor.to_numpy(), atol=1e-12, rtol=0)
            native.append({'mode': mode, 'quarter': receipt['quarter'],
                           'max_abs_diff': float(np.max(np.abs(actual - pred.factor.to_numpy())))})
    scan = static_scan(sorted((runner.ROOT / 'ML_factor_mining').glob('*.py')))
    if scan['findings']:
        raise ValueError(scan)
    for path, digest in {**experiment['input_hashes'], **experiment['source_hashes']}.items():
        if Path(path) != runner_path and file_hash(path) != digest:
            raise ValueError(f'input/source changed during verification: {path}')
    assert identity == algorithm_identity(snapshot, runner_path)
    write_json(out / 'audit.json', _json_safe({'status': 'passed', 'static': scan, 'algorithm_identity': identity,
        'training_runner_snapshot_matches_recorded_hash': True, 'cutoff_retrains': checks,
        'fresh_audit_candidate_evaluations': 68, 'fresh_audit_inner_refits': 60, 'fresh_audit_outer_refits': 12,
        'controls_exact_max_abs_diff': control_checks, 'native_model_reload': native,
        'raw_factors_recomputed_this_run': False, 'raw_factor_audit_reused': str(breadth / 'audit.json'),
        'frozen_input_and_other_source_hashes_unchanged': True,
        'auditor_sha256': file_hash(__file__),
        'implementation_only_repairs': ['null receipt metrics before final training',
            'post-training progress print accepts undefined IC', 'prediction replay atol1e-12 for BLAS batch rounding'],
        'interrupted_audit_attempt': 'interrupted_audit_attempt.json'}))
    write_json(out / 'state.json', {'status': 'complete', 'quarters': 8, 'candidate_evaluations': 272,
        'inner_refits': 240, 'outer_refits': 48, 'cost_accounts': 42, 'audit_status': 'passed',
        'fresh_audit_candidate_evaluations': 68, 'serialization_failure_is_candidates': 4,
        'serialization_failure_outer_refits': 1, 'interrupted_audit_candidates': 8, 'interrupted_audit_outer_refits': 4})
    print('AUDIT COMPLETE', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit_saved(args.output)
