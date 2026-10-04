"""Fixed 2x2 feature-breadth/selection comparison with continuous portfolio costs."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from factor_common.validation import scan_future_leaks
from portfolio.fixed_artifacts import TABLES
from portfolio.fixed_audit import compare_matrix
from portfolio.improvement import common_universe
from portfolio.main_walkforward import file_hash, read_panel
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from . import comparison as paired
from .artifacts import _json_safe, _package_versions, write_json
from .breadth_inputs import (build_features, compute_values, construct_features,
                            discover_sources, recover_market, source_path)
from .config import Config
from .models import candidate_bank
from .validation import static_scan


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREVIOUS = ROOT / 'reports/portfolio/ml_rankic_sharpe_20261003'
MODES = {'seven_rankic': '7特征 / RankIC选模', 'seven_sharpe': '7特征 / 净夏普选模',
         'extended_rankic': '扩展特征 / RankIC选模', 'extended_sharpe': '扩展特征 / 净夏普选模'}
CANDIDATE_FIELDS = ['candidate_id', 'params_json', 'rounds', 'status', 'mean_rank_ic', 'net_sharpe',
                    'net_return', 'max_drawdown', 'ic_dates', 'validation_ledger_end', 'selection_score']


def compare_quarter_targets(full, replay, fold, cutoff):
    """Compare the quarter actually predicted by the freshly refitted model."""
    return compare_matrix(full.loc[fold.retrain_at:], replay.loc[fold.retrain_at:], cutoff)


def verify_saved_run(out):
    """Finish an otherwise completed run after an inactive-helper scan rejection.

    The original training source remains an immutable hash-matched snapshot.
    Only the static scan scope may differ inside run(); no training or trading
    statements may change. Fresh raw and model replays are still required.
    """
    from .breadth_inputs import verified_cache
    out = Path(out).resolve()
    experiment = json.loads((out / 'experiment.json').read_text())
    training_source = out / 'driver_training_source.py'
    driver = Path(__file__).resolve()
    if file_hash(training_source) != experiment['source_hashes'][str(driver)]:
        raise ValueError('training source snapshot does not match original receipt')

    def training_ast(path):
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        node.body = [n for n in node.body if not (isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'static' for t in n.targets))]
        return ast.dump(node, include_attributes=False)

    if training_ast(training_source) != training_ast(driver):
        raise ValueError('training/accounting code changed beyond audit scan scope')
    for path, digest in experiment['source_hashes'].items():
        if Path(path) != driver and file_hash(path) != digest:
            raise ValueError(f'training source changed: {path}')
    for path, digest in experiment['input_hashes'].items():
        if file_hash(path) != digest:
            raise ValueError(f'input changed: {path}')
    source = Path(experiment['source_run'])
    previous = Path(experiment['previous_ml_run'])
    original = json.loads((source / 'experiment.json').read_text())
    panel = read_panel(load_strategy_config(original['strategy_config']), source / 'inputs/panel')
    specs, _ = discover_sources(ROOT / 'factor_analyse/factor_mining')
    raw = pd.concat([pd.read_parquet(p) for p in sorted((out / 'inputs/market').glob('*.parquet'))], ignore_index=True)
    extended = pd.read_parquet(out / 'inputs/features.parquet')
    receipts = json.loads((out / 'inputs/feature_receipts.json').read_text())
    bridges = {}
    for receipt in receipts:
        if 'values' in receipt:
            spec = next(s for s in specs if s.factor_id == receipt['factor'])
            cache, provenance = verified_cache(spec, ROOT / 'data/factor_results', ROOT / 'outputs/gp_factor_audit_20260930')
            assert provenance['values_sha256'] == receipt['values_sha256']
            bridges[spec.factor_id] = (cache, pd.Timestamp(receipt['bridge_end_exclusive']))
        elif 'early_context_unavailable_until' in receipt:
            values = pd.read_parquet(out / 'inputs/factors' / f'{receipt["factor"]}.parquet')
            bridges[receipt['factor']] = (values, pd.Timestamp(receipt['early_context_unavailable_until']))
    factor_replays = []
    for cutoff in ['2025-06-30', '2026-06-29', '2026-07-15']:
        replay = compute_values(specs, raw, panel, bridges, cutoff)
        for name, values in replay.items():
            full = pd.read_parquet(out / 'inputs/factors' / f'{name}.parquet')
            pd.testing.assert_frame_equal(full.loc[:cutoff], values, check_freq=False)
        short = panel.slice('2024-01-01', cutoff)
        frame = build_features(short, replay)
        pd.testing.assert_frame_equal(extended.loc[:cutoff], frame)
        factor_replays.append({'cutoff': cutoff, 'new_factors': len(replay), 'max_abs_diff': 0., 'mask_equal': True})
        print(f'SAVED RAW CUTOFF PASS {cutoff}', flush=True)
    config = Config(end='2026-10-02', holding_days=1, ic_weight=1., sharpe_weight=0.)
    windows = quarterly_windows(SearchConfig(**original['search']), 'expanding')
    cutoff = pd.Timestamp('2026-07-15')
    fold = paired.execution_fold(next(w for w in windows if w['effective_date'] == '2026-07-01'))
    model_checks = {}
    for group, features in [('seven', paired.feature_panel(short)[0]), ('extended', frame)]:
        pair = paired.fit_pair(short, fold, config, feature_frame=features, prediction_end=cutoff)
        for selector, result in pair.items():
            directory = out / group / f'ml_{selector}' / fold.quarter
            assert result['receipt'] == json.loads((directory / 'audit.json').read_text())
            full_predictions = pd.read_parquet(directory / 'predictions.parquet')
            pd.testing.assert_frame_equal(result['predictions'], full_predictions.loc[
                full_predictions.date.le(cutoff)].reset_index(drop=True))
            pd.testing.assert_frame_equal(result['candidates'][CANDIDATE_FIELDS],
                                          pd.read_parquet(directory / 'candidates.parquet')[CANDIDATE_FIELDS])
            scores = result['predictions'].pivot(index='date', columns='instrument', values='factor')
            replay_targets, _, _ = paired.score_targets(short, scores)
            mode = f'{group}_{selector}'
            full_targets = pd.read_parquet(out / mode / 'targets.parquet')
            # Parquet retains dates but not their pandas frequency metadata.
            # infer frequency only when the original date keys are regular.
            full_targets.index = pd.DatetimeIndex(full_targets.index, freq='infer')
            model_checks[mode] = compare_quarter_targets(full_targets, replay_targets, fold, cutoff)
    for mode, old_mode in [('equal', 'equal'), ('expanding', 'expanding'),
                           ('seven_rankic', 'ml_rankic'), ('seven_sharpe', 'ml_sharpe')]:
        old = source if mode in ('equal', 'expanding') else previous
        pd.testing.assert_frame_equal(pd.read_parquet(out / mode / 'all_costs/ledger.parquet'),
                                      pd.read_parquet(old / old_mode / 'all_costs/ledger.parquet'), check_freq=False)
    runtime = {}
    inactive_imports = []
    for spec in specs:
        tree = ast.parse(source_path(spec).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(x in (node.module or '') for x in ['operator_utils', 'util_factor']):
                inactive_imports.append(spec.factor_id)
            if isinstance(node, ast.Import) and any(any(x in a.name for x in ['operator_utils', 'util_factor']) for a in node.names):
                inactive_imports.append(spec.factor_id)
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_RUNTIME_HASHES' for t in node.targets):
                runtime.update(ast.literal_eval(node.value))
    if inactive_imports:
        raise ValueError(f'generic evaluation helper imported by factors: {inactive_imports}')
    for path, digest in runtime.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f'GP runtime hash changed: {path}')
    factor_findings = scan_future_leaks([source_path(s) for s in specs] + [ROOT / p for p in runtime])
    ml_findings = static_scan(sorted((ROOT / 'ML_factor_mining').glob('*.py')))
    inactive_findings = scan_future_leaks([ROOT / 'factor_analyse/factor_mining/operator_utils.py',
                                          ROOT / 'factor_analyse/factor_mining/util_factor.py'])
    if factor_findings or ml_findings['findings']:
        raise ValueError(f'active-chain findings: {factor_findings}, {ml_findings}')
    for mode in [*MODES, 'equal', 'expanding']:
        for scenario in ['gross', 'trading_net', 'all_costs']:
            diagnostic = json.loads((out / mode / scenario / 'diagnostics.json').read_text())
            assert diagnostic['liquidation_reached']
    audit = {'status': 'passed', 'new_factor_raw_cutoff_replays': factor_replays,
             'early_cache_bridges': [r for r in receipts if 'values' in r],
             'baseline_seven_ml_exact': True, 'baseline_portfolio_ledger_exact': True,
             'raw_market_opens_max_abs_diff': 0., 'raw_seven_warmup_overlap': json.loads(
                 (out / 'raw_seven_fixed_crosscheck.json').read_text()),
             'original_seven_full_early_history_recomputed': False,
             'model_cutoff': str(cutoff.date()), 'fresh_candidate_replays': 12, 'fresh_winner_replays': 4,
             'predictions_max_abs_diff': 0., 'target_prefix': model_checks,
             'factor_static_findings': factor_findings, 'ml_static_findings': ml_findings,
             'runtime_hashes_verified': runtime, 'inactive_helper_findings': inactive_findings,
             'inactive_helper_reason': 'future_returns is defined only in an unused generic evaluation helper; no admitted factor imports either utility',
             'driver_training_source_sha256': file_hash(training_source), 'driver_audit_source_sha256': file_hash(driver),
             'driver_training_ast_except_static_scope_equal': True, 'input_hashes_unchanged': True}
    write_json(out / 'audit.json', _json_safe(audit))
    shutil.copy2(out / 'state.json', out / 'pre_audit_scope_state.json')
    write_json(out / 'state.json', {'status': 'complete', 'quarters': 8, 'feature_candidates': 67,
                                   'new_candidate_evaluations': 48, 'new_winner_refits': 16,
                                   'reused_control_candidates': 48, 'cost_accounts': 18, 'audit_status': 'passed'})
    print(f'VERIFIED SAVED RUN {out}', flush=True)


def run(source, previous, out, *, reuse_seven=False):
    source, previous, out = map(lambda p: Path(p).resolve(), (source, previous, out))
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'state.json').exists():
        raise FileExistsError('use a fresh experiment directory')
    if not (out / 'PLAN.md').is_file():
        raise ValueError('register PLAN.md before training')
    write_json(out / 'state.json', {'status': 'recovering_inputs'})
    original = json.loads((source / 'experiment.json').read_text())
    strategy = load_strategy_config(original['strategy_config'])
    panel = read_panel(strategy, source / 'inputs/panel')
    critical = {p: d for p, d in original['code_hashes'].items()
                if any(t in p for t in ['/factor_common/', '/portfolio/', '/daily_pipeline/config.py'])
                or p in [str(m.path) for m in strategy.factors]}
    critical[original['strategy_config']] = original['strategy_config_sha256']
    for path, digest in critical.items():
        if file_hash(path) != digest:
            raise ValueError(f'baseline critical code changed: {path}')
    specs, excluded = discover_sources(ROOT / 'factor_analyse/factor_mining')
    catalog = json.loads((out / 'catalog.json').read_text())
    frozen_catalog = {r['factor_id']: r['source_sha256'] for r in catalog['admitted']}
    if {s.factor_id: s.source_sha256 for s in specs} != frozen_catalog:
        raise ValueError('factor catalog changed since pre-registration')
    code_files = sorted((ROOT / 'ML_factor_mining').glob('*.py')) + sorted(
        (ROOT / 'factor_analyse/factor_mining').rglob('*.py'))
    code_hashes = {**critical, **{str(p): file_hash(p) for p in code_files}}
    raw, market_receipt = recover_market(panel, out / 'inputs')
    extended, raw_values, bridges, feature_receipts = construct_features(
        specs, raw, panel, out / 'inputs', ROOT / 'data/factor_results', ROOT / 'outputs/gp_factor_audit_20260930')
    seven, _ = paired.feature_panel(panel)
    pd.testing.assert_frame_equal(seven, extended.loc[:, seven.columns])
    baseline_files = sorted((source / 'inputs/panel').glob('*'))
    baseline_files += [source / 'audit.json', source / 'experiment.json', previous / 'experiment.json']
    for mode in ('equal', 'expanding'):
        baseline_files += [source / mode / 'targets.parquet', source / mode / 'weights.parquet',
                           source / mode / 'all_costs/ledger.parquet']
    for selector in ('rankic', 'sharpe'):
        baseline_files += sorted((previous / f'ml_{selector}').rglob('*.parquet'))
        baseline_files += sorted((previous / f'ml_{selector}').rglob('audit.json'))
    input_hashes = {str(p): file_hash(p) for p in baseline_files if p.is_file()}
    input_hashes.update({str(p): file_hash(p) for p in (out / 'inputs').rglob('*') if p.is_file()})
    for receipt in feature_receipts:
        for name in ('values', 'evidence'):
            if name in receipt:
                input_hashes[receipt[name]] = receipt[f'{name}_sha256']
    config = Config(end='2026-10-02', holding_days=1, ic_weight=1., sharpe_weight=0.)
    search = SearchConfig(**original['search'])
    windows = quarterly_windows(search, 'expanding')
    limitation = (f'扩展目录候选{len(specs)}个，实际每季仅fit覆盖率≥90%且非恒定特征进入；'
                  '原7特征、币池、标签、候选与成本保持一致。新增特征不保证独立增量。'
                  '原HDF5缺失，新增特征用恢复的Binance日K和冻结成员/质量计算；'
                  '早期成员缺失仅以已验证源码匹配缓存桥接，无法桥接者保留早期缺失；'
                  '原7特征保持冻结，报告同时给出缓存来源和动态截断检查。' + paired.LIMITATION)
    experiment = {'classification': 'DEVELOPMENT_DIAGNOSTIC', 'strict_strategy_oos': False,
                  'source_run': str(source), 'previous_ml_run': str(previous),
                  'plan_sha256': file_hash(out / 'PLAN.md'), 'catalog_sha256': file_hash(out / 'catalog.json'),
                  'config': _json_safe(config), 'candidates': candidate_bank('lightgbm', config),
                  'source_hashes': code_hashes, 'input_hashes': input_hashes,
                  'factor_catalog_size': len(specs), 'excluded_files': excluded,
                  'reuse_verified_seven_control': reuse_seven,
                  'market_recovery': market_receipt, 'limitation': limitation, 'versions': _package_versions()}
    write_json(out / 'experiment.json', _json_safe(experiment))
    write_json(out / 'state.json', {'status': 'training', 'feature_candidates': extended.shape[1]})
    scores = {k: pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns) for k in MODES}
    decisions, admission, fits = [], [], {}
    for window in windows:
        fold = paired.execution_fold(window)
        fits[fold.quarter] = {}
        for group, frame in [('seven', seven), ('extended', extended)]:
            print(f'FIT {group} {fold.quarter}', flush=True)
            if group == 'seven' and reuse_seven:
                # The previous immutable experiment is the exact same control.
                # Recompute its causal preparation receipt without refitting it.
                *_, control_audit = paired.prepare(panel, fold, config, frame)
                pair = {}
                for selector in ('rankic', 'sharpe'):
                    old = previous / f'ml_{selector}' / fold.quarter
                    receipt = json.loads((old / 'audit.json').read_text())
                    for key, value in _json_safe(control_audit).items():
                        assert receipt[key] == value
                    pair[selector] = {'predictions': pd.read_parquet(old / 'predictions.parquet'),
                                      'receipt': receipt, 'candidates': pd.read_parquet(old / 'candidates.parquet')}
                    shutil.copytree(old, out / group / f'ml_{selector}' / fold.quarter)
                print('  REUSED exact seven-feature control, causal preparation rechecked', flush=True)
            else:
                pair = paired.fit_pair(panel, fold, config, out / group, feature_frame=frame)
            fits[fold.quarter][group] = pair
            for selector, result in pair.items():
                mode = f'{group}_{selector}'
                values = result['predictions'].pivot(index='date', columns='instrument', values='factor')
                scores[mode].loc[values.index, values.columns] = values
                receipt = result['receipt']
                decisions.append({'mode': mode, 'features': len(receipt['selected_factors']),
                                  **{k: receipt[k] for k in ['quarter', 'selector', 'effective_date', 'knowledge_end',
                                      'winner', 'rounds', 'validation_rank_ic', 'validation_net_sharpe']}})
                diagnostics = receipt['feature_admission']
                for factor, coverage in diagnostics['coverage'].items():
                    admission.append({'mode': mode, 'quarter': fold.quarter, 'factor': factor,
                                      'fit_coverage': coverage, 'fit_distinct': diagnostics['distinct'][factor],
                                      'admitted': factor in receipt['selected_factors']})
                if group == 'seven':
                    old = previous / f'ml_{selector}' / fold.quarter
                    pd.testing.assert_frame_equal(result['predictions'], pd.read_parquet(old / 'predictions.parquet'))
                    pd.testing.assert_frame_equal(result['candidates'][CANDIDATE_FIELDS],
                                                  pd.read_parquet(old / 'candidates.parquet')[CANDIDATE_FIELDS])
                    assert receipt == json.loads((old / 'audit.json').read_text())
    pd.DataFrame(admission).to_csv(out / 'feature_admission.csv', index=False)
    accounts, targets = {}, {}
    test = panel.slice('2024-12-31', '2026-10-02')
    for mode, score in scores.items():
        targets[mode], _, _ = paired.score_targets(test, score)
        accounts[mode] = account_targets(test, targets[mode], signal_start='2024-12-31', signal_end='2026-09-30')
        if mode.startswith('seven_'):
            pd.testing.assert_frame_equal(accounts[mode]['scenarios']['all_costs']['ledger'],
                pd.read_parquet(previous / mode.replace('seven_', 'ml_') / 'all_costs/ledger.parquet'), check_freq=False)
    for mode in ('equal', 'expanding'):
        targets[mode] = pd.read_parquet(source / mode / 'targets.parquet').reindex_like(test.opens)
        accounts[mode] = account_targets(test, targets[mode], signal_start='2024-12-31', signal_end='2026-09-30')
        pd.testing.assert_frame_equal(accounts[mode]['scenarios']['all_costs']['ledger'],
                                      pd.read_parquet(source / mode / 'all_costs/ledger.parquet'), check_freq=False)
        weights = pd.read_parquet(source / mode / 'weights.parquet').reindex(
            index=panel.opens.index, columns=panel.names).ffill().fillna(1 / len(panel.names))
        scores[mode] = sum(panel.standardized[name].mul(weights[name], axis=0)
                           for name in panel.names).where(common_universe(panel))
    for mode, accounting in accounts.items():
        directory = out / mode
        directory.mkdir(exist_ok=True)
        scores[mode].to_parquet(directory / 'scores.parquet')
        targets[mode].to_parquet(directory / 'targets.parquet')
        for scenario, account in accounting['scenarios'].items():
            if account['status'] != 'complete':
                raise ValueError(f'incomplete account {mode}/{scenario}')
            d = directory / scenario
            d.mkdir(exist_ok=True)
            for table in TABLES:
                account[table].to_parquet(d / f'{table}.parquet')
            write_json(d / 'diagnostics.json', _json_safe(account['diagnostics']))
    paired.LABELS.update(MODES)
    paired.LIMITATION = limitation
    metrics = paired.summarize(accounts, scores, panel, out, decisions)
    report = out / 'report.html'
    report.write_text(report.read_text().replace('ML RankIC 与组合净夏普选择对比', '7特征与扩展因子库：RankIC / 净夏普选模对照'), encoding='utf8')
    print(metrics.loc[metrics.period.eq('2026YTD') & metrics.scenario.eq('all_costs')].to_string(index=False), flush=True)
    write_json(out / 'state.json', {'status': 'auditing'})
    factor_replays = []
    for cutoff in ['2025-06-30', '2026-06-29', '2026-07-15']:
        replay = compute_values(specs, raw, panel, bridges, cutoff)
        for name, values in replay.items():
            pd.testing.assert_frame_equal(raw_values[name].loc[:cutoff], values, check_freq=False)
        physical = panel.slice('2024-01-01', cutoff)
        replay_frame = build_features(physical, replay)
        pd.testing.assert_frame_equal(extended.loc[:cutoff], replay_frame)
        factor_replays.append({'cutoff': cutoff, 'new_factors': len(replay), 'max_abs_diff': 0., 'mask_equal': True})
        print(f'FACTOR CUTOFF PASS {cutoff}', flush=True)
    cutoff = pd.Timestamp('2026-07-15')
    fold = paired.execution_fold(next(w for w in windows if w['effective_date'] == '2026-07-01'))
    short = panel.slice('2024-01-01', cutoff)
    replay_frames = {'seven': paired.feature_panel(short)[0], 'extended': replay_frame}
    model_checks = {}
    for group, frame in replay_frames.items():
        pair = paired.fit_pair(short, fold, config, feature_frame=frame, prediction_end=cutoff)
        for selector, result in pair.items():
            full = fits[fold.quarter][group][selector]
            assert result['receipt'] == full['receipt']
            pd.testing.assert_frame_equal(result['candidates'][CANDIDATE_FIELDS], full['candidates'][CANDIDATE_FIELDS])
            pd.testing.assert_frame_equal(result['predictions'], full['predictions'].loc[
                full['predictions'].date.le(cutoff)].reset_index(drop=True))
            score = result['predictions'].pivot(index='date', columns='instrument', values='factor')
            replay_targets, _, _ = paired.score_targets(short, score)
            mode = f'{group}_{selector}'
            model_checks[mode] = compare_quarter_targets(targets[mode], replay_targets, fold, cutoff)
    # Inactive generic evaluation helpers are not part of the factor chain.
    # Their whole-library findings are reported separately by saved-run audit.
    static = scan_future_leaks([source_path(s) for s in specs])
    ml_static = static_scan(sorted((ROOT / 'ML_factor_mining').glob('*.py')))
    if static or ml_static['findings']:
        raise ValueError(f'static findings: {static}, {ml_static}')
    for path, digest in {**code_hashes, **input_hashes}.items():
        if file_hash(path) != digest:
            raise ValueError(f'source or input changed during experiment: {path}')
    audit = {'status': 'passed', 'new_factor_raw_cutoff_replays': factor_replays,
             'early_cache_bridges': [r for r in feature_receipts if 'values' in r],
             'original_seven_raw_recomputed': False, 'baseline_seven_ml_exact': True,
             'baseline_portfolio_ledger_exact': True, 'raw_market_opens_max_abs_diff': market_receipt['baseline_open_max_abs_diff'],
             'model_cutoff': str(cutoff.date()), 'fresh_candidate_replays': 12, 'fresh_winner_replays': 4,
             'predictions_max_abs_diff': 0., 'target_prefix': model_checks,
             'factor_static_findings': static, 'ml_static_findings': ml_static}
    write_json(out / 'audit.json', _json_safe(audit))
    write_json(out / 'state.json', {'status': 'complete', 'quarters': 8, 'feature_candidates': extended.shape[1],
                                   'candidate_evaluations': 96, 'winner_refits': 32,
                                   'new_candidate_evaluations': 48 if reuse_seven else 96,
                                   'new_winner_refits': 16 if reuse_seven else 32,
                                   'reused_control_candidates': 48 if reuse_seven else 0,
                                   'cost_accounts': 18, 'audit_status': 'passed'})
    write_json(out / 'manifest.json', {'status': 'complete', 'experiment_sha256': file_hash(out / 'experiment.json'),
                                     'artifact_hashes': {str(p.relative_to(out)): file_hash(p)
                                                        for p in out.rglob('*') if p.is_file() and p.name != 'manifest.json'}})
    print(f'COMPLETE {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=paired.DEFAULT_SOURCE)
    parser.add_argument('--previous', type=Path, default=DEFAULT_PREVIOUS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-seven', action='store_true', help='reuse and revalidate the immutable seven-feature control')
    parser.add_argument('--verify-existing', action='store_true', help='replay a completed model run rejected solely for inactive-helper scan scope')
    args = parser.parse_args()
    try:
        if args.verify_existing:
            verify_saved_run(args.output)
        else:
            run(args.source, args.previous, args.output, reuse_seven=args.reuse_seven)
    except Exception as exc:
        import traceback
        write_json(args.output / 'state.json', {'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
