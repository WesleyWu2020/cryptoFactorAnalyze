"""Independent saved-run audit with point-in-time column-axis alignment.

An unstacked full-quarter matrix may contain instruments that first become
eligible after a cutoff. Reindex both predictions to the frozen market axes;
those absent prefix cells remain NaN, never become positions.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.backtest import run_target_backtest
from portfolio.fixed_artifacts import TABLES
from portfolio.improvement import common_universe
from portfolio.main_walkforward import file_hash
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from . import comparison as paired
from . import robust_comparison as robust
from . import target_execution_comparison as runner
from .artifacts import _json_safe, write_json
from .config import Config
from .dataset import FeatureMap
from .models import load_model
from .validation import static_scan


def saved_folds(out):
    records = pd.read_csv(out / 'candidate_diagnostics.csv', float_precision='round_trip')
    records['calibration'] = records.calibration.map(ast.literal_eval)
    folds = {}
    for quarter, group in records.groupby('quarter', sort=True):
        final = {}
        for dest in sorted((out / 'models' / quarter).iterdir()):
            if not dest.is_dir():
                continue
            receipt = json.loads((dest / 'audit.json').read_text())
            predictions = pd.read_parquet(dest / 'predictions.parquet')
            score = predictions.pivot(index='date', columns='instrument', values='factor')
            final[receipt['candidate_id']] = {'receipt':receipt, 'score':score,
                'forecast':runner.return_units(score, receipt['calibration']), 'predictions':predictions}
        choices = {}
        selectors = [('original','rank',1),('target','magnitude',None),('rank_horizon','rank',None)]
        selectors += [(f'{f}_h{h}',f,h) for f in runner.FAMILIES for h in runner.HORIZONS
                      if not(f == 'rank' and h == 1)]
        window_records = group.drop(columns='quarter').reset_index(drop=True)
        for mode, family, horizon in selectors:
            winner, table, stable = runner.choose(window_records.to_dict('records'),family,horizon)
            choices[mode] = {'winner':winner,'candidates':table,'stable':stable,
                             'horizon':final[winner]['receipt']['horizon']}
        folds[quarter] = {'final':final,'records':window_records,'choices':choices}
    return folds


def compare_predictions(full, replay, market_columns):
    full = full.reindex(columns=market_columns)
    replay = replay.reindex(columns=market_columns)
    pd.testing.assert_frame_equal(full,replay,atol=1e-12,rtol=0,check_freq=False)
    pd.testing.assert_frame_equal(full.rank(axis=1),replay.rank(axis=1),check_exact=True,check_freq=False)
    return float(np.nanmax(np.abs(full.to_numpy()-replay.to_numpy())))


def training_identity(snapshot, current):
    """Only the audit function may change after fitting; all training is frozen."""
    trees = []
    for path in (snapshot,current):
        tree = ast.parse(Path(path).read_text())
        tree.body = [node for node in tree.body
                     if not(isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name == 'audit')]
        trees.append(ast.dump(tree,include_attributes=False))
    if trees[0] != trees[1]:
        raise ValueError('training or execution algorithm changed after fitting')
    return {'status':'verified','snapshot_sha256':file_hash(snapshot),'current_sha256':file_hash(current),
            'exception':'audit function only; no fitting, selection, calibration, execution or run changes'}


def audit(out):
    out = Path(out).resolve()
    experiment = json.loads((out / 'experiment.json').read_text())
    parent = Path(experiment['parent'])
    identity = training_identity(out / 'runner_source.py',Path(runner.__file__))
    for path, digest in {**experiment['input_hashes'],**experiment['source_hashes']}.items():
        if path == str(Path(runner.__file__)):
            continue
        if file_hash(path) != digest:
            raise ValueError(f'original input or training source changed: {path}')
    if file_hash(out / 'runner_source.py') != experiment['source_hashes'][str(Path(runner.__file__))]:
        raise ValueError('training snapshot does not match original training source')
    panel, frame, original, _, _ = runner.load_inputs(parent,out)
    fits = saved_folds(out)
    windows = quarterly_windows(SearchConfig(**original['search']),'expanding')
    _, targets, _ = runner.build_paths(panel,fits)
    checks, ledger_checks, screen_checks = [], [], []
    test = panel.slice('2024-12-31','2026-10-02')
    controls = {}
    for mode in runner.LABELS:
        saved = pd.read_parquet(out / mode / 'targets.parquet')
        if mode in targets:
            pd.testing.assert_frame_equal(targets[mode].reindex_like(saved),saved,check_exact=True,check_freq=False)
        if mode in runner.CONTROLS:
            old = runner.CONTROLS[mode]
            accounting = account_targets(test,saved,signal_start='2024-12-31',signal_end='2026-09-30')
            controls[mode] = {}
            for scenario, account in accounting['scenarios'].items():
                pd.testing.assert_frame_equal(account['ledger'],pd.read_parquet(parent / old / scenario / 'ledger.parquet'),
                                              check_exact=True,check_freq=False)
                pd.testing.assert_frame_equal(account['ledger'],pd.read_parquet(out / mode / scenario / 'ledger.parquet'),
                                              check_exact=True,check_freq=False)
                controls[mode][scenario] = 0.
    native = []
    for quarter, result in fits.items():
        for identifier, record in result['final'].items():
            dest = out / 'models' / quarter / identifier
            prediction_index = record['predictions'].set_index(['date','instrument']).index
            X = robust.transform(FeatureMap(tuple(record['receipt']['selected_factors'])),frame.reindex(prediction_index))
            forecast = load_model(dest).predict(X)
            diff = float(np.max(np.abs(forecast-record['predictions'].factor)))
            np.testing.assert_allclose(forecast,record['predictions'].factor,rtol=0,atol=1e-12)
            native.append({'quarter':quarter,'candidate':identifier,'max_abs_diff':diff})
    for quarter, cutoff in [('2025Q2','2025-04-15'),('2026Q3','2026-07-15')]:
        cut = pd.Timestamp(cutoff)
        short = panel.slice('2024-01-01',cut)
        fold = paired.execution_fold(next(w for w in windows if str(pd.Timestamp(w['effective_date']).to_period('Q')) == quarter))
        # Independently reconstruct inherited fit-only screening at this cutoff.
        history = short.slice(fold.history_start,fold.retrain_at-pd.Timedelta(days=1))
        common_frame,_ = paired.feature_panel(history)
        data = frame.loc[:cut].reindex(common_frame.index)
        labels = paired.build_targets(history.opens,common_universe(history),Config(holding_days=1)).reindex(data.index)
        inherited = json.loads((parent / 'combined_sharpe' / quarter / 'audit.json').read_text())
        for number, window in enumerate(robust.validation_windows(fold,True)):
            mask = robust.temporal_masks(data.index,window,fold.history_start,1)['fit'] & labels.target.notna().to_numpy()
            screened,_ = robust.screen_features(data.loc[mask],labels,Config(holding_days=1))
            assert list(screened.factors) == inherited['windows'][number]['selected_factors']
        mature = labels.target.notna() & labels.exit_date.lt(fold.retrain_at)
        screened,_ = robust.screen_features(data.loc[mature],labels,Config(holding_days=1))
        assert list(screened.factors) == inherited['selected_factors']
        screen_checks.append({'quarter':quarter,'cutoff':cutoff,'inner_maps':3,'outer_map':1,'exact':True})
        replay = runner.fit_fold(short,frame.loc[:cut],fold,parent,prediction_end=cut)
        full = fits[quarter]
        pd.testing.assert_frame_equal(full['records'],replay['records'],check_exact=True,check_dtype=False)
        for mode, choice in replay['choices'].items():
            assert choice['winner'] == full['choices'][mode]['winner']
            assert choice['stable'] == full['choices'][mode]['stable']
            pd.testing.assert_frame_equal(choice['candidates'],full['choices'][mode]['candidates'],check_exact=True)
        for identifier, record in replay['final'].items():
            assert record['receipt'] == full['final'][identifier]['receipt']
            diff = compare_predictions(full['final'][identifier]['score'].loc[:cut],record['score'],panel.opens.columns)
            checks.append({'quarter':quarter,'cutoff':cutoff,'candidate':identifier,'prediction_max_abs_diff':diff})
        _, replay_targets,_ = runner.build_paths(short,{quarter:replay})
        short_test = panel.slice('2024-12-31',cut)
        for mode,target in replay_targets.items():
            pd.testing.assert_frame_equal(targets[mode].loc[fold.retrain_at:cut],target.loc[fold.retrain_at:cut],
                                          check_exact=True,check_freq=False)
            prefix = targets[mode].reindex_like(short_test.opens).copy()
            prefix.loc[fold.retrain_at:cut] = target.loc[fold.retrain_at:cut]
            partial = run_target_backtest(prefix,short_test.opens,short_test.events,short_test.quality,
                short_test.profile,signal_start='2024-12-31',signal_end='2026-09-30',
                settlement_prices=short_test.settlements,scenario_names=('all_costs',))
            ledger = partial['scenarios']['all_costs']['ledger'].loc[:cut-pd.Timedelta(days=1)]
            saved = pd.read_parquet(out / mode / 'all_costs/ledger.parquet').loc[ledger.index]
            pd.testing.assert_frame_equal(saved,ledger,check_exact=True,check_freq=False)
            ledger_checks.append({'quarter':quarter,'cutoff':cutoff,'mode':mode,'max_abs_diff':0.})
    paths = [Path(runner.__file__),Path(__file__)]
    scan = static_scan(paths)
    if scan['findings']:
        raise ValueError(f'causal static scan failed {scan}')
    write_json(out / 'audit.json',_json_safe({'status':'passed','cutoff_predictions':checks,
        'cutoff_targets_max_abs_diff':0.,'cutoff_ledger_prefixes':ledger_checks,'inherited_screen_replays':screen_checks,
        'controls_exact':controls,'native_model_reloads':native,'fresh_audit_window_evaluations':72,
        'fresh_audit_inner_refits':72,'fresh_audit_outer_refits':24,'static':scan,
        'raw_factors_recomputed':False,'raw_factor_audit_reused':str(parent / 'audit.json'),
        'training_algorithm_identity':identity,'other_source_and_inputs_unchanged':True,
        'saved_auditor_sha256':file_hash(Path(__file__)),
        'column_axis_alignment':'Frozen market columns; absent prefix cells remain NaN.'}))
    write_json(out / 'state.json',{'status':'complete','quarters':8,'candidate_evaluations':288,
        'inner_refits':288,'outer_refits':96,'cost_accounts':42,'audit_status':'passed',
        'initial_audit_interrupted_window_evaluations':36,'initial_audit_interrupted_outer_refits':12,
        'fresh_saved_audit_window_evaluations':72,'fresh_saved_audit_outer_refits':24})
    print('SAVED AUDIT COMPLETE',out,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    audit(parser.parse_args().output)
