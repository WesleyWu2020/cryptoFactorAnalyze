"""Synthetic-only chronological block-weight full-refit prototype, never deployed.

Positive date weights perturb empirical estimating equations, not price paths.
This is a new candidate requiring calibration, not a theorem-backed market CI.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from factor_common.labels import label_dates
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.pressure_diagnostic import diagnose, STATISTICS, _paired_sample, _rank, _validate
from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot, verify_runtime_snapshot
from scripts.check_ga_pressure_support import diagnostic_contract
from scripts.calibrate_ga_pressure_temporal import sequences, wilson
from scripts.diagnose_ga_pipeline_uncertainty import benchmark_inputs

METHOD = 'chronological_exponential_block20_full_refit_basic_v1'
SCENARIOS = ('matched_null', 'weak_effect', 'transfer_common_shock')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def lineage_audit(source_rows):
    """Audit a proposed copied-row pseudo-calendar; source IDs are signal days.

    Warmup needs 20 consecutive source signal days; a next-open3 label needs
    source opens t+1 through t+4. Last four labels need external tail data.
    This does not certify a rebuilt-price bootstrap's statistical validity.
    """
    source = np.asarray(source_rows)
    if source.shape != (361,) or not np.issubdtype(source.dtype, np.integer):
        raise ValueError('361 integer source-day identifiers required')
    dates = pd.date_range('2024-07-01', '2025-06-26')
    _, exits = label_dates(dates, 3)
    warm_bad = [t for t in range(19, len(source)) if not np.all(np.diff(source[t-19:t+1]) == 1)]
    label_bad = [t for t in range(len(source)-4) if not np.all(source[t+1:t+5] == source[t]+np.arange(1, 5))]
    folds = []
    for month in dates[dates >= '2024-10-01'].to_period('M').unique():
        train = exits < month.start_time
        test = dates.to_period('M') == month
        repeated = np.intersect1d(source[train], source[test])
        folds.append({'month': str(month), 'pseudo_mature': bool((exits[train] < month.start_time).all()),
                      'same_source_signal_in_train_and_test': repeated.tolist()})
    return {'warmup_crosses_source_seam_dates': len(warm_bad),
            'label_crosses_source_seam_dates': len(label_bad),
            'initial_feature_dates_needing_external_history': 19,
            'last_label_dates_needing_external_tail': 4,
            'folds': folds, 'safe_to_copy_without_source_audit': not warm_bad and not label_bad and
            not any(f['same_source_signal_in_train_and_test'] for f in folds)}


def block_weights(n, repeats, seed):
    """Random-offset length20 noncircular blocks; Exp(1) shared by all assets.

    Adjacent dates share a weight with triangular lag kernel, ignoring finite
    edge effects. A single entire-calendar weight path is reused across folds.
    """
    if n < 120 or repeats < 1:
        raise ValueError('complete calendar and positive repeat count required')
    rng = np.random.default_rng(seed)
    offset = rng.integers(0, 20, size=repeats)
    group = (np.arange(n)[None, :] + offset[:, None]) // 20
    draws = rng.exponential(size=(repeats, (n+38)//20+1))
    weights = np.take_along_axis(draws, group, axis=1)
    if not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError('invalid block weight; no redraw')
    return weights


def context(panels, target, result):
    design = diagnostic_contract()
    _validate(panels, target, design)
    states, common, support = _paired_sample(panels, target, design['label_support'])
    if not support.paired_supported.all():
        raise ValueError('complete supported calendar required; no dropping or filling')
    rx, rm, ry = [_rank(f, common) for f in (panels['response20'], panels['momentum20'], target)]
    a = states['aligned'].to_numpy(float)
    x = np.stack([rx.to_numpy(), rm.to_numpy(), a, a*rx.to_numpy()], axis=2)
    mask = common.to_numpy()
    count = mask.sum(axis=1)
    x = np.where(mask[:, :, None], x, 0.)
    y = np.where(mask, ry.to_numpy(), 0.)
    moments = {'x': x.sum(axis=1)/count[:, None],
               'xx': np.einsum('nki,nkj->nij', x, x)/count[:, None, None],
               'xy': np.einsum('nki,nk->ni', x, y)/count[:, None],
               'y': y.sum(axis=1)/count, 'yy': (y*y).sum(axis=1)/count}
    dates = target.index
    _, exits = label_dates(dates, 3)
    folds = []
    for month in dates[dates >= '2024-10-01'].to_period('M').unique():
        train = exits < month.start_time
        test = dates.to_period('M') == month
        if train.sum() < 60 or not test.any():
            raise ValueError('insufficient purged fold')
        folds.append((train, test))
    seq = sequences(result)
    if any(not np.isfinite(s).all() for s in seq):
        raise ValueError('missing daily statistic; no compressed calendar')
    return {'moments': moments, 'folds': folds, 'slopes': np.column_stack([s.to_numpy() for s in seq[:2]]),
            'loss': seq[2].to_numpy(), 'score_mask': dates >= '2024-10-01', 'dates': dates,
            'x_cells': x, 'y_cells': y, 'mask': mask}


def _weights(weights, n):
    w = np.asarray(weights, float)
    if w.ndim != 2 or w.shape[1] != n or not np.isfinite(w).all() or not (w > 0).all():
        raise ValueError('finite strictly positive replicate x full-calendar weights required')
    return w


def refit_loss(ctx, weights, *, return_fits=False):
    """Vectorized exact weighted ridge via date sufficient moments.

    Recompute training-only scaling and both nested fits in all nine folds.
    Normalization is separately within each mature training prefix. Test labels
    enter only loss moments, never the fit. Fixed features/ranks are intentional.
    """
    m = ctx['moments']; w = _weights(weights, len(ctx['dates']))
    output = np.full((len(w), int(ctx['score_mask'].sum())), np.nan); fits = []
    offset = 0
    for train, test in ctx['folds']:
        wt = w[:, train]; wt = wt/wt.sum(axis=1, keepdims=True)
        mu = wt @ m['x'][train]; my = wt @ m['y'][train]
        exx = np.einsum('rn,nij->rij', wt, m['xx'][train])
        cov = exx - mu[:, :, None]*mu[:, None, :]
        var = np.diagonal(cov, axis1=1, axis2=2)
        if (var < -1e-12).any():
            raise ValueError('negative training variance')
        constant = np.ptp(ctx['x_cells'][train][ctx['mask'][train]], axis=0) == 0
        scale = np.sqrt(np.maximum(var, 0.)); scale[:, constant] = 1.
        if not (scale > 0).all():
            raise ValueError('nonconstant training feature has nonpositive variance')
        gram = cov/scale[:, :, None]/scale[:, None, :]
        cross = (wt @ m['xy'][train] - mu*my[:, None])/scale
        losses = []; coefficients = []
        for width in (3, 4):
            coef = np.linalg.solve(gram[:, :width, :width] + np.eye(width), cross[:, :width, None])[:, :, 0]
            beta = coef/scale[:, :width]
            intercept = my - np.einsum('ri,ri->r', mu[:, :width], beta)
            loss = (m['yy'][test][None, :] - 2*intercept[:, None]*m['y'][test][None, :] + intercept[:, None]**2
                    - 2*np.einsum('ri,ni->rn', beta, m['xy'][test, :width])
                    + 2*intercept[:, None]*np.einsum('ri,ni->rn', beta, m['x'][test, :width])
                    + np.einsum('ri,nij,rj->rn', beta, m['xx'][test, :width, :width], beta))
            losses.append(loss); coefficients.append(np.column_stack([intercept, beta]))
        output[:, offset:offset+test.sum()] = losses[0]-losses[1]
        offset += test.sum()
        if return_fits:
            fits.append({'means': mu, 'scales': scale, 'raw_coefficients': coefficients})
    if not np.isfinite(output).all():
        raise ValueError('nonfinite refit output; no filtering')
    return (output, fits) if return_fits else output


def replicate_statistics(ctx, weights):
    w = _weights(weights, len(ctx['dates']))
    slopes = w @ ctx['slopes']/w.sum(axis=1, keepdims=True)
    score_w = w[:, ctx['score_mask']]
    fixed = score_w @ ctx['loss']/score_w.sum(axis=1)
    refit = (score_w*refit_loss(ctx, w)).sum(axis=1)/score_w.sum(axis=1)
    return np.column_stack([slopes, refit]), np.column_stack([slopes, fixed])


def basic_interval(point, replicates):
    x = np.asarray(replicates, float); point = np.asarray(point, float)
    if x.shape != (999, 3) or point.shape != (3,) or not np.isfinite(x).all() or not np.isfinite(point).all():
        raise ValueError('999 finite joint replicates and three points required')
    quantile = np.quantile(x, [.05/6, 1-.05/6], axis=0, method='linear')
    return np.column_stack([2*point-quantile[1], 2*point-quantile[0]])


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    sources = ['scripts/calibrate_ga_weighted_pipeline.py', 'tests/genetic_algorithm/test_weighted_pipeline.py',
               'scripts/stress_ga_pressure_inference.py', 'scripts/diagnose_ga_pipeline_uncertainty.py',
               'scripts/calibrate_ga_pressure_temporal.py', 'scripts/check_ga_pressure_support.py',
               'Genetic_Algorithm/pressure_diagnostic.py', 'Genetic_Algorithm/pressure_inference_guard.py',
               'Genetic_Algorithm/pressure_support.py', 'factor_common/research/evidence.py', 'factor_common/labels.py']
    closed = ['outputs/ga_pipeline_uncertainty_20261102/study/summary.json',
              'outputs/ga_pressure_inference_stress_20261102/calibration/summary.json',
              'Genetic_Algorithm/runs/gp_pressure_diagnostic_prepared_20261102/summary.json',
              'outputs/ga_pressure_label_queries/ba133a0128bab4dbd3fd7ecebab34224360c0547ea4e40b51d1a37af95b8303b.json']
    plan = {'kind': METHOD, 'frozen_at': datetime.now(timezone.utc).isoformat(), 'source_root': str(ROOT),
            'result_root': str(output/'study'), 'source_hashes': {p: digest(ROOT/p) for p in sources},
            'closed_artifacts': {p: digest(ROOT/p) for p in closed}, 'scenarios': list(SCENARIOS),
            'reference_seeds': list(range(1100000, 1100128)), 'evaluation_seeds': list(range(1110000, 1110064)),
            'preflight_seeds': [1120001, 1120002], 'worlds': 576, 'repeats': 999, 'block_days': 20,
            'weight_seed': 42002, 'interval': 'basic equal-tail, alpha .05/3, fixed linear empirical quantiles',
            'target': 'expected original finite-calendar refit statistic, not conditional empirical weighted mean',
            'truth': '128 independent reference worlds; approximate 99% normal MC bands; null first two exactly0 by symmetry; loss not forced0',
            'comparison': 'same date weights: full monthly scaling/refit vs fixed original fits; not causal variance decomposition',
            'source_handling': 'original dates/features/MA20/labels/PIT/quality/ranks kept; positive whole-cross-section weights only; no seams or copied source IDs',
            'acceptance': {'coverage': 'all64 intervals finite and family possible noncoverage Wilson95 upper<=.10 per scenario',
                           'weak_power': 'all three independent truth bands>0 and joint positive lower Wilson95 lower>=.50',
                           'scope': 'pilot only; no market deployment even if all pass; regime/missing/search correction unresolved'},
            'failure_policy': 'no replacement, extension, block/threshold/DGP tuning or old failure rewriting',
            'market_label_queries': 0, 'physical_backtest_calls': 0, 'ga_training_launched': False}
    write_artifact(output/'plan.json', plan, immutable=True); (output/'plan.json').chmod(0o444)
    runtime = output/'runtime'; create_runtime_snapshot(ROOT, runtime, output/'plan.json')
    for rel in sources:
        p = runtime/rel
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT/rel, p); p.chmod(0o444)
        if digest(p) != plan['source_hashes'][rel]:
            raise ValueError('snapshot source differs')
    return runtime


def evaluate(output, plan):
    from factor_common import backtest, data_provider
    def forbidden(*a, **kw):
        raise AssertionError('market providers/accounts forbidden in synthetic study')
    backtest.run_backtest = data_provider.DataProvider = forbidden
    output.mkdir(parents=True, exist_ok=False)
    write_artifact(output/'started.json', {'at': datetime.now(timezone.utc).isoformat()}, immutable=True)
    write_artifact(output/'lineage_audit.json', {
        'identity': lineage_audit(np.arange(361)),
        'counterexample_repeated20': lineage_audit(np.resize(np.arange(40, 60), 361)),
        'scope': 'source-dependency counterexample, not measured prevalence in a deployed method'}, immutable=True)
    reports = {}
    for scenario in plan['scenarios']:
        reference = []
        for seed in plan['reference_seeds']:
            panels, target, _ = benchmark_inputs(seed, scenario)
            result = diagnose(panels, target, diagnostic_contract())
            reference.append([float(s.mean()) for s in sequences(result)])
        reference = np.asarray(reference)
        pd.DataFrame(reference, columns=STATISTICS).to_parquet(output/(scenario+'_reference.parquet'), index=False)
        truth = reference.mean(axis=0); se = reference.std(axis=0, ddof=1)/np.sqrt(len(reference))
        band = np.column_stack([truth-2.576*se, truth+2.576*se])
        if scenario != 'weak_effect':
            truth[:2] = 0.; band[:2] = 0.
        write_artifact(output/(scenario+'_truth.json'), {'point': truth.tolist(), 'band99': band.tolist(),
                       'mc_se': se.tolist(), 'approximate': True}, immutable=True)
        records = []; rep_records = []; fold_records = []
        for i, seed in enumerate(plan['evaluation_seeds']):
            panels, target, _ = benchmark_inputs(seed, scenario)
            result = diagnose(panels, target, diagnostic_contract()); ctx = context(panels, target, result)
            point = np.array([float(s.mean()) for s in sequences(result)])
            if not np.allclose(refit_loss(ctx, np.ones((1, 361)))[0], ctx['loss'], atol=1e-14, rtol=0):
                raise ValueError('sufficient-moment all-ones replay differs from original pipeline')
            weights = block_weights(361, plan['repeats'], plan['weight_seed'])
            full, fixed = replicate_statistics(ctx, weights)
            for method, reps in (('full_refit', full), ('fixed_fit_control', fixed)):
                interval = basic_interval(point, reps)
                possible = (interval[:, 0] > band[:, 0]) | (interval[:, 1] < band[:, 1])
                definite = (interval[:, 0] > band[:, 1]) | (interval[:, 1] < band[:, 0])
                records.append({'seed': seed, 'method': method, 'possible_miss': bool(possible.any()),
                    'definite_miss': bool(definite.any()), 'joint_positive': bool((interval[:, 0] > 0).all()),
                    **{s+'_point': float(point[j]) for j, s in enumerate(STATISTICS)},
                    **{s+'_lo': float(interval[j, 0]) for j, s in enumerate(STATISTICS)},
                    **{s+'_hi': float(interval[j, 1]) for j, s in enumerate(STATISTICS)}})
                rep_records.extend({'seed': seed, 'method': method, 'replicate': r,
                                    **dict(zip(STATISTICS, values))} for r, values in enumerate(reps))
            fold_records.append({'seed': seed, 'folds': [{k: f[k] for k in ('prediction_start', 'max_train_signal', 'max_train_exit')} for f in result['folds']]})
            if (i+1) % 8 == 0:
                print(scenario, i+1, '/64 evaluation worlds', flush=True)
                write_artifact(output/'progress.json', {'scenario': scenario, 'evaluation_done': i+1})
        table = pd.DataFrame(records); table.to_parquet(output/(scenario+'_evaluation.parquet'), index=False)
        pd.DataFrame(rep_records).to_parquet(output/(scenario+'_replicates.parquet'), index=False)
        write_artifact(output/(scenario+'_folds.json'), {'rows': fold_records}, immutable=True)
        rows = {}
        for method, part in table.groupby('method'):
            miss = int(part.possible_miss.sum()); joint = int(part.joint_positive.sum())
            coverage = wilson(miss, len(part))[1] <= .10
            power = bool((band[:, 0] > 0).all() and wilson(joint, len(part))[0] >= .50)
            rows[method] = {'family_possible_noncoverage': miss, 'family_definite_noncoverage': int(part.definite_miss.sum()),
                'worlds': len(part), 'miss_wilson95': wilson(miss, len(part)), 'joint_positive': joint,
                'joint_wilson95': wilson(joint, len(part)), 'coverage_screen_passed': coverage,
                'weak_power_passed': power if scenario == 'weak_effect' else None,
                'point_coverage_counts': {s: int(((part[s+'_lo'] <= truth[j]) & (part[s+'_hi'] >= truth[j])).sum()) for j, s in enumerate(STATISTICS)}}
        reports[scenario] = rows
        write_artifact(output/(scenario+'_report.json'), rows, immutable=True)
    for rel, sha in {**plan['source_hashes'], **plan['closed_artifacts']}.items():
        if digest(Path(plan['source_root'])/rel) != sha:
            raise ValueError('source or closed history changed')
    coverage = all(reports[s]['full_refit']['coverage_screen_passed'] for s in SCENARIOS)
    power = reports['weak_effect']['full_refit']['weak_power_passed']
    write_artifact(output/'summary.json', {'status': 'complete', 'worlds': plan['worlds'], 'reports': reports,
        'pilot_screen': 'PASSED_SCREEN' if coverage and power else 'FAILED_SCREEN',
        'market_design_ready': False, 'method_deployed': False, 'market_label_queries': 0,
        'physical_backtest_calls': 0, 'ga_training_launched': False,
        'limitations': ['weighted empirical estimating equations, not regenerated price paths',
            'block20 is one frozen pilot choice, not an inferred optimal dependence length',
            'finite calendar expanding fit may violate asymptotic stationarity/linearity assumptions',
            'no theorem here for this statistic, missing dates, regimes or adaptive search',
            '64 evaluation worlds and approximate reference truth; empirical screening only'],
        'artifact_hashes': {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}}, immutable=True)


def worker(plan_path):
    if not verify_runtime_snapshot(ROOT):
        raise ValueError('private runtime required')
    plan = read_verified_manifest(plan_path)
    if plan['kind'] != METHOD or plan['worlds'] != 576:
        raise ValueError('wrong plan')
    for rel, sha in plan['source_hashes'].items():
        if digest(ROOT/rel) != sha:
            raise ValueError('private source changed')
    output = Path(plan['result_root'])
    try:
        evaluate(output, plan)
        verify_runtime_snapshot(ROOT)
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        write_artifact(output/'failure.json', {'error': str(exc), 'type': type(exc).__name__}, immutable=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path); group.add_argument('--worker-plan', type=Path)
    args = parser.parse_args()
    if args.worker_plan:
        worker(args.worker_plan.resolve())
    else:
        out = args.output.resolve(); runtime = prepare(out)
        result = subprocess.run([sys.executable, '-u', '-B', str(runtime/'scripts/calibrate_ga_weighted_pipeline.py'),
            '--worker-plan', str(runtime/'launch_config.json')], cwd=runtime,
            env={**os.environ, 'PYTHONPATH': str(runtime), 'PYTHONDONTWRITEBYTECODE': '1'})
        write_artifact(out/'worker_exit.json', {'exit_code': result.returncode}, immutable=True)
        raise SystemExit(result.returncode)
