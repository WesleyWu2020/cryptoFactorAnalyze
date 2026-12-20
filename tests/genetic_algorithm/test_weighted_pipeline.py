import numpy as np
import pandas as pd
import pytest
from factor_common.research.evidence import _ridge_predictions
from Genetic_Algorithm.pressure_diagnostic import diagnose
from scripts.check_ga_pressure_support import diagnostic_contract
from scripts.diagnose_ga_pipeline_uncertainty import benchmark_inputs
from scripts.calibrate_ga_weighted_pipeline import (lineage_audit, block_weights,
    context, refit_loss, replicate_statistics, basic_interval)


@pytest.fixture(scope='module')
def sample():
    panels, target, _ = benchmark_inputs(1120001, 'weak_effect')
    result = diagnose(panels, target, diagnostic_contract())
    return panels, target, result, context(panels, target, result)


def test_source_duplicate_evades_pseudo_maturity_and_seams_break_history():
    identity = lineage_audit(np.arange(361))
    assert identity['safe_to_copy_without_source_audit']
    repeated = lineage_audit(np.resize(np.arange(40, 60), 361))
    assert repeated['warmup_crosses_source_seam_dates'] > 300
    assert repeated['label_crosses_source_seam_dates'] > 50
    assert all(f['pseudo_mature'] and len(f['same_source_signal_in_train_and_test']) == 20 for f in repeated['folds'])
    assert not repeated['safe_to_copy_without_source_audit']


def test_positive_shared_blocks_deterministic_without_calendar_reordering():
    a = block_weights(361, 30, 1120001)
    np.testing.assert_array_equal(a, block_weights(361, 30, 1120001))
    assert a.shape == (30, 361) and (a > 0).all()
    for row in a:
        starts = np.r_[0, np.flatnonzero(np.diff(row) != 0)+1, 361]
        assert np.all(np.diff(starts)[1:-1] == 20)
    assert not np.array_equal(a, block_weights(361, 30, 1120002))


def test_all_ones_refit_exact_original_loss_and_uniform_scaling_invariance(sample):
    ctx = sample[3]
    loss = refit_loss(ctx, np.ones((1, 361)))[0]
    np.testing.assert_allclose(loss, ctx['loss'], atol=1e-14, rtol=0)
    w = block_weights(361, 4, 1120001)
    np.testing.assert_allclose(refit_loss(ctx, w), refit_loss(ctx, 17*w), atol=1e-14, rtol=0)
    full, fixed = replicate_statistics(ctx, np.ones((1, 361)))
    original = np.r_[ctx['slopes'].mean(axis=0), ctx['loss'].mean()]
    np.testing.assert_allclose(full[0], original, atol=1e-14, rtol=0)
    np.testing.assert_allclose(fixed[0], original, atol=1e-14, rtol=0)


def test_weighted_sufficient_moments_match_direct_cell_ridge_and_loss(sample):
    ctx = sample[3]; w = block_weights(361, 2, 1120002)
    fast, fits = refit_loss(ctx, w, return_fits=True)
    offset = 0
    for j, (train, test) in enumerate(ctx['folds']):
        tm = ctx['mask'] & train[:, None]; vm = ctx['mask'] & test[:, None]
        xx = ctx['x_cells'][tm]; yy = ctx['y_cells'][tm]; xt = ctx['x_cells'][vm]
        days = np.nonzero(tm)[0]; counts = ctx['mask'].sum(axis=1)
        for r in range(2):
            cell_w = w[r, days]/counts[days]; cell_w /= cell_w.sum()
            pred, fit = _ridge_predictions(xx, yy, xt, cell_w, 1., scale_floor=0.)
            y = ctx['y_cells'][vm]
            delta = (y-pred[0])**2-(y-pred[1])**2
            vd = np.nonzero(vm)[0]
            direct = pd.Series(delta).groupby(vd).mean().to_numpy()
            np.testing.assert_allclose(fast[r, offset:offset+test.sum()], direct, atol=1e-14, rtol=0)
            np.testing.assert_allclose(fits[j]['means'][r], fit['means'], atol=5e-13, rtol=0)
            np.testing.assert_allclose(fits[j]['scales'][r], fit['scales'], atol=5e-13, rtol=0)
        offset += test.sum()


def test_weighted_full_refit_changes_future_models_not_purge_or_first_fit(sample):
    panels, target, result, ctx = sample
    altered = target.copy()
    altered.loc['2024-10-01':] = -altered.loc['2024-10-01':]
    other = diagnose(panels, altered, diagnostic_contract())
    second = context(panels, altered, other)
    w = block_weights(361, 3, 1120001)
    _, a = refit_loss(ctx, w, return_fits=True); _, b = refit_loss(second, w, return_fits=True)
    for ac, bc in zip(a[0]['raw_coefficients'], b[0]['raw_coefficients']):
        np.testing.assert_array_equal(ac, bc)
    assert not np.array_equal(a[3]['raw_coefficients'][1], b[3]['raw_coefficients'][1])
    for fold in result['folds']:
        assert pd.Timestamp(fold['max_train_exit']) < pd.Timestamp(fold['prediction_start'])
    full, fixed = replicate_statistics(ctx, w)
    np.testing.assert_array_equal(full[:, :2], fixed[:, :2])
    assert not np.allclose(full[:, 2], fixed[:, 2], atol=1e-9)


@pytest.mark.parametrize('weights', [np.zeros((1, 361)), np.ones((1, 360)), np.full((1, 361), np.nan), -np.ones((1, 361))])
def test_bad_weights_refused_without_dropping(sample, weights):
    with pytest.raises(ValueError):
        refit_loss(sample[3], weights)


def test_missing_calendar_or_missing_statistic_not_compressed(sample):
    panels, target, result, _ = sample
    bad = {k: v.copy() for k, v in panels.items()}
    bad['quality'].loc['2024-11-01'] = False
    with pytest.raises(ValueError, match='complete supported'):
        context(bad, target, result)
    modified = {**result, 'daily_losses': result['daily_losses'].copy()}
    modified['daily_losses'].iloc[0, 2] = np.nan
    with pytest.raises(ValueError, match='missing daily'):
        context(panels, target, modified)


def test_basic_interval_preserves_point_uses_all_registered_replicates():
    x = np.tile(np.arange(999)[:, None]/998, (1, 3))
    interval = basic_interval(np.ones(3), x)
    np.testing.assert_allclose(interval, np.tile([1+.05/6, 2-.05/6], (3, 1)))
    with pytest.raises(ValueError):
        basic_interval(np.ones(3), x[:-1])


def test_compressed_calendar_refused(sample):
    panels, target, result, _ = sample
    reduced = {k: v.drop(pd.Timestamp('2024-11-01')) for k, v in panels.items()}
    with pytest.raises(ValueError, match='complete frozen'):
        context(reduced, target.drop(pd.Timestamp('2024-11-01')), result)
