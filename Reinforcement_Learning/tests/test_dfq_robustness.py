import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_robustness.alpha import blend, budget, residual, signed_overlap
from Reinforcement_Learning.dfq_robustness.common import FOLDS
from Reinforcement_Learning.dfq_robustness.dynamic import Health, block_icir, cap
from Reinforcement_Learning.dfq_robustness.selection import max_test


def test_monthly_health_recovers_only_after_confirmations():
    health = Health()
    health.update(-.3, .1)
    assert health.b == pytest.approx(.4)
    assert health.c == .25
    health.update(-.1, -.1)
    health.update(np.nan, -.1)
    health.update(-.1, -.1)
    assert health.state == "stopped" and health.c == 0.
    health.update(.1, .1)
    health.update(.1, .1)
    assert health.state == "trial" and health.c == .25
    health.update(.1, -.1)
    assert health.state == "stopped" and health.c == 0.
    for _ in range(3):
        health.update(.1, .1)
    assert health.state == "normal" and health.c == pytest.approx(.6)


def test_block_icir_and_concentration():
    end = pd.Timestamp("2025-01-01")
    dates = pd.date_range(end=end, periods=90)
    assert block_icir(pd.Series(.03, index=dates), end, 90) == pytest.approx(1.5)
    assert np.isnan(block_icir(pd.Series(.03, index=dates[-40:]), end, 90))
    np.testing.assert_allclose(cap(np.array([-4., 1., 1.])), [-.5, .25, .25])
    np.testing.assert_allclose(cap(np.array([0., 1., 0.])), 0.)


def test_residual_discards_anchor_and_keeps_orthogonal_signal():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2025-01-01", periods=6)
    x, y, z = [pd.DataFrame(rng.standard_normal((6, 20)), index=dates) for _ in range(3)]
    mask = x.notna()
    projected, quality = residual(3 * x - y, [x, y], mask)
    assert projected.isna().all(axis=None)
    assert all(row[2] == "negligible" for row in quality)
    projected, quality = residual(x + y + z, [x, y], mask)
    assert projected.notna().all(axis=None)
    assert max(row[-1] for row in quality) < 1e-8


def test_budget_and_reverse_holdings():
    rng = np.random.default_rng(1)
    base = pd.DataFrame({"net_bp": rng.standard_normal(80)})
    assert budget(base, 2 * base, .2)[0] == pytest.approx(1 / 9)
    assert budget(base, 0 * base, .2)[0] == 0.
    targets = pd.DataFrame([[.5, -.5, 0.]] * 5)
    assert signed_overlap(targets, -targets) == 1.


def test_blend_preserves_base_with_zero_budget_and_nets_opposing_positions():
    class Targets:
        def targets(self, frame):
            return frame

    base = pd.DataFrame([[.5, -.5, 0.], [.5, -.5, 0.]])
    add = pd.DataFrame([[-.5, .5, 0.], [0., 0., 0.]])
    pd.testing.assert_frame_equal(blend(Targets(), base, add, 0.), base)
    actual = blend(Targets(), base, add, .3)
    np.testing.assert_allclose(actual, [[.2, -.2, 0.], [.5, -.5, 0.]])


def test_max_test_uses_all_coverage_qualified_candidates():
    rng = np.random.default_rng(1)
    segments = np.split(np.arange(75), 3)
    records = []
    for mean in (.03, 0., -.01):
        series = rng.normal(mean, .02, 75)
        records.append({"series": series, "ic": [series[s].mean() for s in segments], "valid": True})
    gates = max_test(records, segments, draws=1000)
    assert gates["family"] == 3
    assert [r["max_t_pass"] for r in records] == [True, False, False]
    assert FOLDS[-1][3] == pd.Timestamp("2025-12-31")
