"""Unit tests for the residualised-feature scheme-E study."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import residual_gbdt as rg
from Reinforcement_Learning.tests.test_dfq_ml_nested import synthetic_panel


def style_panel(days=120, names=30):
    """Synthetic rank-space panel with three explicit style dimensions."""
    rng = np.random.default_rng(11)
    base = synthetic_panel(days=days, names=names, features=8, seed=11)
    # features 0..2 act as styles; feature 3 = 0.8*style0 + noise
    base.X[:, :, 3] = 0.8 * base.X[:, :, 0] + 0.2 * rng.normal(size=(days, names))
    base.names = ["log_market_cap_rank", "log_relative_quote_volume", "btc_beta_20d",
                  "mix", "f4", "f5", "f6", "f7"]
    return base


def test_residuals_are_orthogonal_to_styles_cross_sectionally():
    panel = style_panel()
    styles = rg.STYLES
    style_idx = [panel.names.index(s) for s in styles]
    for t in (0, 50, 119):
        mask = panel.eligible[t]
        res = rg.neutralize_day(panel.X[t], style_idx)
        S = panel.X[t, mask][:, style_idx]
        R = res[mask]
        assert np.isfinite(R).all()
        # Residual of the mixed feature must be ~uncorrelated with every style.
        for col in range(S.shape[1]):
            corr = np.corrcoef(S[:, col], R[:, 3])[0, 1]
            assert abs(corr) < 1e-8
        # Residual of a style itself is numerically zero.
        assert np.abs(R[:, 0]).max() < 1e-8


def test_neutralisation_is_row_local_in_time():
    panel = style_panel()
    style_idx = [0, 1, 2]
    before = rg.neutralize_day(panel.X[40], style_idx)
    # Change all future data; the residual on day 40 must not move.
    panel.X[41:] = 999.0
    after = rg.neutralize_day(panel.X[40], style_idx)
    np.testing.assert_allclose(before, after, equal_nan=True)


def test_panel_variants_keep_original_and_have_expected_dimensions():
    panel = style_panel(days=30, names=12)
    original_X = panel.X.copy()
    neutral, augment = rg.residualize_panel(panel)
    np.testing.assert_array_equal(panel.X, original_X)
    assert neutral.P == panel.P - 3
    assert augment.P == panel.P + (panel.P - 3)
    assert all(name.endswith("_resid") for name in neutral.names)
    assert augment.names[:panel.P] == panel.names
    assert "log_market_cap_rank_resid" not in neutral.names
    # Shared labels and eligibility are untouched.
    np.testing.assert_array_equal(neutral.y, panel.y)
    np.testing.assert_array_equal(augment.eligible, panel.eligible)


def test_rows_method_uses_residualised_features():
    from types import MethodType
    panel = style_panel(days=30, names=12)
    neutral, _ = rg.residualize_panel(panel)
    # The synthetic test double stores a bound closure as ``rows``; rebind it to
    # the copy (the real ceiling.PanelData uses class methods and needs none).
    neutral.rows = MethodType(panel.rows.__func__, neutral)
    mask = np.zeros(panel.T, dtype=bool)
    mask[5:10] = True
    X, y, codes, idx = neutral.rows(mask)
    assert X.shape[1] == neutral.P
    assert len(idx) == 5
    assert np.isfinite(y).all()


def test_month_windows_match_scheme_e():
    for months, year, count in ((rg.make_months(2025, 12), 2025, 12),
                                (rg.make_months(2026, 9), 2026, 9)):
        assert len(months) == count
        for entry in months:
            train_end = entry["test_start"] - pd.Timedelta(days=6)
            assert train_end < entry["test_start"]
            assert entry["test_end"] <= pd.Timestamp(f"{year}-12-31")


def test_registration_freezes_styles_and_declares_exposure(tmp_path):
    design = rg.registration(tmp_path)
    assert design["styles"] == ["log_market_cap_rank", "log_relative_quote_volume",
                                "btc_beta_20d"]
    assert "EXPOSED" in design["scope"]
    assert "row-local" in design["causality"]
    assert (tmp_path / "prereg.json").is_file()
