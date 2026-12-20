import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import cost_eval, source_v4
from Reinforcement_Learning.grammar import EXT_V2_FEATURES, FEATURE_SETS, Grammar


def _targets(rows):
    index = pd.date_range("2024-01-01", periods=len(rows), freq="5D")
    return pd.DataFrame(rows, index=index, columns=["A", "B", "C", "D"])


def test_hold_targets_refreshes_only_on_grid_multiples():
    targets = _targets([[0.5, -0.5, 0.0, 0.0], [0.0, 0.0, 0.5, -0.5],
                        [0.25, -0.25, 0.25, -0.25], [0.0, 0.0, 0.0, 0.0]])
    held = cost_eval.hold_targets(targets, 2)
    assert held.iloc[0].tolist() == targets.iloc[0].tolist()
    assert held.iloc[1].tolist() == targets.iloc[0].tolist()
    assert held.iloc[2].tolist() == targets.iloc[2].tolist()
    assert held.iloc[3].tolist() == targets.iloc[2].tolist()
    assert cost_eval.hold_targets(targets, 1).equals(targets)


def test_partial_targets_is_convex_and_preserves_mandate():
    targets = _targets([[0.5, -0.5, 0.0, 0.0], [0.0, 0.0, 0.5, -0.5],
                        [0.25, -0.25, 0.25, -0.25]])
    partial = cost_eval.partial_targets(targets, 0.5)
    assert np.allclose(partial.iloc[0], [0.25, -0.25, 0.0, 0.0])
    assert np.allclose(partial.iloc[1], [0.125, -0.125, 0.25, -0.25])
    assert (partial.abs().sum(axis=1) <= 1 + 1e-12).all()
    assert (partial.sum(axis=1).abs() <= 1e-12).all()


def test_band_targets_holds_small_changes_and_updates_large_ones():
    targets = _targets([[0.5, -0.5, 0.0, 0.0], [0.51, -0.5, 0.0, 0.0],
                        [0.0, 0.0, 0.5, -0.5]])
    banded = cost_eval.band_targets(targets, 0.02)
    assert banded.iloc[1].tolist() == targets.iloc[0].tolist()  # 0.01 move <= 0.02 band
    assert banded.iloc[2].tolist() == targets.iloc[2].tolist()  # 0.51 move > band
    assert (banded.abs().sum(axis=1) <= 1 + 1e-12).all()
    assert (banded.sum(axis=1).abs() <= 1e-12).all()


def test_apply_variant_dispatch():
    targets = _targets([[0.5, -0.5, 0.0, 0.0], [0.0, 0.0, 0.5, -0.5]])
    assert cost_eval.apply_variant(targets, "base").equals(targets)
    assert cost_eval.apply_variant(targets, "hold10").iloc[1].tolist() == targets.iloc[0].tolist()
    assert cost_eval.apply_variant(targets, "hold20").iloc[1].tolist() == targets.iloc[0].tolist()
    assert cost_eval.apply_variant(targets, "partial50").iloc[0].tolist() == [0.25, -0.25, 0.0, 0.0]
    assert cost_eval.apply_variant(targets, "band02").iloc[1].tolist() == targets.iloc[1].tolist()
    assert cost_eval.apply_variant(targets, "smooth5_hold10").iloc[1].tolist() == targets.iloc[0].tolist()


def test_gate_rule_uses_2024_and_drops_placebo_duplicates_and_v3_mirrors():
    frame = pd.DataFrame([
        {"field": name, "coverage_2024": 0.99, "max_abs_corr": 0.4, "ic_2024": value}
        for name, value in [
            ("btc_corr_20d", 0.04), ("btc_corr_20d_v3", 0.04), ("btc_beta_20d", -0.03),
            ("flow_price_location_placebo_5m_daily_v6", -0.02),
            ("market_cap_rank", -0.05), ("log_market_cap_rank", -0.05),
            ("weak_field", 0.004), ("correlated_field", 0.05)]])
    frame.loc[frame.field == "correlated_field", "max_abs_corr"] = 0.95
    selected = source_v4.gate_pass(frame)
    assert selected == ["btc_corr_20d_v3", "btc_beta_20d", "log_market_cap_rank"]


def test_ext_v2_grammar_contains_gated_features():
    grammar = Grammar(16, 10, "ext_v2", completion_mask=True)
    for name in EXT_V2_FEATURES:
        assert name in grammar.feature_names
    assert "btc_corr_20d" not in Grammar(16, 10, "ext_v1").feature_names
    node = grammar.parse_formula("Rank(volume_return_corr_5m_daily_v3)")
    assert node.formula() == "Rank(volume_return_corr_5m_daily_v3)"
    assert len(FEATURE_SETS["ext_v2"]) == len(FEATURE_SETS["ext_v1"]) + len(EXT_V2_FEATURES)


def test_apply_variant_restricts_carried_weight_to_tradable_universe():
    targets = _targets([[0.5, -0.25, -0.25, 0.0], [0.0, 0.0, 0.0, 0.0]])
    tradable = pd.DataFrame(True, index=targets.index, columns=targets.columns)
    tradable.loc[targets.index[1], "B"] = False
    held = cost_eval.apply_variant(targets, "hold10", tradable)
    assert held.iloc[1, 1] == 0.0
    assert abs(held.iloc[1].sum()) < 1e-12
    assert held.iloc[1].abs().sum() <= 1 + 1e-12
    assert held.iloc[0].tolist() == targets.iloc[0].tolist()
