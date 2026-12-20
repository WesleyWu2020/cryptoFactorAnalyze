from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.cost_fitness import rank_complexity, residual_rank_objective
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
from Genetic_Algorithm.daily_intraday.operators import xs_market_mean
from Genetic_Algorithm.economic_bank import simple_bank
from Genetic_Algorithm.evolution import _economic_bank, _semantic_valid, search_terminals
from Genetic_Algorithm.exposure import regression_input, training_residual

CFG = load_config(Path(__file__).parents[2] / "Genetic_Algorithm/configs/external_daily_cmc100_p6.json")


def test_rank_equivalence_after_quality_filter():
    dates = pd.date_range("2024-01-01", periods=366)
    rng = np.random.default_rng(187)
    def panel():
        return pd.DataFrame(rng.normal(size=(366, 48)), index=dates,
                            columns=[str(i) for i in range(48)])

    signal = panel().round(1)
    signal.iloc[::4, :3] = np.nan
    quality = panel() > -1.8
    labels = panel()
    data = SimpleNamespace(quality_eligible=quality, training_styles={"style": panel()})
    raw = signal.where(quality)
    ranked = signal.rank(axis=1, pct=True).where(quality)
    pd.testing.assert_frame_equal(regression_input(raw, "percentile"), regression_input(ranked, "percentile"))
    pd.testing.assert_frame_equal(training_residual(raw, data.training_styles, 20, scale="percentile"),
                                  training_residual(ranked, data.training_styles, 20, scale="percentile"),
                                  check_exact=True)
    assert residual_rank_objective(raw, labels, data, CFG, -1) == residual_rank_objective(
        ranked, labels, data, CFG, -1)
    tree = Node("top_sum_lsr_mean_1d")
    nested = Node("rank", (Node("rank", (tree,)),))
    assert rank_complexity(nested, CFG) == rank_complexity(tree, CFG) == 1
    assert rank_complexity(nested, replace(CFG, residual_input_scale="raw")) == 3


def test_banks_are_disjoint_enabled_and_causal():
    bank = _economic_bank(CFG)
    simple = list(simple_bank(search_terminals(CFG), CFG.windows))
    assert len(simple) == 230 and len(bank) == 72
    assert len({expression_hash(t) for t in [*simple, *bank]}) == 302
    for tree in [*simple, *bank]:
        _semantic_valid(tree, CFG)
    for tree in bank:
        with pytest.raises(ValueError):
            _semantic_valid(tree, replace(CFG, economic_templates=False))
    dates = pd.date_range("2024-01-01", periods=100)
    mask = pd.DataFrame(True, index=dates, columns=list("ABCDE"))
    rng = np.random.default_rng(2)
    features = {name: pd.DataFrame(rng.uniform(.1, 2, mask.shape), index=dates, columns=mask.columns)
                for name in set(CFG.terminal_whitelist) | {"close", "volume", "high", "low"}}
    features["quote_volume"] = features["volume"]
    for tree in bank:
        full = evaluate_tree(tree, features, mask)
        short = evaluate_tree(tree, {k: v.iloc[:80] for k, v in features.items()}, mask.iloc[:80])
        pd.testing.assert_frame_equal(full.iloc[:80], short, check_exact=True)
        assert full.notna().any().any()


def test_market_mean_excludes_ineligible_and_insufficient_breadth():
    frame = pd.DataFrame([[1., 3., 50.], [3., np.nan, 90.]])
    mask = pd.DataFrame([[True, True, False], [True, True, False]])
    result = xs_market_mean(frame, mask)
    assert result.iloc[0].eq(2.).all() and result.iloc[1].isna().all()
