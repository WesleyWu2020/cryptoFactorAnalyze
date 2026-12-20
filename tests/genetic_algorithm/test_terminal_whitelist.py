import numpy as np
import pytest

from Genetic_Algorithm.baselines import fixed_baselines
from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.daily_intraday.expression import Node
from Genetic_Algorithm.evolution import _random_tree, _semantic_valid, _structured_mutation, search_terminals, terminal_fields
from factor_common.data_provider import INTRADAY_MOMENT_FIELDS


def test_terminal_whitelist_constrains_generation_mutation_and_baselines():
    fields = tuple(sorted(INTRADAY_MOMENT_FIELDS))
    cfg = SearchConfig(intraday_daily_features=True, intraday_aggregation_version="closed_utc_realized_moments_v5",
                       search_space="intraday", terminal_whitelist=fields, semantic_generation=True, fitness_mode="all_costs_sharpe",
                       family_diversity=True, constrained_templates=True, structured_mutation=True,
                       windows=(10, 20, 40), intraday_tolerant_operators=True)
    assert search_terminals(cfg) == set(fields)
    assert all(terminal_fields(t) <= set(fields) for t in fixed_baselines(cfg))
    with pytest.raises(ValueError, match="disabled search terminals"):
        _semantic_valid(Node("realized_vol_5m_daily_v3"), cfg)
    rng = np.random.default_rng(49)
    for _ in range(50):
        tree = _random_tree(rng, cfg)
        _semantic_valid(tree, cfg)
        assert terminal_fields(tree) <= set(fields)
        for kind in ("window", "field", "prune", "subtree"):
            changed = _structured_mutation(tree, kind, rng, cfg)
            _semantic_valid(changed, cfg)
            assert terminal_fields(changed) <= set(fields)


def test_terminal_whitelist_rejects_empty_unknown_and_disabled_features():
    with pytest.raises(ValueError, match="terminal_whitelist"):
        SearchConfig(terminal_whitelist=[])
    with pytest.raises(ValueError, match="terminal_whitelist"):
        SearchConfig(terminal_whitelist=["not_a_feature"])
    with pytest.raises(ValueError, match="terminal_whitelist"):
        SearchConfig(terminal_whitelist=[next(iter(INTRADAY_MOMENT_FIELDS))])
    assert "close" in search_terminals(SearchConfig())
