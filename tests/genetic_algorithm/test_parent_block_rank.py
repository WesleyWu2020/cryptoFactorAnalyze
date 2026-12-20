from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.cost_fitness import parent_quarter_sharpes
from Genetic_Algorithm.daily_intraday.expression import Node
from Genetic_Algorithm.evolution import Candidate, parent_tournament_winner


def test_rank_changes_only_winner_of_eligible_contest():
    flash = Candidate(Node("close"), "a", (8, 1, -1))
    steady = Candidate(Node("open"), "b", (7, 4, -1))
    failed = Candidate(Node("volume"), "c", (10, 10, -1), False)
    quarter = ["2024Q2", "2024Q3", "2024Q4"]
    data = {k: {"parent_quarter_sharpes": dict(zip(quarter, v))}
            for k, v in {"a": [20, 1, 2], "b": [5, 4, 6], "c": [99, 99, 99]}.items()}
    assert parent_tournament_winner([flash, steady, failed], data, True, flash) == steady
    assert parent_tournament_winner([flash, steady], data, False, flash) == flash
    assert parent_tournament_winner([flash, flash, failed], data, True, flash) == flash
    assert parent_tournament_winner([flash, steady, failed], data, True, failed) == failed


def test_rank_ties_and_missing_quarters_fall_back():
    a = Candidate(Node("close"), "a", (8, 1, -1))
    b = Candidate(Node("open"), "b", (7, 4, -1))
    data = {"a": {"parent_quarter_sharpes": {"Q1": 1, "Q2": 1, "Q3": 1}},
            "b": {"parent_quarter_sharpes": {"Q1": 2, "Q2": 1, "Q3": 0}}}
    assert parent_tournament_winner([a, b], data, True, a) == a
    data["b"]["parent_quarter_sharpes"]["Q3"] = float("nan")
    assert parent_tournament_winner([a, b], data, True, a) == a


def test_quarter_scoring_excludes_boundary_and_incomplete_trade_cycles():
    q = pd.date_range("2024-04-01", "2024-06-30")
    vals = pd.Series(np.random.default_rng(11).normal(.001, .01, len(q)), index=q)
    profile = SimpleNamespace(anchor_date="2024-01-01", rebalance_days=3, signal_delay_days=1)
    result = parent_quarter_sharpes(vals, profile, min_days=45)
    assert set(result) == {"2024Q2"}
    vals.loc[["2024-04-01", "2024-04-02", "2024-04-03",
              "2024-06-29", "2024-06-30"]] = 9.
    assert parent_quarter_sharpes(vals, profile, min_days=45) == result
    assert parent_quarter_sharpes(vals, profile, min_days=90) == {}


def test_parent_switch_scope_and_default():
    assert SearchConfig().parent_block_rank is False
    with pytest.raises(ValueError, match="continuous"):
        SearchConfig(parent_block_rank=True)
    with pytest.raises(TypeError, match="boolean"):
        SearchConfig(parent_block_rank="true")
