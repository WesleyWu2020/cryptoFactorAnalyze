"""Boundary and paired metric tests for the cross-quarter reward."""
import numpy as np
import pandas as pd
import pytest

from factor_common.grouping import target_weights
from factor_common.profiles import resolve_profile
from Reinforcement_Learning.dfq_robustness.common import label_days
from Reinforcement_Learning.dfq_robustness.temporal_reward import (
    RewardAdapter, fold_plan, isolated_direction, paired_rank, paired_tail, reward_score,
)
from Reinforcement_Learning.grammar import Grammar


def test_quarter_plan_purges_last_six_days():
    from types import SimpleNamespace

    plan = fold_plan("2024-01-01", "2024-12-31")
    assert [str(f.fit_end.date()) for f in plan] == ["2024-03-31", "2024-06-30", "2024-09-30"]
    market = SimpleNamespace(open=pd.DataFrame(index=pd.date_range("2024-01-01", "2024-12-31")))
    for fold in plan:
        assert label_days(market, "2024-01-01", fold.fit_end)[-1] == fold.fit_end - pd.Timedelta(days=6)
        assert label_days(market, fold.start, fold.end)[-1] == fold.end - pd.Timedelta(days=6)
    assert len(fold_plan("2024-01-01", "2024-06-30")) == 1
    assert len(fold_plan("2024-01-01", "2025-06-30")) == 3


@pytest.mark.parametrize(("net", "expected"), [(1, .430), (-1, .230), (None, .41875)])
def test_registered_reward_example(net, expected):
    # Fast subset renormalizes the four retained weights by 0.80 and charges
    # the length/coverage penalty once, so net=None gives .355/.80 - .025.
    assert reward_score(.0025, 5, net, .5, .6, 8, 16, 0., .85) == pytest.approx(expected)


def test_heads_and_tails_with_ties_and_three_missing_label_cases():
    dates = pd.date_range("2024-01-01", periods=3)
    columns = list("abcdefghij")
    ranked = np.tile(np.arange(10, dtype=float) + 1, (3, 1))
    profile = resolve_profile("perp_1d", {"n_groups": 5, "group_tie_policy": "symmetric_fractional"})
    old = target_weights(pd.DataFrame(ranked, index=dates, columns=columns), profile)["long_short"].to_numpy()
    new = target_weights(pd.DataFrame(-ranked, index=dates, columns=columns), profile)["long_short"].to_numpy()
    labels = ranked / 100
    labels[1, 0] = np.nan
    labels[2, 4] = np.nan
    np.testing.assert_allclose(paired_tail(new, old, labels), [-1600., np.nan, -1600.])
    np.testing.assert_allclose(paired_tail(old, old, labels), [0., np.nan, 0.])
    tie = ranked.copy()
    tie[:, 1] = tie[:, 2]
    tied = target_weights(pd.DataFrame(tie, index=dates, columns=columns), profile)["long_short"]
    np.testing.assert_allclose(tied.iloc[:, 1], tied.iloc[:, 2])


def test_rank_uses_identical_pairs_and_rejects_small_sections():
    a = np.arange(10, dtype=float)[None, :]
    b = -a
    usable = np.full_like(a, True, dtype=bool)
    assert paired_rank(a, b, a, usable)[0] == pytest.approx(2.)
    usable[:, :3] = False
    assert np.isnan(paired_rank(a, b, a, usable)[0])


def test_isolation_and_duplicate_feedback():
    from types import SimpleNamespace

    grammar = Grammar()
    ast = grammar.parse_formula("Add(ret1, close)")
    duplicate = grammar.parse_formula("Add(close, ret1)")

    class FakePool:
        def __init__(self):
            self.members = [SimpleNamespace(node=grammar.parse_formula("Neg(ret1)"))]
            self.weights = [1.0]

        def propose(self, node):
            self.members = self.members + [SimpleNamespace(node=node)]
            self.weights = self.weights + [-.10]
            return {"reason": "accepted", "reward": 1.0}

    pool = FakePool()
    assert isolated_direction(pool, ast)["direction"] == -1
    assert len(pool.members) == 1
    scorer = SimpleNamespace(fast=True, evaluate=lambda _: {"reward": .2, "status": "ok"})
    proxy = RewardAdapter(pool, scorer)
    assert proxy.propose(ast)["reward"] == .2
    event = proxy.propose(duplicate)
    assert event["reward"] == -.25
    assert event["original_reward"] == 1.
    assert len(pool.members) == 3
