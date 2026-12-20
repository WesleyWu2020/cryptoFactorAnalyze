from Reinforcement_Learning.dfq_bucket_shared.objective import (
    bucket_signature, independent_bucket_prior, window_label,
)
from Reinforcement_Learning.grammar import Grammar


def test_window_bins_are_fixed_and_boundaries_are_inclusive():
    assert [window_label(value) for value in (1, 5, 6, 20, 21, 60, 61, 120)] == [
        "W001_005", "W001_005", "W006_020", "W006_020",
        "W021_060", "W021_060", "W061_120", "W061_120",
    ]
    assert window_label(121) == "N:121"


def test_bucket_signature_merges_windows_but_preserves_operator_and_family():
    grammar = Grammar(feature_set="ext_v1")
    short = grammar.parse_formula("Add(TsMean(close, 10), Rank(taker_share))")
    medium = grammar.parse_formula("Add(TsMean(ret1, 20), Rank(taker_share))")
    other = grammar.parse_formula("Mul(TsMean(close, 10), Rank(taker_share))")
    assert bucket_signature(short) == bucket_signature(medium)
    assert "W006_020" in bucket_signature(short)
    assert bucket_signature(short) != bucket_signature(other)


def test_prior_uses_independent_seed_support():
    rows = []
    for seed, net in ((41, 2.0), (42, 1.0), (43, -1.0)):
        rows.append({"seed": seed, "net_evaluated": True, "bucket_signature": "shared",
                     "components": {"n": net},
                     "folds": [{"net_bp": value} for value in (net, net, net)]})
    prior = independent_bucket_prior(rows)
    assert prior["shared"]["net_evaluated_seed_count"] == 3
    assert prior["shared"]["net_positive_seed_count"] == 2
