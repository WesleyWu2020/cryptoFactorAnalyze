"""P6 daily hypotheses. All legs use the same closed signal day and trailing data."""
from functools import lru_cache

from .daily_intraday.expression import Node, canonical_tree
from .daily_intraday.features import ALL_EXTERNAL_FIELDS

# signal, related derivative/flow field, local market condition
TRIPLES = (
    ("premium_mean_1d", "bybit_funding_mean_1d", "range_relative"),
    ("premium_std_1d", "funding_spread_1d", "volume_relative_20"),
    ("top_sum_lsr_mean_1d", "count_lsr_mean_1d", "range_relative"),
    ("taker_lsr_mean_1d", "spot_taker_quote_ratio_1d", "return_1d"),
    ("bybit_oi_chg_1d", "oi_chg_1d", "volume_relative_20"),
    ("bybit_volume_share_1d", "bybit_oi_share_1d", "return_1d"),
    ("spot_perp_basis_1d", "bybit_price_gap_1d", "range_relative"),
    ("spot_perp_volume_ratio_1d", "oi_value_to_quote_volume_1d", "volume_relative_20"),
)


def simple_bank(fields, windows):
    """Enumerate one raw field and three statistics for each field/window."""
    for field in sorted(set(fields) & ALL_EXTERNAL_FIELDS):
        leaf = Node(field)
        yield leaf
        for window in windows:
            for op in ("rolling_mean_available", "rolling_median_available", "rolling_std_available"):
                yield Node(op, (leaf,), window=window)


@lru_cache(maxsize=32)
def economic_bank(fields, windows):
    bank = {}
    for a, b, state in TRIPLES:
        if not {a, b, state, "return_1d"} <= set(fields):
            continue
        for window in windows:
            def anomaly(field):
                leaf = Node(field)
                median = Node("rolling_median_available", (leaf,), window=window)
                return Node("centered_rank", (Node("subtract", (leaf, median)),))

            spread = Node("subtract", (anomaly(a), anomaly(b)))
            condition = Node("context_rank", (Node(state),))
            market = Node("xs_market_mean", (Node("return_1d"),))
            trend = Node("rolling_mean_available", (market,), window=window)
            for role, tree in (
                ("divergence", spread),
                ("conditional", Node("multiply", (spread, condition))),
                ("market_trend", Node("multiply", (spread, trend))),
            ):
                bank[canonical_tree(tree)] = f"{role}/{a}/{b}/{window}"
    return bank
