"""Versioned terminal extension; rolling windows still count UTC days."""
from .. import features as daily
from factor_common.data_provider import (INTRADAY_PATH_FIELDS, INTRADAY_PATH_VERSION,
    INTRADAY_PATH_FIELDS_V3, INTRADAY_PATH_VERSION_V3, INTRADAY_EVENT_FIELDS, INTRADAY_EVENT_VERSION,
    INTRADAY_MOMENT_FIELDS, INTRADAY_MOMENT_VERSION, EXTERNAL_DAILY_FIELDS, EXTERNAL_DAILY_VERSION)

RAW_FIELDS = daily.RAW_FIELDS
DERIVED_FIELDS = daily.DERIVED_FIELDS
PATH_FIELDS = frozenset(INTRADAY_PATH_FIELDS)
ALL_PATH_FIELDS = (PATH_FIELDS | frozenset(INTRADAY_PATH_FIELDS_V3) | frozenset(INTRADAY_EVENT_FIELDS)
                   | frozenset(INTRADAY_MOMENT_FIELDS))
ALL_EXTERNAL_FIELDS = frozenset(EXTERNAL_DAILY_FIELDS)
TERMINAL_FIELDS = daily.TERMINAL_FIELDS | ALL_PATH_FIELDS | ALL_EXTERNAL_FIELDS
TERMINAL_HISTORY = dict(daily.TERMINAL_HISTORY, **{name: 0 for name in ALL_PATH_FIELDS | ALL_EXTERNAL_FIELDS})
TERMINAL_DEPENDENCIES = dict(daily.TERMINAL_DEPENDENCIES,
                             **{name: {name} for name in ALL_PATH_FIELDS | ALL_EXTERNAL_FIELDS})
FEATURE_FAMILIES = {
    **daily.FEATURE_FAMILIES,
    "intraday_volatility": frozenset({"realized_vol_5m_daily", "downside_share_5m_daily",
                                      "late_variance_share_5m_daily"}),
    "intraday_path": frozenset({"path_efficiency_5m_daily", "return_autocorr_5m_daily",
                                "close_vwap_gap_5m_daily"}),
    "intraday_activity": frozenset({"volume_concentration_5m_daily", "volume_return_corr_5m_daily"}),
    "intraday_flow": frozenset({"flow_price_corr_5m_daily", "late_flow_shift_5m_daily",
                                "large_volume_flow_5m_daily", "lag_flow_return_corr_5m_daily"}),
}
FEATURE_FAMILIES = {name: fields | {f"{field}_v3" for field in fields if field in INTRADAY_PATH_FIELDS}
                    for name, fields in FEATURE_FAMILIES.items()}
FEATURE_FAMILIES['intraday_pressure_response'] = frozenset(INTRADAY_EVENT_FIELDS)
FEATURE_FAMILIES['intraday_volatility'] |= frozenset(INTRADAY_MOMENT_FIELDS)

# External daily panels (closed-UTC-day derivatives/cross-venue ratios).
# Families are separate from intraday path families so structural family caps
# and economic pairing never mix them with unrelated price/volume mechanisms.
EXTERNAL_FEATURE_FAMILIES = {
    "external_binance_derivatives": frozenset({
        "oi_chg_1d", "oi_chg_intraday_1d", "oi_value_to_quote_volume_1d",
        "taker_lsr_mean_1d", "top_sum_lsr_mean_1d", "count_lsr_mean_1d",
        "top_minus_retail_lsr_1d", "premium_mean_1d", "premium_std_1d",
        "premium_positive_share_1d",
    }),
    "external_bybit_funding": frozenset({
        "bybit_funding_mean_1d", "bybit_funding_last_1d", "funding_spread_1d",
    }),
    "external_bybit_positioning": frozenset({
        "bybit_oi_chg_1d", "bybit_oi_chg_intraday_1d", "bybit_oi_range_1d",
        "bybit_oi_to_turnover_1d", "bybit_oi_share_1d", "bybit_volume_share_1d",
        "bybit_price_gap_1d",
    }),
    "external_cross_venue": frozenset({
        "spot_perp_volume_ratio_1d", "spot_taker_quote_ratio_1d", "spot_perp_basis_1d",
    }),
}
assert frozenset().union(*EXTERNAL_FEATURE_FAMILIES.values()) == ALL_EXTERNAL_FIELDS
FEATURE_FAMILIES.update(EXTERNAL_FEATURE_FAMILIES)


def external_daily_enabled(config):
    enabled = config.get("external_daily_features", False) if isinstance(config, dict) else getattr(config, "external_daily_features", False)
    return bool(enabled)


def configured_external_fields(config):
    return ALL_EXTERNAL_FIELDS if external_daily_enabled(config) else frozenset()


def configured_path_fields(config):
    version = config.get("intraday_aggregation_version", INTRADAY_PATH_VERSION) if isinstance(config, dict) else getattr(config, "intraday_aggregation_version", INTRADAY_PATH_VERSION)
    if version == INTRADAY_EVENT_VERSION:
        return frozenset(INTRADAY_PATH_FIELDS_V3) | frozenset(INTRADAY_EVENT_FIELDS)
    if version == INTRADAY_MOMENT_VERSION:
        return frozenset(INTRADAY_PATH_FIELDS_V3) | frozenset(INTRADAY_MOMENT_FIELDS)
    return frozenset(INTRADAY_PATH_FIELDS_V3 if version == INTRADAY_PATH_VERSION_V3 else INTRADAY_PATH_FIELDS)


def search_terminals(config):
    enabled = config.get("intraday_daily_features", False) if isinstance(config, dict) else getattr(config, "intraday_daily_features", False)
    fields = daily.TERMINAL_FIELDS | configured_path_fields(config) if enabled else daily.TERMINAL_FIELDS
    return fields | configured_external_fields(config)


def stage_fields(config):
    # Always retain daily OHLCV for existing references, accounting and regimes.
    enabled = config.get("intraday_daily_features", False) if isinstance(config, dict) else getattr(config, "intraday_daily_features", False)
    fields = set(RAW_FIELDS | (configured_path_fields(config) if enabled else frozenset())
                 | configured_external_fields(config))
    reference = config.get("reference_factor") if isinstance(config, dict) else getattr(config, "reference_factor", None)
    if reference == "GP_Factor":
        # Future mixed libraries may contain v3 references even in a daily-only search.
        from ..incremental import _gp_factor_library
        from .expression import required_fields
        for _, tree, _, _ in _gp_factor_library():
            fields.update(required_fields(tree))
    return sorted(fields)


def evaluate_terminal(field, data_ctx):
    if field in ALL_PATH_FIELDS or field in ALL_EXTERNAL_FIELDS:
        return data_ctx[field].astype("float64")
    return daily.evaluate_terminal(field, data_ctx)


def expression_families(tree):
    if not tree.children:
        field = tree.field or tree.op
        return frozenset(name for name, fields in FEATURE_FAMILIES.items() if field in fields)
    families = frozenset().union(*(expression_families(child) for child in tree.children))
    if tree.op == "rolling_std" and families == {"price"}:
        return families | {"volatility"}
    return families
