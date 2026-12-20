"""Daily-only trees use the untouched evaluator; path trees use v3 terminals."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .. import evaluator as daily
from . import operators
from . import features
from .expression import expression_hash, required_fields, validate_tree


def _apply(node, data_ctx, eligible):
    if node.op not in operators.OPERATORS:
        return features.evaluate_terminal(node.field or node.op, data_ctx)
    children = [_apply(child, data_ctx, eligible) for child in node.children]
    if node.op == "xs_beta_neutral":
        return operators.OPERATORS[node.op](children[0], children[1], eligible)
    if node.op in {"rank", "cross_sectional_zscore", *operators.CS_OPERATORS}:
        return operators.OPERATORS[node.op](children[0], eligible)
    if node.op in operators.WINDOW_OPERATORS:
        return operators.OPERATORS[node.op](*children, node.window)
    return operators.OPERATORS[node.op](*children)


def evaluate_tree(node, data_ctx, eligible, cache=None, *, cache_bytes=268435456):
    def extended_operator(tree):
        return tree.op in operators.EXTENDED_OPERATORS or any(extended_operator(child) for child in tree.children)
    required = required_fields(node)
    # The frozen v2 evaluator only knows daily terminals; path and external
    # daily panels are evaluated here with the daily_intraday terminal layer.
    if not (required & (features.ALL_PATH_FIELDS | features.ALL_EXTERNAL_FIELDS)) and not extended_operator(node):
        return daily.evaluate_tree(node, data_ctx, eligible, cache, cache_bytes=cache_bytes)
    validate_tree(node, {"max_depth": 10000, "max_nodes": 10000, "max_history": 10000000})
    if cache_bytes < 0:
        raise ValueError("cache_bytes must be non-negative")
    if not isinstance(data_ctx, dict) or not isinstance(eligible, pd.DataFrame):
        raise TypeError("data_ctx must be a dict and eligible a DataFrame")
    daily._validate_causal_index("eligible", eligible)
    daily._validate_eligibility_values(eligible)
    for name, frame in data_ctx.items():
        if isinstance(frame, pd.DataFrame):
            daily._validate_causal_index(name, frame)
    for name in required_fields(node):
        frame = data_ctx.get(name)
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"missing required panel: {name}")
        if not frame.index.equals(eligible.index) or not frame.columns.equals(eligible.columns):
            raise ValueError(f"required panel axes differ: {name}")
    eligible = eligible.fillna(False).astype(bool)
    key = None
    if cache is not None:
        daily._trim_cache(cache, cache_bytes)
        root = Path(__file__).parent
        runtime = hashlib.sha256(b"".join((root / name).read_bytes()
            for name in ("evaluator.py", "expression.py", "features.py", "operators.py"))).hexdigest()
        key = ("intraday-daily-v3", expression_hash(node), daily._ctx_fingerprint(data_ctx),
               runtime, daily._operator_source_hash(), daily._features_source_hash(),
               daily._expression_source_hash(), daily._evaluator_source_hash(),
               daily._eligible_fingerprint(eligible))
        if key in cache:
            value = cache.pop(key)
            cache[key] = value
            return value.copy()
    result = _apply(node, data_ctx, eligible).astype("float64").where(eligible)
    # Raw external panels can carry non-finite source cells (e.g. OI change with
    # a zero denominator) and overflow can appear in deep arithmetic chains.
    # Factor values are defined as finite or missing; archives reject infinity.
    result = result.replace([np.inf, -np.inf], np.nan)
    if cache is not None:
        daily._cache_put(cache, key, result.copy(), cache_bytes)
    return result
