"""Typed RPN and causal evaluation for the enabled DFQ vocabulary."""
from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np
import pandas as pd

from Genetic_Algorithm import operators as ga

VERSION = f"dfq-rpn-v1-ga{ga.GP_SEMANTICS_VERSION}"
WINDOWS = (5, 10, 20, 40, 60)
RAW_FIELDS = ("open", "high", "low", "close", "volume", "quote_volume",
              "trade_count", "taker_buy_quote_volume", "funding")
FEATURES = RAW_FIELDS + ("ret1", "amihud", "log_relative_quote_volume",
                         "range_fraction", "taker_share")

# Intraday (5m-aggregated) panel names. They are only reachable when the caller
# explicitly asks for ``feature_set="ext_v1"``; the default ``legacy`` grammar
# keeps the exact 84-action vocabulary archived in ``vocabulary.json``.
EXT_FEATURES = ("rv_5m", "bpv_ratio", "jump_count", "intraday_skew", "vol_concentration",
                "taker_imbalance_autocorr", "intraday_drawdown", "overnight_gap",
                "amihud_intraday")
# Additional information-source panels admitted by the v4 gate: cross-asset BTC
# beta/correlation and market-cap rank plus selected intraday flow/location
# fields that passed the coverage / redundancy / consistency screen.
EXT_V2_FEATURES = ("btc_beta_20d", "btc_beta_60d", "btc_corr_20d", "btc_corr_60d",
                   "rel_btc_20d", "volume_concentration_5m_daily_v3",
                   "volume_return_corr_5m_daily_v3", "log_market_cap_rank")
# External daily derivatives panels admitted by the P0 field audit
# (scripts/audit_dfq_external_fields.py; outputs/dfq_ext_v3_2026_12_20/field_audit.json).
# 21 of 23 archived fields pass coverage/redundancy; oi_chg_1d and
# bybit_oi_chg_intraday_1d are dropped as near-duplicates (|rho| >= 0.997).
EXTERNAL_FEATURES = (
    "oi_chg_intraday_1d", "oi_value_to_quote_volume_1d",
    "taker_lsr_mean_1d", "top_sum_lsr_mean_1d", "count_lsr_mean_1d",
    "top_minus_retail_lsr_1d",
    "premium_mean_1d", "premium_std_1d", "premium_positive_share_1d",
    "bybit_funding_mean_1d", "bybit_funding_last_1d", "funding_spread_1d",
    "bybit_oi_chg_1d", "bybit_oi_range_1d", "bybit_oi_to_turnover_1d",
    "bybit_oi_share_1d", "bybit_volume_share_1d", "bybit_price_gap_1d",
    "spot_perp_volume_ratio_1d", "spot_taker_quote_ratio_1d", "spot_perp_basis_1d",
)
ALL_EXT_FEATURES = EXT_FEATURES + EXT_V2_FEATURES + EXTERNAL_FEATURES
FEATURE_SETS = {"legacy": FEATURES, "ext_v1": FEATURES + EXT_FEATURES,
                "ext_v2": FEATURES + EXT_FEATURES + EXT_V2_FEATURES,
                "ext_v3": FEATURES + ALL_EXT_FEATURES}
# ``ext_v1``/``ext_v2`` keep their archived version string; new vocabularies get
# their own so frozen runs cannot be replayed against a changed feature set.
FEATURE_SET_VERSION = "dfq-features-ext-v1"
FEATURE_SET_VERSIONS = {"ext_v1": FEATURE_SET_VERSION, "ext_v2": FEATURE_SET_VERSION,
                        "ext_v3": "dfq-features-external-v1"}


def feature_set_version(name: str) -> str:
    if name not in FEATURE_SET_VERSIONS:
        raise ValueError(f"feature_set {name!r} has no vocabulary version")
    return FEATURE_SET_VERSIONS[name]


class Kind(str, Enum):
    PANEL = "panel"
    WINDOW = "window"
    OPERATOR = "operator"
    CONTROL = "control"


@dataclass(frozen=True)
class Node:
    name: str
    args: tuple[Node | int, ...] = ()

    def formula(self) -> str:
        if not self.args:
            return self.name
        return f"{self.name}({', '.join(x.formula() if isinstance(x, Node) else str(x) for x in self.args)})"

    def rpn(self) -> tuple[str | int, ...]:
        children = tuple(token for x in self.args for token in (x.rpn() if isinstance(x, Node) else (x,)))
        return (*children, self.name)

    def record(self) -> dict:
        return {"name": self.name, "args": [x.record() if isinstance(x, Node) else x for x in self.args]}

    def operator_depth(self) -> int:
        """Maximum number of nested operators; terminal panels have depth zero."""
        children = [x.operator_depth() for x in self.args if isinstance(x, Node)]
        return (1 if self.name in OPERATORS else 0) + max(children, default=0)

    def window_counts(self) -> dict[int, int]:
        """Count numeric window usages in the complete operator tree."""
        counts: dict[int, int] = {}
        if self.name in OPERATORS:
            for arg, kind in zip(self.args, OPERATORS[self.name].signature, strict=True):
                if kind == Kind.WINDOW and type(arg) is int:
                    counts[arg] = counts.get(arg, 0) + 1
        for child in self.args:
            if isinstance(child, Node):
                for window, count in child.window_counts().items():
                    counts[window] = counts.get(window, 0) + count
        return counts

    def repeats_window(self) -> bool:
        return any(count > 1 for count in self.window_counts().values())

    def repeats_unary(self) -> bool:
        return (
            self.name in OPERATORS
            and OPERATORS[self.name].signature == (Kind.PANEL,)
            and isinstance(self.args[0], Node)
            and self.args[0].name == self.name
        ) or any(x.repeats_unary() for x in self.args if isinstance(x, Node))


@dataclass(frozen=True)
class Operator:
    signature: tuple[Kind, ...]
    func: Callable
    needs_mask: bool = False


P = Kind.PANEL
W = Kind.WINDOW


def _log(x):
    return np.log(x.where(x > 0))


def _vwap_reversal(a, b, c, d):
    return ga.safe_div(ga.safe_div(a, b), ga.safe_div(c, d)) - 1


OPERATORS = {
    "Add": Operator((P, P), ga.add),
    "Sub": Operator((P, P), ga.subtract),
    "Mul": Operator((P, P), ga.multiply),
    "Div": Operator((P, P), ga.safe_div),
    "VwapReversal": Operator((P, P, P, P), _vwap_reversal),
    "Abs": Operator((P,), ga.absolute),
    "Neg": Operator((P,), ga.negate),
    "Log": Operator((P,), _log),
    "Rank": Operator((P,), ga.cross_sectional_rank, True),
    "CsZ": Operator((P,), ga.cross_sectional_zscore, True),
    "Lag": Operator((P, W), ga.lag),
    "Delta": Operator((P, W), ga.delta),
    "TsPct": Operator((P, W), lambda x, w: ga.safe_div(x, x.shift(w)) - 1),
    "TsMean": Operator((P, W), ga.rolling_mean),
    "TsStd": Operator((P, W), ga.rolling_std),
    "TsMin": Operator((P, W), ga.rolling_min),
    "TsMax": Operator((P, W), ga.rolling_max),
    "TsSum": Operator((P, W), lambda x, w: x.rolling(w, min_periods=w).sum()),
    "TsCorr": Operator((P, P, W), ga.rolling_correlation),
}


@dataclass(frozen=True)
class Token:
    text: str
    kind: Kind
    value: str | int


class Grammar:
    def __init__(self, max_tokens=20, window_copies=10, feature_set="legacy", *,
                 completion_mask=False):
        if type(max_tokens) is not int or max_tokens < 1 or type(window_copies) is not int or window_copies < 1:
            raise ValueError("max_tokens and window_copies must be positive integers")
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"unknown feature_set {feature_set!r}")
        if type(completion_mask) is not bool:
            raise ValueError("completion_mask must be a boolean")
        self.max_tokens = max_tokens
        self.completion_mask = completion_mask
        self.feature_set = feature_set
        self.feature_names = FEATURE_SETS[feature_set]
        self.actions = (
            Token("SEP", Kind.CONTROL, "SEP"),
            *(Token(x, P, x) for x in self.feature_names),
            *(Token(f"{w}@{i + 1}", W, w) for w in WINDOWS for i in range(window_copies)),
            *(Token(x, Kind.OPERATOR, x) for x in OPERATORS),
        )
        self.pad_id = len(self.actions)
        self.beg_id = self.pad_id + 1
        self.action_ids = {token.text: i for i, token in enumerate(self.actions)}
        self.signatures = tuple(OPERATORS[t.value].signature if t.kind == Kind.OPERATOR else ()
                                for t in self.actions)
        self._action_types = tuple((token.kind, sig) for token, sig in zip(self.actions, self.signatures))
        self._types = tuple(dict.fromkeys(self._action_types))
        self._transitions_cache = {}
        self._completion_cache = {}
        self._mask_cache = {}

    @staticmethod
    def is_complete(stack: list) -> bool:
        return len(stack) == 1 and isinstance(stack[0], Node)

    def _kind_transitions(self, kinds):
        if kinds in self._transitions_cache:
            return self._transitions_cache[kinds]
        can_feature = not kinds or kinds[-1] == P
        window_prefixes = tuple(sig[:-1] for kind, sig in self._types
                                if kind == Kind.OPERATOR and sig[-1] == W)
        can_window = any(not sig or kinds[-len(sig):] == sig for sig in window_prefixes)
        moves = {}
        if can_feature:
            moves[P, ()] = (*kinds, P)
        if can_window:
            moves[W, ()] = (*kinds, W)
        for kind, sig in self._types:
            if kind == Kind.OPERATOR and kinds[-len(sig):] == sig:
                moves[kind, sig] = (*kinds[:-len(sig)], P)
        self._transitions_cache[kinds] = moves
        return moves

    def _can_finish(self, kinds, remaining):
        # A complete expression still needs one SEP token, so ``(P,)`` is only
        # finishable while at least one token remains.
        if kinds == (P,):
            return remaining >= 1
        if remaining <= 0:
            return False
        key = kinds, remaining
        if key not in self._completion_cache:
            moves = self._kind_transitions(kinds).values()
            self._completion_cache[key] = any(
                self._can_finish(next_kinds, remaining - 1)
                for next_kinds in dict.fromkeys(moves) if next_kinds != kinds
            )
        return self._completion_cache[key]

    def mask(self, stack: list, *, remaining=None) -> np.ndarray:
        """Legal actions, optionally restricted to paths that fit the remaining budget."""
        kinds = tuple(P if isinstance(x, Node) else W for x in stack)
        key = kinds, remaining
        if key not in self._mask_cache:
            moves = self._kind_transitions(kinds)
            allowed = {
                action_type for action_type, next_kinds in moves.items()
                if remaining is None or (remaining > 0 and self._can_finish(next_kinds, remaining - 1))
            }
            if kinds == (P,) and (remaining is None or remaining > 0):
                allowed.add((Kind.CONTROL, ()))
            self._mask_cache[key] = np.array(
                [action_type in allowed for action_type in self._action_types], dtype=bool)
        return self._mask_cache[key].copy()

    def push(self, stack: list, action: int) -> None:
        token = self.actions[action]
        if token.kind == P:
            stack.append(Node(token.value))
        elif token.kind == W:
            stack.append(token.value)
        elif token.kind == Kind.OPERATOR:
            size = len(self.signatures[action])
            args = tuple(stack[-size:])
            del stack[-size:]
            stack.append(Node(token.value, args))

    def parse_rpn(self, tokens) -> Node:
        tokens = list(tokens)
        if len(tokens) < 3 or tokens[0] != "BEG" or tokens[-1] != "SEP":
            raise ValueError("RPN must be framed by BEG and SEP")
        if len(tokens) - 2 > self.max_tokens:
            raise ValueError("expression exceeds content token limit")
        stack = []
        for token in tokens[1:-1]:
            key = f"{token}@1" if type(token) is int else token
            action = self.action_ids.get(key)
            if action is None or action == 0 or not self.mask(stack)[action]:
                raise ValueError(f"illegal RPN token {token!r}")
            self.push(stack, action)
        if not self.is_complete(stack):
            raise ValueError("SEP requires exactly one panel")
        return stack[0]

    def parse_formula(self, formula: str) -> Node:
        def visit(obj):
            if isinstance(obj, ast.Name) and obj.id in self.feature_names:
                return (obj.id,)
            if isinstance(obj, ast.Constant) and type(obj.value) is int and obj.value in WINDOWS:
                return (obj.value,)
            if isinstance(obj, ast.Call) and isinstance(obj.func, ast.Name) and obj.func.id in OPERATORS and not obj.keywords:
                op = OPERATORS[obj.func.id]
                if len(op.signature) == len(obj.args):
                    return (*[t for x in obj.args for t in visit(x)], obj.func.id)
            raise ValueError(f"unsupported formula syntax: {ast.dump(obj)}")

        canonical = self.parse_rpn(("BEG", *visit(ast.parse(formula, mode="eval").body), "SEP"))
        if ast.dump(ast.parse(canonical.formula(), mode="eval")) != ast.dump(ast.parse(formula, mode="eval")):
            raise ValueError("formula argument types do not match")
        return canonical


class Evaluator:
    """Per-stage causal panels with a bounded subtree cache.

    ``features`` selects the panel vocabulary the evaluator will serve. The
    legacy block (``FEATURES``: nine raw fields plus five derived ones) is
    always built, so ``features=RAW_FIELDS`` and ``features=FEATURES`` behave
    identically to the historical evaluator. Extra names (``EXT_FEATURES``,
    ``EXT_V2_FEATURES`` and ``EXTERNAL_FEATURES``) are read from ``context`` and
    masked by ``eligible``; they must therefore be loaded by the caller
    (``Stage`` does this for every non-legacy ``feature_set``).
    """

    def __init__(self, context, eligible: pd.DataFrame, cache_size=64, features=FEATURES):
        self.eligible = eligible
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.feature_names = tuple(features)
        unknown = [name for name in self.feature_names if name not in FEATURES + ALL_EXT_FEATURES]
        if unknown:
            raise ValueError(f"unknown panel features: {unknown}")
        # Keep historical feature values only on known, active, quality-approved dates.
        self.features = {name: context[name].where(eligible) for name in RAW_FIELDS}
        close = self.features["close"]
        quote = self.features["quote_volume"]
        ret = ga.safe_div(close, close.shift(1)) - 1
        self.features.update(
            ret1=ret,
            amihud=ga.safe_div(ret.abs(), quote),
            log_relative_quote_volume=_log(ga.safe_div(quote, ga.rolling_mean(quote, 20))),
            range_fraction=ga.safe_div(self.features["high"] - self.features["low"], close),
            taker_share=ga.safe_div(self.features["taker_buy_quote_volume"], quote),
        )
        for name in self.feature_names:
            if name in self.features:
                continue
            if name not in context:
                raise ValueError(f"feature {name!r} was requested but is not in the context")
            panel = context[name]
            if not panel.index.equals(eligible.index) or not panel.columns.equals(eligible.columns):
                panel = panel.reindex(index=eligible.index, columns=eligible.columns)
            self.features[name] = panel.where(eligible)

    def __call__(self, node: Node) -> pd.DataFrame:
        if not node.args:
            return self.features[node.name]
        if node in self.cache:
            self.cache.move_to_end(node)
            return self.cache[node]
        op = OPERATORS[node.name]
        args = [self(x) if isinstance(x, Node) else x for x in node.args]
        if op.needs_mask:
            args.append(self.eligible)
        result = op.func(*args).where(self.eligible)
        result = result.where(np.isfinite(result))
        self.cache[node] = result
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result
