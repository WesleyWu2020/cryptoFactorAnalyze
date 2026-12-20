"""Preregistered economic mechanisms and matched search-budget allocation."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from Reinforcement_Learning.dfq_improvements.structured import StructuredGrammar
from Reinforcement_Learning.dfq_robustness.archive import walk
from Reinforcement_Learning.grammar import FEATURE_SETS

PRICE = frozenset(("open", "close", "ret1", "overnight_gap"))
VOLUME = frozenset(("volume", "quote_volume", "trade_count", "log_relative_quote_volume"))
ORDERFLOW = frozenset(("taker_share", "taker_buy_quote_volume", "taker_imbalance_autocorr"))
LIQUIDITY = frozenset(("amihud", "amihud_intraday", "quote_volume", "trade_count",
                       "log_relative_quote_volume"))
VOLATILITY = frozenset(("rv_5m", "range_fraction", "bpv_ratio", "vol_concentration",
                        "intraday_drawdown", "ret1"))
PATH = frozenset(("rv_5m", "bpv_ratio", "jump_count", "intraday_skew", "vol_concentration",
                  "intraday_drawdown", "overnight_gap", "amihud_intraday"))
COMMON_OPERATORS = frozenset(("Add", "Sub", "Mul", "Div", "Abs", "Neg", "Log", "Rank", "CsZ",
                              "Lag", "Delta", "TsPct", "TsMean", "TsStd", "TsMin", "TsMax",
                              "TsSum", "TsCorr"))


@dataclass(frozen=True)
class Mechanism:
    name: str
    hypothesis: str
    features: frozenset[str]
    required_groups: tuple[frozenset[str], ...]
    operators: frozenset[str] = COMMON_OPERATORS
    max_depth: int = 4


def _spec(name, hypothesis, *groups, operators=COMMON_OPERATORS):
    return Mechanism(name, hypothesis, frozenset().union(*groups), tuple(groups), operators)


MECHANISMS = {
    item.name: item for item in (
        _spec("price_impact_recovery", "异常成交冲击后的价格修复", PRICE, VOLUME | ORDERFLOW),
        _spec("orderflow_pressure", "主动订单流与价格响应失衡", ORDERFLOW, PRICE),
        _spec("liquidity_drought", "流动性恶化与风险补偿", LIQUIDITY, PRICE),
        _spec("price_volume_divergence", "成交活动是否支持价格变化", PRICE, VOLUME,
              operators=COMMON_OPERATORS),
        _spec("volatility_asymmetry", "上涨与下跌波动的非对称预测", VOLATILITY, PRICE),
        _spec("intraday_path_efficiency", "相同收益下日内路径的信息", PATH, PRICE),
        _spec("crowding", "资金费、成交拥挤与价格变化", frozenset(("funding",)) | ORDERFLOW, PRICE),
        _spec("relative_strength", "剔除共同运动后的延续或反转", PRICE,
              operators=frozenset(("Sub", "Div", "Neg", "Rank", "CsZ", "Lag", "Delta", "TsPct",
                                   "TsMean"))),
    )
}
SHARES = {"structured": .40, "mutation": .25, "free_ppo": .20, "matched_random": .15}


def allocate(total, shares=None):
    """Largest-remainder integer allocation with exact total preservation."""
    shares = dict(shares or SHARES)
    if total <= 0 or not shares or any(value < 0 for value in shares.values()):
        raise ValueError("invalid budget")
    if not math.isclose(sum(shares.values()), 1.):
        raise ValueError("shares must sum to one")
    raw = {name: total * share for name, share in shares.items()}
    result = {name: int(math.floor(value)) for name, value in raw.items()}
    left = total - sum(result.values())
    order = sorted(shares, key=lambda name: (-(raw[name] - result[name]), name))
    for name in order[:left]:
        result[name] += 1
    return result


class MechanismGrammar(StructuredGrammar):
    """Structured mask additionally restricted to one registered mechanism."""

    def __init__(self, *args, mechanism=None, **kwargs):
        kwargs["templates"] = False
        super().__init__(*args, **kwargs)
        self.mechanism = None
        if mechanism is not None:
            self.set_mechanism(mechanism)

    def set_mechanism(self, name):
        if name not in MECHANISMS:
            raise ValueError(name)
        self.mechanism = MECHANISMS[name]
        unknown = self.mechanism.features - set(self.feature_names)
        if unknown:
            raise ValueError(f"mechanism fields unavailable in grammar: {sorted(unknown)}")
        self.set_template("free")

    def accepts(self, node):
        if self.mechanism is None or not super().accepts(node):
            return False
        names = {item.name for _, item in walk(node) if hasattr(item, "args")}
        leaves = {item.name for _, item in walk(node) if hasattr(item, "args") and not item.args}
        operators = names - leaves
        return (leaves <= self.mechanism.features and operators <= self.mechanism.operators
                and node.operator_depth() <= self.mechanism.max_depth
                and all(leaves & group for group in self.mechanism.required_groups))

    def mask(self, stack, *, remaining=None):
        result = super().mask(stack, remaining=remaining)
        structural = result.copy()
        if self.mechanism is None:
            return result
        for index, action in enumerate(self.actions):
            if action.value in self.feature_names and action.value not in self.mechanism.features:
                result[index] = False
            if action.value in COMMON_OPERATORS and action.value not in self.mechanism.operators:
                result[index] = False
        # A structurally complete expression may terminate only when it also
        # satisfies every economic group and the mechanism depth/operator rules.
        result[0] = bool(len(stack) == 1 and hasattr(stack[0], "args") and self.accepts(stack[0]))
        if not result.any():
            # A dead-end prefix follows the structural grammar and is rejected by
            # MechanismEnv. Never expose an empty gym action mask to PPO.
            result = structural
        return result


class MechanismScheduler:
    """Deficit scheduling across mechanisms; one source cannot monopolize a family."""

    def __init__(self, source, seed=0):
        if source not in SHARES:
            raise ValueError(source)
        self.source = source
        self.names = tuple(MECHANISMS)
        self.counts = dict.fromkeys(self.names, 0)
        self.offset = int(seed) % len(self.names)

    def choose(self):
        total = sum(self.counts.values())
        ordered = self.names[self.offset:] + self.names[:self.offset]
        return min(ordered, key=lambda name: (self.counts[name] - (total + 1) / len(self.names),
                                              ordered.index(name)))

    def schedule(self, _steps=None):
        name = self.choose()
        self.counts[name] += 1
        return name

    def env_schedule(self, grammar):
        def schedule(_steps):
            name = self.schedule()
            grammar.set_mechanism(name)
            return "free", MECHANISMS[name].features
        return schedule
