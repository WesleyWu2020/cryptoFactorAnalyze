"""Training-only elites indexed by family and trading behavior."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements.ranking import history
from Reinforcement_Learning.dfq_improvements.syntax import canonical
from Reinforcement_Learning.grammar import Node

FAMILIES = {
    "momentum": ("close", "open", "ret1"),
    "volatility": ("rv_5m", "range_fraction", "ret1", "close", "open"),
    "liquidity": ("amihud", "amihud_intraday", "quote_volume", "trade_count", "log_relative_quote_volume"),
    "orderflow": ("taker_share", "taker_buy_quote_volume", "taker_imbalance_autocorr"),
    "funding": ("funding",),
    "tail": ("jump_count", "bpv_ratio", "intraday_skew", "intraday_drawdown"),
    "relative_strength": ("ret1", "close", "open"),
    "cross_asset": ("btc_beta_20d", "btc_beta_60d", "btc_corr_20d", "btc_corr_60d",
                    "rel_btc_20d", "log_market_cap_rank", "market_cap_rank"),
    "microstructure": ("volume_concentration_5m_daily", "volume_return_corr_5m_daily",
                       "volume_concentration_5m_daily_v3", "volume_return_corr_5m_daily_v3",
                       "large_volume_flow_5m_daily", "event_pressure_5m_daily_v4",
                       "flow_price_location_5m_daily_v6"),
}


def walk(node, path=()):
    """Yield each subexpression and integer window with its AST path."""
    yield path, node
    if isinstance(node, Node):
        for i, child in enumerate(node.args):
            yield from walk(child, (*path, i))


def families(node):
    nodes = [item for _, item in walk(node) if isinstance(item, Node)]
    names = {item.name for item in nodes}
    labels = [name for name, inputs in FAMILIES.items() if names.intersection(inputs)]
    conditions = {
        "momentum": {"Lag", "Delta", "TsPct"},
        "volatility": {"rv_5m", "range_fraction", "TsStd"},
        "relative_strength": {"Rank", "CsZ"},
    }
    return tuple(name for name in labels if name not in conditions or names.intersection(conditions[name]))


def lookback(node):
    """Count previous calendar days required by the longest AST branch."""
    # Compare with the shared history calculator after replacing this one
    # derived feature with an equivalent one-day dependency.
    def shifted_leaf(part):
        if part.name == "overnight_gap" and not part.args:
            return Node("ret1")
        return Node(part.name, tuple(shifted_leaf(arg) if isinstance(arg, Node) else arg for arg in part.args))
    return history(shifted_leaf(node))


def structural_key(node):
    raw = json.dumps(canonical(node).record(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def target_keys(targets: pd.DataFrame):
    """Return directed and sign-invariant keys with calendar and symbol metadata."""
    if not targets.index.is_unique or not targets.columns.is_unique:
        raise ValueError("ambiguous target coordinates")
    ordered = targets.sort_index().sort_index(axis=1)
    weights = np.round(ordered.to_numpy(dtype="<f8"), 12)
    if not np.isfinite(weights).all():
        raise ValueError("target weights must be finite")
    metadata = json.dumps([ordered.index.map(str).tolist(), ordered.columns.map(str).tolist()],
                          separators=(",", ":")).encode()
    def digest(multiplier):
        signed = multiplier * weights
        signed[signed == 0] = 0.
        return hashlib.sha256(metadata + signed.tobytes()).hexdigest()
    forward, reverse = digest(1), digest(-1)
    return forward, min(forward, reverse)


def slot(family, overlap, turnover, days):
    if family not in FAMILIES or not 0 <= overlap <= 1 or not 0 <= turnover <= 1 or not 0 <= days <= 120:
        raise ValueError("invalid archive behavior")
    return family, bisect_right((.35, .70), overlap), bisect_right((.25, .60), turnover), int(days > 40)


@dataclass(frozen=True)
class Elite:
    node: Node
    seed: int
    quality: float
    family: str
    overlap: float
    turnover: float
    history: int
    directed_target: str
    target_class: str
    direction: int

    @property
    def key(self):
        return structural_key(self.node)

    @property
    def rank(self):
        return -self.quality, len(self.node.rpn()), self.turnover, self.key, self.seed

    @property
    def cell(self):
        return slot(self.family, self.overlap, self.turnover, self.history)

    def record(self):
        return dict(seed=self.seed, formula=self.node.formula(), ast=self.node.record(),
                    rpn=self.node.rpn(), key=self.key, quality=self.quality, family=self.family,
                    families=families(self.node), overlap=self.overlap, turnover=self.turnover,
                    history=self.history, directed_target=self.directed_target, target_class=self.target_class,
                    direction=self.direction, cell=self.cell)


class Archive:
    def __init__(self):
        self.cells: dict[tuple, Elite] = {}
        self.events = []

    def insert(self, elite, event_id):
        key = elite.cell
        conflicts = {cell: item for cell, item in self.cells.items()
                     if item.key == elite.key or item.target_class == elite.target_class or cell == key}
        accepted = all(elite.rank < item.rank for item in conflicts.values())
        evicted = [item.record() for _, item in sorted(conflicts.items())] if accepted else []
        if accepted:
            for cell in conflicts:
                del self.cells[cell]
            self.cells[key] = elite
        self.events.append(dict(event_id=event_id, accepted=accepted, proposed=elite.record(), evicted=evicted))
        return accepted

    def members(self, family=None):
        return sorted((elite for elite in self.cells.values()
                       if family is None or elite.family == family), key=lambda item: item.rank)

    def occupancy(self):
        return Counter(elite.family for elite in self.cells.values())

    @classmethod
    def restore(cls, grammar, events):
        archive = cls()
        for event in events:
            item = event["proposed"]
            node = grammar.parse_rpn(["BEG", *item["rpn"], "SEP"])
            archive.insert(Elite(node, item["seed"], item["quality"], item["family"], item["overlap"],
                                 item["turnover"], item["history"], item["directed_target"],
                                 item["target_class"], item["direction"]), event["event_id"])
        def json_record(value):
            return json.dumps(value, sort_keys=True)
        if json_record(archive.events) != json_record(events):
            raise ValueError("archive event replay differs")
        return archive


def shortlist(members, *, total=35, family_limit=5):
    selected = []
    structures, targets = set(), set()
    counts = Counter()
    for item in sorted(members, key=lambda member: member.rank):
        if counts[item.family] >= family_limit or item.key in structures or item.target_class in targets:
            continue
        selected.append(item)
        counts[item.family] += 1
        structures.add(item.key)
        targets.add(item.target_class)
        if len(selected) == total:
            break
    return selected
