"""One typed AST mutation per charged attempt."""
from __future__ import annotations

from dataclasses import dataclass

from Reinforcement_Learning.grammar import OPERATORS, WINDOWS, Node
from .archive import FAMILIES, walk

KINDS = ("window", "operator", "leaf", "subtree")
FIELDS = tuple(frozenset(names) for names in FAMILIES.values())


@dataclass(frozen=True)
class Mutation:
    child: Node | None
    kind: str
    reason: str | None


def replace_at(node, path, new):
    if not path:
        return new
    position, *tail = path
    args = list(node.args)
    args[position] = replace_at(args[position], tail, new)
    return Node(node.name, tuple(args))


def alternatives(item, kind, donors, grammar):
    if kind == "window" and isinstance(item, int):
        i = WINDOWS.index(item)
        return tuple(WINDOWS[j] for j in (i - 1, i + 1) if 0 <= j < len(WINDOWS))
    if kind == "operator" and isinstance(item, Node) and item.name in OPERATORS:
        return tuple(Node(name, item.args) for name, op in OPERATORS.items()
                     if name != item.name and op.signature == OPERATORS[item.name].signature)
    if kind == "leaf" and isinstance(item, Node) and not item.args:
        related = set().union(*(names for names in FIELDS if item.name in names))
        return tuple(Node(name) for name in grammar.feature_names if name != item.name and name in related)
    if kind == "subtree" and isinstance(item, Node):
        return tuple(part for part in donors if part != item)
    return ()


def mutate(parent, grammar, rng, *, donors=(), kind=None, accepts=None):
    kind = kind or KINDS[int(rng.integers(len(KINDS)))]
    if kind not in KINDS:
        raise ValueError("unknown mutation")
    donor_nodes = tuple(dict.fromkeys(part for node in donors for _, part in walk(node) if isinstance(part, Node)))
    sites = [(path, choices) for path, item in walk(parent)
             if (choices := alternatives(item, kind, donor_nodes, grammar))]
    if not sites:
        return Mutation(None, kind, "no_replacement")
    path, choices = sites[int(rng.integers(len(sites)))]
    candidate = replace_at(parent, path, choices[int(rng.integers(len(choices)))])
    try:
        if grammar.parse_rpn(("BEG", *candidate.rpn(), "SEP")) != candidate:
            raise ValueError("round trip failed")
    except ValueError:
        return Mutation(None, kind, "invalid_rpn")
    if accepts is not None and not accepts(candidate):
        return Mutation(None, kind, "constraint")
    return Mutation(candidate, kind, None)
