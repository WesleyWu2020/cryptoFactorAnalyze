"""Budget-aware grammar: exactly the v1 mask, minus actions that cannot finish.

The v1 mask answers "is this token type legal right now?". It does not ask
whether the remaining token budget can still reduce the stack to a single
panel, which is why 72.5% of v1 episodes died on the 20-token ceiling. The
v2 mask adds that question and answers it exactly, by a breadth-first search
over *kind states*.

A kind state is the tuple of stack slot kinds (``"P"`` for a panel/operator
result, ``"W"`` for a window literal). The v1 mask's legality depends only on
that tuple, so the search is exact and independent of the actual subtrees.
``min_extra`` is the minimum number of further tokens needed to reach a
complete expression; a state is feasible under a remaining budget ``r`` iff
``min_extra <= r``.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..grammar import Grammar, Kind, Node

PANEL = "P"
WINDOW = "W"
UNREACHABLE = 1 << 30
_SYMBOL = {Kind.PANEL: PANEL, Kind.WINDOW: WINDOW}


class BoundedGrammar(Grammar):
    """``Grammar`` plus :meth:`min_extra` and :meth:`budget_mask`."""

    def __init__(self, max_tokens=20, window_copies=10, feature_set="legacy"):
        super().__init__(max_tokens=max_tokens, window_copies=window_copies, feature_set=feature_set)
        self._min_extra: dict[tuple[str, ...], int] = {}
        self.symbols = tuple(tuple(_SYMBOL[kind] for kind in signature) if signature else ()
                             for signature in self.signatures)

    # -- kind bookkeeping -------------------------------------------------
    @staticmethod
    def kinds_of(stack) -> tuple[str, ...]:
        return tuple(PANEL if isinstance(item, Node) else WINDOW for item in stack)

    def _can_window(self, kinds: tuple[str, ...]) -> bool:
        for symbol in self.symbols:
            if not symbol or symbol[-1] != WINDOW:
                continue
            if len(kinds) < len(symbol) - 1:
                continue
            if kinds[-(len(symbol) - 1):] == symbol[:-1]:
                return True
        return False

    def _transitions(self, kinds: tuple[str, ...]):
        """(action id, resulting kinds) for every non-SEP token the v1 mask allows."""
        can_feature = not kinds or kinds[-1] == PANEL
        can_window = self._can_window(kinds)
        out = []
        for action, (token, symbol) in enumerate(zip(self.actions, self.symbols)):
            if token.kind == Kind.PANEL:
                if can_feature:
                    out.append((action, (*kinds, PANEL)))
            elif token.kind == Kind.WINDOW:
                if can_window:
                    out.append((action, (*kinds, WINDOW)))
            elif token.kind == Kind.OPERATOR:
                size = len(symbol)
                if len(kinds) >= size and kinds[-size:] == symbol:
                    out.append((action, (*kinds[:-size], PANEL)))
            # SEP is a control token: it completes, it does not consume budget
        return out

    @staticmethod
    def _complete(kinds: tuple[str, ...]) -> bool:
        return len(kinds) == 1 and kinds[0] == PANEL

    # -- exact feasibility ------------------------------------------------
    def min_extra(self, kinds: tuple[str, ...]) -> int:
        """Minimum number of tokens to reach a single complete panel."""
        if self._complete(kinds):
            return 0
        cached = self._min_extra.get(kinds)
        if cached is not None:
            return cached
        seen = {kinds}
        frontier = deque([kinds])
        cost = 0
        while frontier and cost <= self.max_tokens:
            cost += 1
            nxt = deque()
            for state in frontier:
                for _, moved in self._transitions(state):
                    if self._complete(moved):
                        self._min_extra[kinds] = cost
                        return cost
                    if moved in seen:
                        continue
                    seen.add(moved)
                    nxt.append(moved)
            frontier = nxt
        self._min_extra[kinds] = UNREACHABLE
        return UNREACHABLE

    # -- mask -------------------------------------------------------------
    def budget_mask(self, stack, remaining: int) -> np.ndarray:
        """Legal actions that still leave a completable expression.

        ``remaining`` counts the actions that may still be taken *including*
        the one being chosen. SEP is never filtered: it only exists when the
        stack is already complete, and blocking it would strand the episode.
        """
        base = self.mask(stack)
        if remaining <= 0:
            out = np.zeros_like(base)
            out[0] = bool(base[0])
            return out
        out = base.copy()
        for action, moved in self._transitions(self.kinds_of(stack)):
            if base[action]:
                out[action] = self.min_extra(moved) <= remaining - 1
        return out


def make_grammar(variant: dict) -> BoundedGrammar:
    return BoundedGrammar(variant["max_tokens"], variant["window_copies"], "legacy")
