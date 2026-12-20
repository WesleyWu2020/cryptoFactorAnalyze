"""Pre-declared external-signal x legacy-state template bank (S2.5).

A finite, frozen hypothesis set: the same pair table used by
``external_state_templates`` in the genetic search, expanded into explicit
ASTs so it can be enumerated and screened without any random generation.
No window or pairing here was chosen from backtest outcomes.
"""
from __future__ import annotations

from .daily_intraday.expression import Node
from .evolution import EXTERNAL_STATE_PAIRS

DEFAULT_WINDOWS = (10, 20)


def _rolling(name: str, window: int) -> Node:
    return Node("rolling_mean_available", (Node(name),), window=int(window))


def research_bank(windows=DEFAULT_WINDOWS) -> dict[str, Node]:
    """Return ``hypothesis_id -> Node`` for the frozen external-state bank."""
    windows = tuple(int(window) for window in windows)
    if not windows or any(window < 10 for window in windows):
        raise ValueError("bank windows must be >= 10 (rolling_mean_available minimum)")
    trees: dict[str, Node] = {}
    for signal, state in EXTERNAL_STATE_PAIRS:
        for window in windows:
            trees[f"context/{signal}/{state}/{window}"] = Node("multiply", (
                Node("centered_rank", (_rolling(signal, window),)),
                Node("context_rank", (_rolling(state, window),)),
            ))
            trees[f"rankdiff/{signal}/{state}/{window}"] = Node("subtract", (
                Node("rank", (_rolling(signal, window),)),
                Node("rank", (_rolling(state, window),)),
            ))
            trees[f"xs_beta/{signal}/{state}/{window}"] = Node("rank", (
                Node("xs_beta_neutral", (Node(signal), _rolling(state, window))),))
        trees[f"xs_demean/{signal}"] = Node("xs_demean", (Node(signal),))
        for window in windows:
            trees[f"rank_xs_demean/{signal}/{window}"] = Node("rank", (
                Node("xs_demean", (_rolling(signal, window),)),))
    return trees


__all__ = ["DEFAULT_WINDOWS", "research_bank"]
