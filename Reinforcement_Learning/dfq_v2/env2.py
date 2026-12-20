"""Environment wrapper that can enforce the budget-aware mask (register C2).

``FormulaEnv`` is reused verbatim when ``completion_mask`` is off, so the
control arm is running exactly the v1 environment. When the knob is on, only
``action_masks`` changes: the pool, the reward, the episode length rule and the
token accounting are untouched, and the random arm reads the same mask (it
calls ``env.action_masks()`` through ``ppo.random_rollout``).
"""
from __future__ import annotations

import numpy as np

from ..ppo import FormulaEnv


class BudgetEnv(FormulaEnv):
    """``FormulaEnv`` whose mask also requires a completable continuation."""

    def __init__(self, grammar, pool, emit=None):
        super().__init__(grammar, pool, emit)
        if not hasattr(grammar, "budget_mask"):
            raise TypeError("completion_mask requires a BoundedGrammar")

    def action_masks(self):
        used = len(self.tokens) - 1          # BEG is framing, not budget
        remaining = self.grammar.max_tokens - used
        mask = self.grammar.budget_mask(self.stack, remaining)
        if not mask.any():
            raise RuntimeError(f"budget mask stranded the episode: tokens={self.tokens}")
        return mask


def make_env(variant: dict, grammar, pool, emit=None):
    if variant["completion_mask"]:
        return BudgetEnv(grammar, pool, emit)
    return FormulaEnv(grammar, pool, emit)


def remaining_after(grammar, tokens_used: int, action: int) -> int:
    """Tokens still available after taking ``action`` (diagnostics only)."""
    return grammar.max_tokens - (tokens_used + 1)
