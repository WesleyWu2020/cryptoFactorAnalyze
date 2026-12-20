"""Environment wrapper whose hard penalty lives on the reward's own scale.

``FormulaEnv`` pays ``-1.0`` for a length-incomplete episode regardless of what a
real accept is worth. Under the v1 level reward that was 6–8 σ of the signal
distribution; under the residual-z reward it would be 30–100 σ, which trains the
policy to write *something* rather than something useful. ``PenaltyEnv`` keeps
every other transition identical and only rescales that terminal penalty.
"""
from __future__ import annotations

import numpy as np

from ..ppo import FormulaEnv


class PenaltyEnv(FormulaEnv):
    def __init__(self, grammar, pool, emit=None, *, penalty: float = -3.0):
        super().__init__(grammar, pool, emit)
        self.penalty = float(penalty)

    def step(self, action):
        if self.ended or not self.action_space.contains(action) or not self.action_masks()[action]:
            raise ValueError(f"illegal action {action}, tokens={self.tokens}")
        self.token_steps += 1
        self.tokens.append(int(action))
        self.grammar.push(self.stack, action)
        self.ended = action == 0 or len(self.tokens) - 1 == self.grammar.max_tokens
        if not self.ended:
            return self._observation(), 0.0, False, False, {}
        if self.grammar.is_complete(self.stack):
            info = self.pool.propose(self.stack[0])
        else:
            info = {"reason": "length_incomplete", "reward": self.penalty, "formula": None}
        info.update(token_step=self.token_steps, action_ids=self.tokens[1:],
                    end="sep" if action == 0 else "length")
        if self.emit is not None:
            self.emit(info)
        return self._observation(), float(info["reward"]), True, False, info


def make_env(variant: dict, grammar, pool, emit=None):
    """Residual variants get ``PenaltyEnv``; everything else stays v1/v2 exact."""
    if variant.get("completion_mask"):
        from ..dfq_v2.env2 import BudgetEnv

        base = BudgetEnv(grammar, pool, emit)
        if variant.get("residual_penalty") is None:
            return base
        env = PenaltyEnv.__new__(PenaltyEnv)
        env.__dict__.update(base.__dict__)
        env.penalty = -float(variant["residual_penalty"])
        return env
    if variant.get("residual_penalty") is None:
        return FormulaEnv(grammar, pool, emit)
    return PenaltyEnv(grammar, pool, emit, penalty=-float(variant["residual_penalty"]))


def remaining_after(grammar, tokens_used: int, action: int) -> int:
    return grammar.max_tokens - (tokens_used + 1)
