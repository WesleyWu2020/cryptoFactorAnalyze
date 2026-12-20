"""Bounded, template-typed masks for the DFQ expression grammar."""
from dataclasses import dataclass
from functools import lru_cache

import gymnasium as gym
import numpy as np

from Reinforcement_Learning.grammar import ALL_EXT_FEATURES, EXT_FEATURES, OPERATORS, Grammar, Kind, Node
from Reinforcement_Learning.ppo import FormulaEnv

TEMPLATES = ("single", "interaction", "state", "micro", "free")
SHARES = (.25, .30, .20, .15, .10)
POINT_LAGS = {"Lag", "Delta", "TsPct"}
STATE_FIELDS = {"rv_5m", "range_fraction", "bpv_ratio", "vol_concentration"}
LEAF_HISTORY = {"ret1": 1, "amihud": 1, "log_relative_quote_volume": 19, "overnight_gap": 1}


@dataclass(frozen=True)
class Shape:
    depth: int
    history: int
    window: int
    leaves: int
    flags: int


class StructuredGrammar(Grammar):
    def __init__(self, max_tokens=16, window_copies=10, feature_set="ext_v1", *,
                 depth=5, history=120, templates=True):
        super().__init__(max_tokens, window_copies, feature_set, completion_mask=True)
        self.depth_limit = depth
        self.history_limit = history
        self.template = "free"
        self.family = ()
        self.templates = templates
        # Copies of a numeric action remain individually available to the policy.
        ids = {}
        for i, action in enumerate(self.actions):
            ids.setdefault(action.value, []).append(i)
        self.action_groups = tuple((value, tuple(indices)) for value, indices in ids.items())

    def set_template(self, name, family=None):
        if name not in TEMPLATES:
            raise ValueError(name)
        self.template = name
        self.family = tuple(sorted(family or ()))

    def _leaf(self, name):
        flags = (int(name in ALL_EXT_FEATURES) | (int(name in STATE_FIELDS) << 1)
                 | (int(name in self.family) << 2))
        return Shape(0, LEAF_HISTORY.get(name, 0), 0, 1, flags)

    def _operator(self, name, arguments):
        children = [v for v in arguments if isinstance(v, Shape)]
        window = arguments[-1] if type(arguments[-1]) is int else 0
        if window and any(child.window == window for child in children):
            return None
        lookback = max(child.history for child in children)
        if window:
            lookback += window - int(name not in POINT_LAGS)
        depth = 1 + max(child.depth for child in children)
        leaves = min(3, sum(child.leaves for child in children))
        if depth > self.depth_limit or lookback > self.history_limit:
            return None
        flags = 2 if name == "TsStd" else 0
        for child in children:
            flags |= child.flags
        if name == "Mul" and children[1].flags & 2:
            flags |= 8
        return Shape(depth, lookback, window, leaves, flags)

    @lru_cache(maxsize=8192)
    def _shape(self, node, family):
        if not node.args:
            return self._leaf(node.name)
        args = tuple(self._shape(arg, family) if isinstance(arg, Node) else arg for arg in node.args)
        if None in args:
            return None
        return self._operator(node.name, args)

    @staticmethod
    def _complete(stack, template, family):
        if len(stack) != 1 or not isinstance(stack[0], Shape):
            return False
        shape = stack[0]
        if not shape.depth or (family and not shape.flags & 4):
            return False
        if template == "single":
            return shape.leaves == 1
        if template == "interaction":
            return shape.leaves >= 2
        if template == "state":
            return bool(shape.flags & 8)
        if template == "micro":
            return bool(shape.flags & 1)
        return True

    def accepts(self, node):
        shape = self._shape(node, self.family)
        return (shape is not None and len(node.rpn()) <= self.max_tokens
                and self._complete((shape,), self.template, self.family))

    def _applied(self, stack, value):
        """Mirror Grammar.push exactly, so a mask never diverges from the env stack."""
        if type(value) is int:
            return (*stack, value)
        if value in self.feature_names:
            return (*stack, self._leaf(value))
        signature = OPERATORS[value].signature
        args = tuple(stack[-len(signature):])
        shape = self._operator(value, args)
        return (*stack[:-len(signature)], shape)

    def _feasible(self, stack, remaining, template, family):
        """Optimistic completion test on aggregate shape, not a whole-stack search."""
        panels = [v for v in stack if isinstance(v, Shape)]
        leaves = sum(v.leaves for v in panels)
        flags = 0
        for v in panels:
            flags |= v.flags
        # One remaining step can add at most one feature, hence one leaf.
        possible = min(3, leaves + max(0, remaining))
        if template == "single":
            return leaves <= 1 and possible >= 1
        if template == "interaction":
            return possible >= 2
        needed = 0
        if template == "state" and not flags & 8:
            needed += 1
        if template == "micro" and not flags & 1:
            needed += 1
        if family and not flags & 4:
            needed += 1
        return remaining >= needed

    def mask(self, stack, *, remaining=None):
        if remaining is None:
            return super().mask(stack)
        shaped = tuple(self._shape(v, self.family) if isinstance(v, Node) else v for v in stack)
        if remaining <= 0:
            return np.zeros(len(self.actions), dtype=bool)
        if None in shaped:
            # A stranded stack means an earlier mask broke the push contract.
            raise RuntimeError(f"stranded stack under the bounded grammar: {shaped!r}")
        base = super().mask(stack, remaining=remaining)
        result = np.zeros(len(self.actions), dtype=bool)
        result[0] = self._complete(shaped, self.template, self.family)
        growth = []
        for value, ids in self.action_groups:
            if value == "SEP" or not base[ids[0]]:
                continue
            child = self._applied(shaped, value)
            if None in child:
                continue
            growth.extend(ids)
            if self._feasible(child, remaining - 1, self.template, self.family):
                result[list(ids)] = True
        if not result.any():
            # Optimistic pruning must never empty the mask. Prefer a legal
            # growth action; if only an incomplete SEP is reachable, keep it and
            # let the template admission gate reject the formula.
            if growth:
                result[growth] = True
            else:
                result[0] = True
        return result


class StructuredEnv(FormulaEnv):
    """Keep template selection deterministic and visible to the policy."""
    def __init__(self, grammar, pool, emit=None, schedule=None):
        super().__init__(grammar, pool, emit)
        self.schedule = schedule
        self.template_steps = dict.fromkeys(TEMPLATES, 0)
        self.observation_space = gym.spaces.Box(
            low=0, high=grammar.beg_id, shape=(grammar.max_tokens + 4,), dtype=np.int32)

    def reset(self, *, seed=None, options=None):
        if self.schedule is not None:
            template, family = self.schedule(self.token_steps)
        elif self.grammar.templates:
            template = max(TEMPLATES, key=lambda name:
                           SHARES[TEMPLATES.index(name)] * (self.token_steps + 1) - self.template_steps[name])
            family = None
        else:
            template, family = "free", None
        self.grammar.set_template(template, family)
        observation, info = super().reset(seed=seed, options=options)
        return observation, info

    def _observation(self):
        obs = np.full(self.observation_space.shape, self.grammar.pad_id, dtype=np.int32)
        obs[:2] = TEMPLATES.index(self.grammar.template), self.grammar.max_tokens
        obs[2:2 + len(self.tokens)] = self.tokens
        return obs

    def step(self, action):
        self.template_steps[self.grammar.template] += 1
        return super().step(action)
