"""Matched hybrid search with isolated PPO rollouts and exact action budgets."""
from __future__ import annotations

from collections import Counter
import time

import numpy as np

from Reinforcement_Learning.ppo import build_model, learn_rollout, parameter_hash, random_rollout
from .archive import Archive, Elite, FAMILIES, families, lookback, structural_key, target_keys
from .variation import mutate

MIXED = {"policy": 1638, "random": 1024, "mutation": 1024, "novelty": 410}
TEMPLATE_SHARES = {"single": .25, "interaction": .30, "state": .20, "micro": .15, "free": .10}
INTRADAY = {"rv_5m", "bpv_ratio", "jump_count", "intraday_skew", "vol_concentration",
            "taker_imbalance_autocorr", "intraday_drawdown", "overnight_gap", "amihud_intraday",
            "volume_concentration_5m_daily", "volume_return_corr_5m_daily",
            "volume_concentration_5m_daily_v3", "volume_return_corr_5m_daily_v3",
            "large_volume_flow_5m_daily", "event_pressure_5m_daily_v4",
            "flow_price_location_5m_daily_v6"}
STATE_EXCLUDED = ("momentum", "relative_strength", "cross_asset", "microstructure")


class Search:
    def __init__(self, grammar, scorer, seed, *, archive_enabled=True):
        self.grammar = grammar
        self.scorer = scorer
        self.seed = seed
        self.archive_enabled = archive_enabled
        self.archive = Archive()
        self.qualified = []
        self.rows = []
        self.family_steps = Counter()
        self.template_steps = Counter()

    def choose(self, source):
        total = sum(self.family_steps.values())
        names = list(FAMILIES)
        ordered = names[self.seed % len(names):] + names[:self.seed % len(names)]
        occupancy = self.archive.occupancy()
        family = min(ordered, key=lambda name: (
            occupancy[name] if source == "novelty" else 0,
            self.family_steps[name] - (total + 1) / len(names),
            ordered.index(name),
        ))
        compatible = [name for name in TEMPLATE_SHARES
                      if name != "micro" or INTRADAY.intersection(FAMILIES[family])]
        if family in STATE_EXCLUDED:
            # These families have no state field: a state template would be
            # structurally unreachable and only waste proposals.
            compatible = [name for name in compatible if name != "state"]
        template = min(compatible, key=lambda name: self.template_steps[name]
                       - TEMPLATE_SHARES[name] * (total + 1))
        return family, template

    def propose(self, node, family, template, origin, *, mutation=None, parent=None, charge=None):
        start = time.process_time()
        actual_families = families(node)
        if family is None:
            family = actual_families[0] if actual_families else None
        row = {
            "event_id": len(self.rows), "formula": node.formula(), "key": structural_key(node),
            "family": family, "families": actual_families, "template": template, "source": origin,
            "parent": parent, "mutation": mutation, "action_count": charge,
        }
        if family not in actual_families:
            row.update(reward=-1., reason="family_mismatch")
        else:
            result = self.scorer.evaluate(node)
            row.update(reward=float(result["reward"]), reason=result["status"])
            behavior = self.scorer.behavior(node)
            if behavior and all(behavior.get(key) is not None for key in ("overlap", "turnover", "targets")):
                direction = self.scorer.final_direction(node)
                sign = int(direction.get("direction") or 0) if direction else 0
                if sign in (-1, 1) and row["reason"] == "ok":
                    forward, target_class = target_keys(behavior["targets"])
                    history = lookback(node)
                    candidate = Elite(node, self.seed, row["reward"], family, float(behavior["overlap"]),
                                      float(behavior["turnover"]), history, forward, target_class, sign)
                    if 0 <= candidate.overlap <= 1 and 0 <= candidate.turnover <= 1 and 0 <= history <= 120:
                        self.qualified.append(candidate)
                        row.update(target_class=target_class, directed_target=forward, cell=candidate.cell,
                                   direction=sign)
                        if self.archive_enabled:
                            row["archive_replaced"] = self.archive.insert(candidate, row["event_id"])
                    else:
                        row.update(target_class=target_class, directed_target=forward,
                                   archive_status="behavior_bounds", direction=sign)
        row["cpu_seconds"] = time.process_time() - start
        # Copy before returning: the caller's gym wrapper may attach arrays such
        # as terminal_observation to the same info dict.
        self.rows.append(dict(row))
        return row

    def fail(self, family, template, source, reason, charge, **extra):
        self.rows.append(dict(event_id=len(self.rows), family=family, template=template,
                              source=source, reason=reason, action_count=charge, **extra))


class SourcePool:
    """Expose one Generator's proposals through the existing FormulaEnv contract."""
    def __init__(self, search, source, *, use_family=True):
        self.search = search
        self.source = source
        self.use_family = use_family
        self.family = self.template = None
        self.last_step = 0

    def schedule(self, steps):
        self.charge(steps)
        if self.use_family:
            self.family, self.template = self.search.choose(self.source)
            return self.template, FAMILIES[self.family]
        self.template = min(TEMPLATE_SHARES, key=lambda name: self.search.template_steps[name]
                            - TEMPLATE_SHARES[name] * (steps + 1))
        return self.template, None

    def charge(self, steps):
        increment = steps - self.last_step
        if increment:
            self.search.family_steps[self.family or "unrestricted"] += increment
            self.search.template_steps[self.template] += increment
        self.last_step = steps

    def propose(self, node):
        return self.search.propose(node, self.family, self.template, self.source)

    def emit(self, row):
        if row.get("event_id") is not None:
            row["action_count"] = len(row["action_ids"])


def run_seed(make_grammar, env_class, scorer, config, seed, *, learned, mode="mixed", budget=None,
             seed_nodes=None, policy_model=None, train_policy=True, return_model=False,
             rollout_callback=None, random_rollout_callback=None):
    """Run a matched seed with explicit, budget-isolated sharing options."""
    if mode not in ("mixed", "archive", "family", "global"):
        raise ValueError("unknown search mode")
    budget = dict(budget if budget is not None else MIXED if mode == "mixed" else {"policy": 4096})
    if any(value <= 0 for value in budget.values()) or not budget.keys() <= MIXED.keys():
        raise ValueError("invalid source budget")
    if "mutation" in budget and "random" not in budget:
        raise ValueError("mutation requires a random cold-start source")
    rngs = {name: np.random.default_rng(seq) for name, seq in
            zip(MIXED, np.random.SeedSequence(seed).spawn(len(MIXED)), strict=True)}
    search = Search(make_grammar(), scorer, seed, archive_enabled=mode in ("archive", "mixed"))
    seed_nodes = tuple(seed_nodes or ())
    for node in seed_nodes:
        # Fixed shared proposals are evaluated before ordinary actions and enter
        # the archive, so mutation can use them without charging the PPO budget.
        search.propose(node, None, "free", "shared_bank")
    environments = {}
    for name in budget:
        # Cold start uses its own environment so its unfinished episode cannot
        # leak tokens or accounting into the ordinary random allocation.
        grammar = make_grammar()
        pool = SourcePool(search, name, use_family=mode != "global")
        # Task scheduling only applies to the structured grammar; the plain
        # grammar has no template state and must receive no schedule.
        extra = {"schedule": pool.schedule} if hasattr(grammar, "set_template") else {}
        environments[name] = env_class(grammar, pool, emit=pool.emit, **extra), pool
    policy = environments.get("policy", (None, None))[0]
    initial = None
    if learned and policy is not None:
        model = policy_model
        if model is None:
            model = build_model(policy, {**config, "steps": budget["policy"]}, seed)
        else:
            # A central model moves across fresh environments; old rollout data
            # must not be reused as if it belonged to the new seed.
            model.set_env(policy, force_reset=True)
            model.rollout_buffer.reset()
            model.set_random_seed(seed)
        initial = parameter_hash(model)
    else:
        model = None

    used = Counter()
    obs = {}
    updates = tail = cold_steps = 0
    start = time.process_time()
    while any(used[source] < limit for source, limit in budget.items()):
        pending = [name for name, limit in budget.items() if used[name] < limit]
        source = min(pending, key=lambda name: used[name] / budget[name])
        left = budget[source] - used[source]
        env, pool = environments[source]
        rng = rngs[source]
        if source == "policy" and model is not None:
            count = min(left, config["ppo"]["n_steps"])
            if train_policy and count == config["ppo"]["n_steps"]:
                if rollout_callback is not None:
                    rollout_callback()
                learn_rollout(model, count, config["ppo"]["batch_size"])
                updates += 1
            else:
                # SB3 auto-resets the next observation after a terminal step.
                # Step directly for an untrained tail or a frozen-policy rollout.
                if not train_policy and source not in obs:
                    current, _ = policy.reset()
                else:
                    current = policy._observation()
                for _ in range(count):
                    action, _ = model.predict(current, action_masks=policy.action_masks(), deterministic=False)
                    current, _, done, _, _ = policy.step(int(action))
                    if done:
                        current, _ = policy.reset()
                obs[source] = current
                tail += count
            pool.charge(env.token_steps)
        elif source == "mutation" and source not in obs:
            family, template = search.choose(source)
            members = search.archive.members(family)
            if members:
                parent = members[int(rng.integers(len(members)))]
                grammar = search.grammar
                grammar.set_template(template, FAMILIES[family])
                result = mutate(parent.node, grammar, rng, donors=[item.node for item in members],
                                accepts=lambda node: grammar.accepts(node) and family in families(node))
                count = 1
                if result.child is None:
                    search.fail(family, template, source, result.reason, count,
                                parent=parent.key, mutation=result.kind)
                else:
                    cost = len(result.child.rpn()) + int(len(result.child.rpn()) < grammar.max_tokens)
                    count = min(cost, left)
                    if cost <= left:
                        search.propose(result.child, family, template, source, mutation=result.kind,
                                       parent=parent.key, charge=count)
                    else:
                        search.fail(family, template, source, "budget_tail", count,
                                    parent=parent.key, mutation=result.kind)
                search.family_steps[family] += count
                search.template_steps[template] += count
            else:
                pool.source = "mutation_cold_start"
                count = 1
                obs[source] = random_rollout(env, rng, count)
                pool.charge(env.token_steps)
                cold_steps += count
                if len(env.stack) == 0:
                    del obs[source]
        else:
            count = min(left, 32) if source != "mutation" else 1
            if random_rollout_callback is not None and source in {"policy", "random"}:
                random_rollout_callback()
            obs[source] = random_rollout(env, rng, count, obs.get(source))
            pool.charge(env.token_steps)
            if source == "mutation":
                cold_steps += count
                if len(env.stack) == 0:
                    del obs[source]
        used[source] += count

    if dict(used) != budget or sum(search.family_steps.values()) != sum(budget.values()):
        raise RuntimeError("hybrid budget or task accounting mismatch")
    summary = dict(actions=dict(used), family_actions=dict(search.family_steps),
                   template_actions=dict(search.template_steps), updates=updates,
                   seed_proposals=len(seed_nodes), policy_tail=tail, cold_steps=cold_steps,
                   train_policy=bool(train_policy), cpu_seconds=time.process_time() - start,
                   initial_parameter_sha256=initial,
                   final_parameter_sha256=parameter_hash(model) if model else None)
    if return_model:
        return search, summary, model
    return search, summary
