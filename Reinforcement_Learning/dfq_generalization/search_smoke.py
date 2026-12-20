"""Small-budget real-data wiring test for cross-time PPO and mechanism search."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements.search_stages import scalar_row
from Reinforcement_Learning.dfq_robustness import annual, common
from Reinforcement_Learning.dfq_robustness.hybrid import run_seed
from Reinforcement_Learning.dfq_robustness.temporal_reward import TemporalReward
from Reinforcement_Learning.ppo import FormulaEnv

from .mechanisms import MechanismGrammar, MechanismScheduler
from .tasks import CrossTimeReward, TaskSampler, registered_quarters


class MechanismEnv(FormulaEnv):
    def __init__(self, grammar, pool, emit=None, schedule=None, scheduler=None):
        super().__init__(grammar, pool, emit)
        self.scheduler = scheduler
        self.rejections = []
        parent = self.pool
        env = self

        class Gate:
            def propose(self, node):
                if not env.grammar.accepts(node):
                    env.rejections.append({"formula": node.formula(), "mechanism": env.grammar.mechanism.name})
                    return {"reward": -1., "status": "mechanism_constraint", "formula": node.formula()}
                return parent.propose(node)

        self.pool = Gate()

    def reset(self, *, seed=None, options=None):
        name = self.scheduler.schedule()
        self.grammar.set_mechanism(name)
        return super().reset(seed=seed, options=options)


def _scorer(config):
    tasks = registered_quarters(common.START, annual.PERIODS["train"][1])[1:]
    evaluators = {}
    for task in tasks:
        market = common.stage(common.START, task.eval_end, training=True)
        evaluators[task.name] = TemporalReward(market, config, runner.make_grammar(config),
                                               fast=True, minimum_folds=1)
    return CrossTimeReward(evaluators, TaskSampler(tasks, seed=41, batch_size=1)), tasks


def run(out, *, steps=32, mechanism_steps=None, seed=41):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base_market = common.stage(common.START, annual.PERIODS["train"][1], training=True)
    config = deepcopy(base_market.config)
    config["steps"] = steps
    config["ppo"] = {**config["ppo"], "n_steps": steps, "batch_size": min(16, steps)}
    scorer, tasks = _scorer(config)
    ppo, ppo_summary = run_seed(lambda: runner.make_grammar(config), FormulaEnv, scorer, config, seed,
                                learned=True, mode="global", budget={"policy": steps},
                                rollout_callback=scorer.begin_batch)
    runner.dump(out / "cross_time_ppo_events.json", [scalar_row(row) for row in ppo.rows])
    matched, matched_summary = run_seed(lambda: runner.make_grammar(config), FormulaEnv, scorer, config, seed,
                                        learned=False, mode="global", budget={"policy": steps})
    runner.dump(out / "matched_random_events.json", [scalar_row(row) for row in matched.rows])

    scheduler = MechanismScheduler("structured", seed=seed)
    environments = []
    def grammar_factory():
        return MechanismGrammar(max_tokens=16, window_copies=config["window_copies"],
                                feature_set="ext_v1", depth=4, history=120)
    def environment(grammar, pool, emit=None, schedule=None):
        env = MechanismEnv(grammar, pool, emit, schedule, scheduler)
        environments.append(env)
        return env
    mechanism, mechanism_summary = run_seed(
        grammar_factory, environment, scorer, config, seed + 1, learned=False, mode="global",
        budget={"random": mechanism_steps or 2 * steps})
    runner.dump(out / "mechanism_events.json", [scalar_row(row) for row in mechanism.rows])
    rejections = [row for env in environments for row in env.rejections]
    runner.dump(out / "mechanism_rejections.json", rejections)
    summary = {"steps": steps, "mechanism_steps": mechanism_steps or 2 * steps,
               "registered_tasks": [task.name for task in tasks],
               "cross_time_ppo": ppo_summary, "matched_random": matched_summary,
               "ppo_completed_candidates": len(ppo.rows), "random_completed_candidates": len(matched.rows),
               "mechanism_random": mechanism_summary,
               "mechanism_actions": dict(scheduler.counts),
               "mechanism_completed_candidates": len(mechanism.rows),
               "mechanism_constraint_rejections": len(rejections),
               "scope": "Real-data small-budget wiring test, not a PPO-versus-random efficacy estimate."}
    runner.dump(out / "search_smoke.json", summary)
    return summary
