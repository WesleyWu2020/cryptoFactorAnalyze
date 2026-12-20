"""Improve 3: the three arms, replayed from the frozen candidate archive.

The question is not "is PPO a good language model". It is whether the search
generator buys anything over (a) a uniform random search at the same token budget
and (b) the no-search initial pool, once the candidate *count* is held fixed.

Three arms, frozen here:

``ppo``      the archived DFQ/PPO search at its five seeds.
``random``   the archived uniform random search at the same five seeds.
``initial``  the five declared formulas at their step-0 weights — no search at all.

Token accounting (what the archive counted, restated so a later round cannot
redefine it):

* a **token** is one grammar token emitted by the generator; the budget comparison
  uses the same stream position for both search arms;
* a **completed** formula is one the grammar parsed into an evaluable expression;
* a **valid evaluable** formula is a completed formula whose single-factor IC is
  finite on the fit window;
* a **unique effective candidate** is a valid formula after normalising its
  identity; repeats inside a seed, across seeds, and replays of the same checkpoint
  are not independent samples;
* **pool insertion** is an accepted optimisation event, which is stricter than
  "valid": correlation and coverage screens can still reject a valid formula.

What this module does *not* do, and records instead: it reads no return. The
measurement gate in improve 1 failed (the three baseline estimators span 1.31 bp/day
against a 1.0 bp/day bound), so a new daily-return query would be measured through a
baseline that is not settled. The three-arm entry point, the synthetic tests and the
archive replay are the deliverable; the negative control and the return comparison
are registered but not run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import common

ARMS = ("ppo", "random", "initial")
TOKEN_BUDGET = 1024
NEGATIVE_CONTROL_TOKENS = 1024

AUDIT_ROOT = common.ROOT / "Reinforcement_Learning" / "audits" / "checkpoint_attribution" / "results"
EVENTS = AUDIT_ROOT / "candidate_events.csv"
BUDGET = AUDIT_ROOT / "candidate_budget.csv"
CHECKPOINTS = AUDIT_ROOT / "checkpoints.csv"

REGISTRATION = {
    "round": "dfq_v6_improve3",
    "arms": list(ARMS),
    "token_budget": TOKEN_BUDGET,
    "comparisons": {
        "same_token": ("at one common token budget, compare generation efficiency "
                       "(unique effective candidates per token) and the final validation IC"),
        "matched_candidates": ("for each fold and seed, replay the archived ledger to the "
                               "same N-th de-duplicated effective candidate and compare quality; "
                               "the shared N is the smallest per-seed maximum, never a favourable N"),
    },
    "definitions": {
        "token": "one grammar token emitted by the generator",
        "completed": "the formula parsed into an evaluable expression",
        "valid_evaluable": "completed and single-factor IC finite on the fit window",
        "unique_effective": "valid after normalising formula identity; repeats are not samples",
        "pool_insertion": "an accepted optimisation event (stricter than valid)",
    },
    "primary": ("matched effective-candidate-count paired daily lower bound of ppo - random, "
                "reported alongside the increment over the no-search initial pool"),
    "keep_ppo_rule": ("control available AND power sufficient AND paired lower bound > 0 AND the "
                      "negative control meets its registered bar"),
    "negative_control": {
        "unit": "repeat permutation of the training labels",
        "tokens_per_repeat": NEGATIVE_CONTROL_TOKENS,
        "repeats": 20,
        "seeds": [20261210],
        "false_positive_event": "a permuted run whose matched-N paired lower bound is above zero",
        "must_distinguish": ["whether the policy still selects after permuted labels",
                             "the false-positive rate of the whole selection+assessment pipeline"],
    },
    "status": "blocked_before_returns",
    "blocked_by": "dfq_v5 improve 1A: estimator spread 1.31 bp/day > 1.0 bp/day bound",
    "labels_read": 0,
}


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame


def same_token(checkpoints: pd.DataFrame, budget_frame: pd.DataFrame,
               *, budget: int = TOKEN_BUDGET) -> dict:
    """Generation efficiency and IC at one token position, per seed.

    ``optimized_distinct`` is the archive's own count of distinct optimised
    formulas up to that token, so it is a lower bound on unique effective
    candidates and does not reward a generator for emitting duplicates. The
    no-search arm carries no token stream; its signal is the step-0 pool, whose IC
    is the ``matched_candidate == 0`` row of the archive ledger.
    """
    rows = checkpoints[(checkpoints["stage"] == "train") & (checkpoints["token"] <= budget)]
    if rows.empty:
        return {"budget": budget, "seeds": 0}
    step0 = (budget_frame[(budget_frame["stage"] == "train")
                          & (budget_frame["matched_candidate"] == 0)]
             .set_index("seed")["initial_common_pearson_ic"].to_dict())
    last = (rows.sort_values("token").groupby(["strategy", "seed"]).tail(1))
    per_seed = {}
    for seed, group in last.groupby("seed"):
        table = {row["strategy"]: row for _, row in group.iterrows()}
        if not {"dfq", "random"} <= set(table) or int(seed) not in step0:
            continue
        initial_ic = float(step0[int(seed)])
        per_seed[int(seed)] = {
            "token": int(table["dfq"]["token"]),
            "optimized_distinct": {arm: int(table[arm]["optimized_distinct"]) for arm in ("dfq", "random")},
            "pool_size": {arm: int(table[arm]["pool_size"]) for arm in ("dfq", "random")},
            "common_pearson_ic": {"ppo": float(table["dfq"]["common_pearson_ic"]),
                                  "random": float(table["random"]["common_pearson_ic"]),
                                  "initial": initial_ic},
            "dfq_minus_random": float(table["dfq"]["common_pearson_ic"] - table["random"]["common_pearson_ic"]),
            "dfq_minus_initial": float(table["dfq"]["common_pearson_ic"] - initial_ic),
            "random_minus_initial": float(table["random"]["common_pearson_ic"] - initial_ic),
            "efficiency_ratio": (float(table["dfq"]["optimized_distinct"])
                                 / table["random"]["optimized_distinct"]
                                 if table["random"]["optimized_distinct"] else None),
        }
    return {"budget": budget, "seeds": len(per_seed), "per_seed": per_seed,
            "mean_dfq_minus_random": float(np.mean([v["dfq_minus_random"] for v in per_seed.values()]))
            if per_seed else None,
            "mean_dfq_minus_initial": float(np.mean([v["dfq_minus_initial"] for v in per_seed.values()]))
            if per_seed else None,
            "mean_eff_ratio": float(np.mean([v["efficiency_ratio"] for v in per_seed.values()
                                             if v["efficiency_ratio"] is not None])) if per_seed else None}


def matched(budget_frame: pd.DataFrame, *, stage: str = "train") -> dict:
    """Replay to a common N per seed, then to one common N across seeds.

    Nested N values reuse the same labels and candidates, so they are one path, not
    a set of independent trials. The cross-seed number uses the smallest per-seed
    maximum so no seed contributes a shorter, easier path.
    """
    frame = budget_frame[budget_frame["stage"] == stage].copy()
    if frame.empty:
        return {"stage": stage, "seeds": 0}
    per_seed = {}
    for seed, group in frame.groupby("seed"):
        group = group.sort_values("matched_candidate")
        group = group[group["dfq_full_optimization_count"] > 0]
        if group.empty:
            continue
        endpoint = group.iloc[-1]
        per_seed[int(seed)] = {
            "max_common_candidate": int(endpoint["matched_candidate"]),
            "token": {"dfq": int(endpoint["dfq_token"]), "random": int(endpoint["random_token"])},
            "common_pearson_ic": {
                "ppo": float(endpoint["dfq_common_pearson_ic"]),
                "random": float(endpoint["random_common_pearson_ic"]),
                "initial": float(endpoint["initial_common_pearson_ic"]),
            },
            "dfq_minus_random": float(endpoint["dfq_minus_random_common_pearson_ic"]),
            "dfq_minus_initial": float(endpoint["dfq_common_pearson_ic"]
                                       - endpoint["initial_common_pearson_ic"]),
            "random_minus_initial": float(endpoint["random_common_pearson_ic"]
                                          - endpoint["initial_common_pearson_ic"]),
            "shared_valid_days": int(endpoint["shared_valid_days"]),
        }
    if not per_seed:
        return {"stage": stage, "seeds": 0}
    common_n = min(v["max_common_candidate"] for v in per_seed.values())
    at_common = {}
    for seed, group in frame.groupby("seed"):
        row = group[group["matched_candidate"] == common_n]
        if row.empty:
            continue
        row = row.iloc[0]
        at_common[int(seed)] = {
            "dfq_minus_random": float(row["dfq_minus_random_common_pearson_ic"]),
            "dfq_minus_initial": float(row["dfq_common_pearson_ic"] - row["initial_common_pearson_ic"]),
            "random_minus_initial": float(row["random_common_pearson_ic"] - row["initial_common_pearson_ic"]),
            "token": {"dfq": int(row["dfq_token"]), "random": int(row["random_token"])},
        }
    return {"stage": stage, "seeds": len(per_seed), "per_seed": per_seed,
            "common_candidate": common_n, "at_common_candidate": at_common,
            "mean_dfq_minus_random": float(np.mean([v["dfq_minus_random"] for v in per_seed.values()])),
            "mean_dfq_minus_initial": float(np.mean([v["dfq_minus_initial"] for v in per_seed.values()])),
            "mean_random_minus_initial": float(np.mean([v["random_minus_initial"] for v in per_seed.values()])),
            "wins_vs_random": int(sum(v["dfq_minus_random"] > 0 for v in per_seed.values())),
            "wins_vs_initial": int(sum(v["dfq_minus_initial"] > 0 for v in per_seed.values())),
            "at_common_mean_dfq_minus_random": float(np.mean([v["dfq_minus_random"] for v in at_common.values()])) if at_common else None,
            "at_common_wins_vs_random": int(sum(v["dfq_minus_random"] > 0 for v in at_common.values()))}


def duplicates(events: pd.DataFrame) -> dict:
    """Cross-seed and within-seed repeats, exactly as the archive counted them."""
    out = {}
    for strategy, group in events.groupby("strategy"):
        out[strategy] = {
            "seeds": int(len(group)),
            "complete_events": int(group["completed_events"].sum()),
            "unique_complete": int(group["unique_complete"].sum()),
            "repeated_complete": int(group["repeated_complete_events"].sum()),
            "optimization_events": int(group["optimization_events"].sum()),
            "unique_optimized": int(group["unique_optimized"].sum()),
            "repeated_optimization": int(group["repeated_optimization_events"].sum()),
            "within_seed_repeated_optimizations": int(group["within_seed_repeated_optimizations"].sum()),
        }
    out["cross_seed_repeat_share"] = {
        strategy: (1.0 - out[strategy]["unique_optimized"] / max(out[strategy]["optimization_events"], 1))
        for strategy in ("dfq", "random") if strategy in out}
    return out


#: The archive stores one row per seed and one ``seed="all"`` row. The ``all`` row
#: is the de-duplicated union, so it is never summed with the per-seed rows: doing
#: that double-counts every formula that appears in more than one seed.
def archive_accounting(events: pd.DataFrame, checkpoints: pd.DataFrame, *,
                       budget: int = TOKEN_BUDGET) -> dict:
    """1,024-token accounting with the two de-duplication conventions kept apart.

    ``within_seed`` sums each seed's own distinct count; ``cross_seed`` is the
    archive's ``seed="all"`` row. Their difference is what de-duplicating across
    seeds removes, which the per-seed rows cannot show.
    """
    per_seed = events[events["seed"].astype(str) != "all"]
    union = events[events["seed"].astype(str) == "all"].set_index("strategy")
    columns = ("completed_events", "unique_complete", "repeated_complete_events",
               "scorable_events", "unique_scorable", "optimization_events",
               "unique_optimized", "within_seed_repeated_optimizations")
    strategies = [name for name in ("dfq", "random") if name in set(per_seed["strategy"])]
    totals = {}
    for strategy in strategies:
        block = per_seed[per_seed["strategy"] == strategy]
        within = {column: int(block[column].sum()) for column in columns}
        across = ({column: int(union.at[strategy, column]) for column in columns}
                  if strategy in union.index else {})
        totals[strategy] = {
            "seeds": int(len(block)),
            "within_seed": within,
            "cross_seed_union": across,
            "removed_by_cross_seed_dedup": {
                column: within[column] - across.get(column, within[column])
                for column in ("unique_complete", "unique_scorable", "unique_optimized")},
        }

    at_budget = {}
    rows = checkpoints[(checkpoints["stage"] == "train") & (checkpoints["token"] == budget)]
    for strategy in strategies:
        block = rows[rows["strategy"] == strategy]
        per_seed_counts = block.sort_values("seed").groupby("seed")["optimized_distinct"].max()
        at_budget[strategy] = {
            "seeds": int(len(per_seed_counts)),
            "insertions_total": int(per_seed_counts.sum()),
            "insertions_per_seed": {int(seed): int(value)
                                    for seed, value in per_seed_counts.items()},
            "pool_size_total": int(block.groupby("seed")["pool_size"].max().sum()),
            "new_formulas_total": int(block["new_formulas"].sum()),
            "initial_pool": int(block["pool_size"].min() - block["new_formulas"].min())
            if len(block) else None,
        }
    ratio = {}
    if {"dfq", "random"} <= set(at_budget):
        per_seed_ratios = []
        for seed, value in at_budget["dfq"]["insertions_per_seed"].items():
            other = at_budget["random"]["insertions_per_seed"].get(seed)
            if other:
                per_seed_ratios.append(value / other)
        ratio = {
            "cross_seed_totals": (at_budget["dfq"]["insertions_total"]
                                  / max(at_budget["random"]["insertions_total"], 1)),
            "mean_of_per_seed_ratios": float(np.mean(per_seed_ratios)) if per_seed_ratios else None,
            "per_seed_ratios": {seed: value / at_budget["random"]["insertions_per_seed"][seed]
                                for seed, value in at_budget["dfq"]["insertions_per_seed"].items()
                                if at_budget["random"]["insertions_per_seed"].get(seed)},
        }
    return {
        "budget_tokens": int(budget),
        "unit_note": ("the matched N counts accepted in-pool optimisation events; it is not "
                      "the count of all de-duplicated valid candidates"),
        "stream_totals_excluding_seed_all": totals,
        "at_budget": at_budget,
        "ratio": ratio,
        "definition_gap": ("the archive records completed/valid de-duplication as whole-stream "
                           "totals and per-checkpoint only the distinct optimised count, so a "
                           "valid-but-rejected count at an intermediate token position cannot "
                           "be recovered from these files"),
        "reconciliation_against_quoted": {
            "quoted": {"valid": {"dfq": 46, "random": 47}, "pool_insertions": {"dfq": 45, "random": 46}},
            "recomputed_pool_insertions": {
                name: at_budget.get(name, {}).get("insertions_total") for name in strategies},
            "reproduced": ("pool insertions" if all(
                at_budget.get(name, {}).get("insertions_total") == quoted
                for name, quoted in (("dfq", 45), ("random", 46))) else "not reproduced"),
            "unrecomputed": ("a distinct valid-candidate count at the 1,024-token position is "
                             "not stored in candidate_events/candidate_budget/checkpoints"),
        },
    }


def replay() -> dict:
    checkpoints = _read(CHECKPOINTS)
    budget = _read(BUDGET)
    events = _read(EVENTS)
    return common.seal({
        "kind": "improve3_archive_replay",
        "registration": REGISTRATION,
        "same_token": same_token(checkpoints, budget),
        "matched_train": matched(budget, stage="train"),
        "matched_validation": matched(budget, stage="validation"),
        "duplicates": duplicates(events),
        "accounting": archive_accounting(events, checkpoints),
        "policy_after_permuted_labels": "not_run",
        "pipeline_false_positive_rate": {"numerator": None, "denominator": 0, "interval": None},
        "decision": {
            "status": "blocked_before_returns",
            "reason": ("the measurement gate in improve 1 failed, so no new daily-return query "
                       "is started; the archive replay is a label-window IC comparison, not the "
                       "registered return statistic"),
            "ppo_default": "unproven (not retained, not removed); entry point kept for replay",
            "budget": "no new PPO training",
            "statistics_corrected": ("the archive arithmetic now excludes the seed=all duplicate "
                                     "and reports per-seed endpoints apart from the unified N; "
                                     "no generator, reward or survival rule was changed"),
        },
        "labels_read": 0,
    })


def compare_synthetic(ppo: dict[int, float], random: dict[int, float], initial: float,
                      *, common_candidate: int) -> dict:
    """The comparison arithmetic, isolated so a test can pin the rules.

    ``ppo`` and ``random`` map seed -> IC at the *same* ``common_candidate`` N.
    """
    if set(ppo) != set(random):
        raise ValueError("the two arms must share one set of seeds")
    if not ppo:
        return {"seeds": 0, "outcome": "insufficient"}
    diff = {seed: ppo[seed] - random[seed] for seed in ppo}
    vs_initial = {seed: ppo[seed] - initial for seed in ppo}
    return {"seeds": len(ppo), "common_candidate": common_candidate,
            "mean_ppo_minus_random": float(np.mean(list(diff.values()))),
            "mean_ppo_minus_initial": float(np.mean(list(vs_initial.values()))),
            "wins_vs_random": int(sum(v > 0 for v in diff.values())),
            "nested_prefixes_are_not_independent": True}


def candidate_prefix(path: Path, *, budget: int, grammar=None) -> tuple[dict, int]:
    """Count canonical formula identities in the token prefix and full insertion events."""
    import json
    from math import isfinite

    from Reinforcement_Learning.grammar import Grammar

    grammar = Grammar() if grammar is None else grammar
    categories = {key: set() for key in ("completed", "finite_train_ic", "inserted")}
    endpoint = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            inserted = row.get("reason") == "accepted" and "adam_steps" in row
            endpoint += int(inserted)
            formula = row.get("formula")
            if row["token_step"] > budget or formula is None:
                continue
            identity = grammar.parse_formula(formula.strip()).formula()
            categories["completed"].add(identity)
            ic = row.get("single_train_pearson_ic")
            if ic is not None and isfinite(ic):
                categories["finite_train_ic"].add(identity)
            if inserted:
                categories["inserted"].add(identity)
    return categories, endpoint


def archive_supplement(run: Path, replay_path: Path, *, budget: int = TOKEN_BUDGET) -> dict:
    """Supplement the frozen IC replay without opening any evaluation inputs."""
    from Reinforcement_Learning.grammar import Grammar

    config_path = run / "config.json"
    config = common.load(config_path)
    grammar = Grammar(config["max_tokens"], config["window_copies"])
    replay = common.load(replay_path)
    sources = [common.file_receipt(path) for path in (config_path, replay_path)]
    by_seed, totals = {}, {"ppo": {}, "random": {}}
    for seed in config["seeds"]:
        counts, endpoints = {}, {}
        for arm, prefix in (("ppo", "dfq"), ("random", "random")):
            path = run / f"{prefix}_{seed}" / "candidates.jsonl"
            sources.append(common.file_receipt(path))
            identities, endpoints[arm] = candidate_prefix(path, budget=budget, grammar=grammar)
            counts[arm] = {key: len(values) for key, values in identities.items()}
            for key, count in counts[arm].items():
                totals[arm][key] = totals[arm].get(key, 0) + count
        by_seed[str(seed)] = {**counts, "ppo_random_ratio": _count_ratios(counts),
                              "max_common_optimization_events": min(endpoints.values())}

    common_n = min(row["max_common_optimization_events"] for row in by_seed.values())
    matched_results = {}
    for stage in ("train", "validation"):
        matched_archive = replay[f"matched_{stage}"]
        if (common_n != matched_archive["common_candidate"]
                or any(row["max_common_optimization_events"]
                       != matched_archive["per_seed"][seed]["max_common_candidate"]
                       for seed, row in by_seed.items())):
            raise ValueError(f"{stage} archived matched-N endpoints differ from candidate logs")
        matched_results[stage] = matched_archive

    mean_ratios = {}
    for key in totals["ppo"]:
        ratios = [row["ppo_random_ratio"][key] for row in by_seed.values()
                  if row["ppo_random_ratio"][key] is not None]
        mean_ratios[key] = float(np.mean(ratios)) if ratios else None

    return {
        "sources": sources, "token_step_max_inclusive": budget,
        "identity": "canonical legacy grammar formula; deduplicated separately within each seed and arm",
        "per_seed": by_seed, "totals_across_seed_rows": totals,
        "ppo_random_ratio_of_totals": _count_ratios(totals),
        "mean_of_seed_ratios": mean_ratios,
        "matched_n_unit": "accepted pool optimization events, excluding initial pool",
        "common_n": common_n, "matched_archived_ic": matched_results,
        "new_ppo_training_runs": 0,
    }


def _count_ratios(counts: dict) -> dict:
    return {key: value / counts["random"][key] if counts["random"][key] else None
            for key, value in counts["ppo"].items()}
