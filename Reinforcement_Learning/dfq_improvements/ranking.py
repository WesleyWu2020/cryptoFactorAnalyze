"""Frozen candidate bank and next-fold evaluation of training-only scores."""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from Reinforcement_Learning.dfq_2026.protocol import label_maturity
from Reinforcement_Learning.dfq_v4.rewardx import residual_reward_fixed
from Reinforcement_Learning.grammar import Grammar, Node, VERSION
from Reinforcement_Learning.market import INITIAL_FORMULAS
from Reinforcement_Learning.pool import daily_ic, finite_mean

from . import baseline, evaluate, panels, protocol as p, syntax


CORE = ("random", "single_ic", "pool_ic", "marginal_ic", "residual", "fast")
LEARNED = ("marginal_ic", "residual", "fast", "full")


def bank(out):
    grammar = Grammar(completion_mask=True)
    nodes, _, _, _ = syntax.sample(grammar, p.SEED, p.STEPS)
    initial = {syntax.canonical(grammar.parse_formula(formula)) for formula in INITIAL_FORMULAS.values()}
    known = set(initial)
    result = {name: Node("Neg", (Node("mechanism_" + name),)) for name in p.MECHANISM}
    record = {name: {"template": spec, "direction": 1} for name, spec in p.MECHANISM.items()}
    count = 0
    for node in nodes:
        key = syntax.canonical(node)
        if not node.args or node.repeats_unary() or key in known:
            continue
        known.add(key)
        count += 1
        name = f"random_{count:02d}"
        result[name] = node
        record[name] = {"formula": node.formula(), "rpn": node.rpn(), "ast": node.record(), "direction": 1}
        if count == p.RANDOM_CANDIDATES:
            break
    assert count == p.RANDOM_CANDIDATES
    path = out / "candidate_bank.json"
    body = {"seed": p.SEED, "operator_version": VERSION, "features": grammar.feature_names, "bank": record}
    if path.exists():
        import json
        assert json.loads(path.read_text()) == json.loads(json.dumps(body))
    else:
        p.dump(path, body)
    return result


def history(node):
    child_days = max((history(arg) for arg in node.args if isinstance(arg, Node)), default=0)
    if not node.args:
        return {"ret1": 1, "amihud": 1, "log_relative_quote_volume": 19}.get(node.name, 0)
    window = node.args[-1]
    if isinstance(window, int):
        return child_days + window - int(node.name not in {"Lag", "Delta", "TsPct"})
    return child_days


def candidate_evaluator(stage, candidates):
    mechanism, _ = panels.orderflow(stage)
    by_node = {node: mechanism[name] for name, node in candidates.items() if name in mechanism}

    def value(node):
        return by_node[node] if node in by_node else stage.evaluator(node)

    return value


def stability(raw, anchor, dates):
    parts = np.array_split(np.arange(len(dates)), 3)
    config = {**anchor.residual_config, "min_days": 10}
    scores, valid = [], []
    for part in parts:
        result = residual_reward_fixed(raw[part], [x[part] for x in anchor.anchor_panels_raw],
                                       anchor.labels[part], anchor.eligible[part], dates[part], config=config)
        scores.append(result["components"].get("mean_ic"))
        valid.append(result["components"].get("valid_days", 0))
    if any(value is None for value in scores):
        return {"segment_ic": scores, "segment_ic_days": valid, "lower_quartile": None}
    return {"segment_ic": scores, "segment_ic_days": valid, "lower_quartile": np.quantile(scores, 0.25),
            "worst": min(scores), "without_best": np.mean(sorted(scores)[:2])}


def target_overlap(left, right):
    x, y = np.sign(left.fillna(0).to_numpy()), np.sign(right.fillna(0).to_numpy())
    denom = (x != 0).sum(axis=1) + (y != 0).sum(axis=1)
    shared = (x != 0) & (x == y)
    active = (x != 0).any(axis=1) & (y != 0).any(axis=1)
    if active.sum() < 5:
        return None
    return float((2 * shared.sum(axis=1)[active] / denom[active]).mean())


def top(rows, method, names, size):
    scores = {name: rows[name].get(method) for name in names if rows[name].get(method) is not None}
    if len(scores) < size:
        return []
    if len(set(scores.values())) <= 1:
        return []
    return sorted(scores, key=lambda name: (-scores[name], name))[:size]


def training_scores(stage, candidates, seed, *, run_accounts=True):
    rng = np.random.default_rng(seed)
    value = candidate_evaluator(stage, candidates)
    anchor, level, original = baseline.pools(stage, value)
    scheduled = p.grid(stage.open.index, stage.start, stage.maturity)
    dates = stage.open.index[stage.sample]
    refs = {member.name: evaluate.holdings(value(member.node) * np.sign(weight), scheduled,
                                           stage.start, stage.maturity)
            for member, weight in zip(level.members, level.weights, strict=True)}
    rows, targets, seen = {}, {}, {}
    for name, node in candidates.items():
        panel = value(node)
        raw = panel.iloc[stage.sample].to_numpy()
        available = np.isfinite(raw) & anchor.eligible
        ic, n = daily_ic(raw, anchor.labels)
        ic[n < 8] = np.nan
        coverage = available.sum() / anchor.eligible.sum()
        weights = evaluate.holdings(panel, scheduled, stage.start, stage.maturity)
        active = weights.abs().sum(axis=1).gt(1e-12).mean()
        row = {"coverage": coverage, "active_targets_share": active,
               "raw_ic_days": int(np.isfinite(ic).sum()),
               "full_status": "not_evaluated"}
        rows[name] = row
        if coverage < p.MIN_COVERAGE or active < p.MIN_COVERAGE or row["raw_ic_days"] < 40:
            row["status"] = "coverage_or_ic_gate"
            continue
        signature = syntax.target_signature(weights.fillna(0))
        row["train_holdings_sha256"] = signature
        if signature in seen:
            row.update(status="training_holdings_duplicate", representative=seen[signature])
            continue
        seen[signature] = name
        targets[name] = weights
        row.update(status="eligible", random=rng.random(), single_ic=finite_mean(ic))
        original_event = baseline.clone(original).propose(node)
        a2 = baseline.clone(level).propose(node)
        fixed = baseline.clone(anchor)
        prior = fixed.freeze()
        fixed_event = fixed.propose(node)
        if fixed_event["reason"] == "residual_unavailable":
            assert fixed.freeze() == prior
        else:
            assert a2["reason"] == fixed_event["reason"]
            assert baseline.clone(level).freeze() == prior
            assert a2.get("optimized_weights_before_eviction") == fixed_event.get("optimized_weights_before_eviction")
        accepted = {"accepted", "accepted_with_eviction", "candidate_evicted"}
        row.update(pool_ic=original_event["combination_train_pearson_ic"]
                   if original_event["reason"] in accepted else None,
                   marginal_ic=a2["delta_combination_train_pearson_ic"] if a2["reason"] in accepted else None,
                   pool_reason=original_event["reason"], a2_reason=a2["reason"],
                   residual_reason=fixed_event["reason"], residual_basis=fixed_event.get("reward_basis"))
        residual = fixed_event.get("residual") or {}
        if fixed_event["reason"] in accepted and fixed_event.get("reward_basis") == "residual_z":
            row["residual"] = fixed_event["reward"]
            row["residual_diagnostics"] = residual
            stat = stability(raw, anchor, dates)
            row["stability"] = stat
            if stat["lower_quartile"] is not None:
                tokens, warmup = (len(node.rpn()), history(node)) if name not in p.MECHANISM else (
                    {"A": 2, "B": 1, "C": 6, "D": 8, "E": 6}[name], 20)
                complexity = tokens / 20 + warmup / 60
                predictive = residual["mean_ic"] / residual["se_used"]
                row.update(fast=predictive + 0.5 * stat["lower_quartile"] / 0.02 - 0.05 * complexity,
                           complexity={"tokens": tokens, "warmup_days": warmup})
    eligible = sorted(name for name in targets if all(rows[name].get(method) is not None for method in CORE))
    fast_names = top(rows, "fast", eligible, min(len(eligible), p.FULL_FAST))
    remainder = sorted(set(eligible) - set(fast_names))
    audit_names = sorted(rng.choice(remainder, size=min(p.RANDOM_AUDIT, len(remainder)), replace=False).tolist())
    training_ledgers = {}
    for name in [*fast_names, *audit_names] if run_accounts else []:
        ledger, report = evaluate.account(stage, value(candidates[name]), targets[name], stage.start, stage.maturity)
        rows[name].update(full_status=report["status"], full_account=report)
        if ledger is None:
            continue
        training_ledgers[name] = ledger
        overlaps = {ref: target_overlap(targets[name], weight) for ref, weight in refs.items()}
        assessed = [(overlap, ref) for ref, overlap in overlaps.items() if overlap is not None]
        if not assessed:
            rows[name]["full_status"] = "insufficient_reference_overlap"
            continue
        overlap, nearest = max(assessed)
        mean_net = ledger.net_bp.mean()
        rows[name].update(full=rows[name]["fast"] + 0.25 * mean_net / 10 + 0.25 * (1 - overlap),
                          novelty=1 - overlap, nearest_reference=nearest)
    return rows, eligible, fast_names, audit_names, training_ledgers, original.freeze()


def metrics(rows, method, names, forward, signatures, selected):
    usable = [name for name in names if name in forward.columns and rows[name].get(method) is not None]
    means = forward[usable].mean()
    observed = [rows[name][method] for name in usable]
    rho = None
    if len(usable) >= p.TOP_K and len(set(observed)) > 1 and means.nunique() > 1:
        rho = float(spearmanr(observed, means.to_numpy()).statistic)
    chosen = forward.reindex(columns=selected)
    complete = len(selected) == p.TOP_K and chosen.notna().all().all()
    return {
        "candidates": len(usable), "spearman": rho, "top": selected, "top_with_complete_ledger": len(
            set(selected).intersection(usable)),
        "mean_top_net_bp": float(chosen.mean().mean()) if complete else None,
        "positive_share": float(chosen.mean().gt(0).mean()) if complete else None,
        "unique_next_targets": len({signatures[name] for name in selected if name in signatures}),
    }


def comparisons(rows, broad, common, forward, signatures, selections):
    summaries = {}
    contrasts = {}
    for domain, population, methods in (("broad", broad, CORE), ("common", common, (*CORE, "full"))):
        base = forward.reindex(columns=population).mean(axis=1, skipna=False)
        subsets = {}
        for method in methods:
            picked = selections[domain][method]
            summary = metrics(rows, method, population, forward, signatures, picked)
            subsets[method] = summary
            if method == "random":
                continue
            top_returns = forward.reindex(columns=picked).mean(axis=1, skipna=False)
            summary["expected_random_k_net_bp"] = base.mean()
            series = top_returns - base
            summary["top_minus_random_bp"] = series.mean()
            contrasts[f"{domain}:{method}-random"] = series
            if domain == "common" and method in LEARNED:
                simple = forward.reindex(columns=selections[domain]["single_ic"]).mean(axis=1, skipna=False)
                summary["top_minus_single_ic_bp"] = (top_returns - simple).mean()
                contrasts[f"{domain}:{method}-single_ic"] = top_returns - simple
        summaries[domain] = subsets
    return summaries, pd.DataFrame(contrasts)


def run(out, ext):
    candidates = bank(out)
    folds, contrasts, ledgers = {}, [], []
    for number, (train_end, test_start, test_end) in enumerate(p.FOLDS):
        training = p.stage(train_end, with_labels=True, extended=ext)
        maturity = label_maturity(training, training.config)
        assert maturity["labels_finite_beyond_maturity"] == 0
        if number == 0:
            p.dump(out / "baseline_fold_replay.json",
                   baseline.replay(training, candidate_evaluator(training, candidates), candidates))
        rows, broad, fast, audit, trained, reference = training_scores(training, candidates, p.SEED + number)
        common = [name for name in broad if rows[name].get("full") is not None]
        selections = {
            "broad": {method: top(rows, method, broad, p.TOP_K) for method in CORE},
            "common": {method: top(rows, method, common, p.TOP_K) for method in (*CORE, "full")},
        }
        frozen = {"train_maturity": maturity, "reference": reference, "candidate_rows": rows,
                  "broad_population": broad, "common_ledger_population": common,
                  "full_top_fast": fast, "full_random_audit": audit, "selections": selections}
        path = out / f"ranking_frozen_{train_end}.json"
        p.dump(path, frozen)
        frozen_sha = p.sha256_file(path)
        del training
        next_stage = p.stage(test_end, start=test_start, extended=ext)
        assert next_stage.labels is None
        value = candidate_evaluator(next_stage, candidates)
        dates = p.grid(next_stage.open.index, test_start, test_end)
        next_ledgers, next_reports, signatures = {}, {}, {}
        for name in broad:
            values = value(candidates[name])
            weights = evaluate.holdings(values, dates, test_start, test_end)
            ledger, info = evaluate.account(next_stage, values, weights, test_start, test_end)
            next_reports[name] = info
            if ledger is not None:
                signatures[name] = syntax.target_signature(weights.fillna(0))
                next_ledgers[name] = ledger
        forward = pd.DataFrame({name: ledger.net_bp for name, ledger in next_ledgers.items()})
        summary, differences = comparisons(rows, broad, common, forward, signatures, selections)
        assert p.sha256_file(path) == frozen_sha
        top_actual = list(forward.mean().sort_values(ascending=False, kind="stable").head(p.TOP_K).index)
        folds[test_start] = {
            "training_sha256": frozen_sha, "train_end": train_end, "next_end": test_end,
            "status_counts": dict(Counter(row["status"] for row in rows.values())),
            "broad_count": len(broad), "common_count": len(common), "completed_next_accounts": len(next_ledgers),
            "next_holdings_sha256": signatures, "next_accounts": next_reports, "methods": summary,
            "missed_by_fast_overall_top": (len(set(top_actual) - set(fast)) / p.TOP_K
                                           if len(top_actual) == p.TOP_K and len(fast) < len(broad) else None),
            "later_top_k_audit_recoveries": len(set(top_actual) & set(audit)),
            "later_top_k": top_actual,
        }
        p.dump(out / "ranking_progress.json", folds)
        contrasts.append(differences)
        for role, batch in (("train", trained), ("next", next_ledgers)):
            if batch:
                ledgers.append(pd.concat(batch, names=["candidate", "date"]).assign(fold=test_start, split=role))
        print(f"ranking {test_start}: {len(broad)} broad, {len(common)} common, {len(next_ledgers)} complete", flush=True)
    intervals = evaluate.intervals(pd.concat(contrasts))
    verdicts = {}
    for method in LEARNED:
        rho = [fold["methods"]["common"][method]["spearman"] for fold in folds.values()]
        positive = sum(x is not None and x > 0 for x in rho)
        checks = [intervals[f"common:{method}-{control}"] for control in ("random", "single_ic")]
        if positive > 2 and all(x.get("mean_bp_per_day", -np.inf) > p.FLOOR_BP
                                and x.get("simultaneous_interval_bp", [-np.inf])[0] > 0 for x in checks):
            verdict = "pass"
        elif any(x.get("simultaneous_interval_bp", [-np.inf, np.inf])[1] < p.FLOOR_BP for x in checks):
            verdict = "below_economic_requirement"
        else:
            verdict = "insufficient_precision"
        verdicts[method] = {"verdict": verdict, "positive_spearman_folds": positive}
    p.dump(out / "ranking.json", {"folds": folds, "intervals": intervals, "verdicts": verdicts,
                                  "next_target_identity": "signed weights rounded to 12 decimals"})
    if ledgers:
        pd.concat(ledgers).to_parquet(out / "ranking_ledgers.parquet")
    return verdicts
