"""Read-only checkpoint attribution for the frozen Crypto DFQ run."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from factor_common.grouping import target_weights
from Reinforcement_Learning.market import Stage, evaluate_benchmark, evaluate_stage
from Reinforcement_Learning.pool import daily_ic, normalize
from Reinforcement_Learning.runner import ROOT, digest, make_grammar, run_files, verify_artifact

RUN = ROOT / "Reinforcement_Learning/runs/crypto_cpu_5x4096"
STEPS = (0, 1024, 2048, 3072, 4096)
METHODS = ("dfq", "random")
PARTS = ("A", "B", "C", "D")
EPS = 1e-12


def read(path):
    return json.loads(path.read_text())


def history_fingerprint():
    files = sorted(path for path in RUN.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    return {str(path.relative_to(RUN)): digest(path) for path in files}


def formula_record(formula, grammar):
    node = grammar.parse_formula(formula)
    assert node.formula() == formula
    return {"formula": formula, "ast": node.record(), "rpn": list(node.rpn())}


def reconstruct(arm, initial, grammar):
    """Use only accepted event weights. Append order is defined by Pool.propose."""
    key = arm["strategy"], arm["seed"]
    events = [json.loads(s) for s in (RUN / f"{key[0]}_{key[1]}/candidates.jsonl").read_text().splitlines()]
    steps = [e["token_step"] for e in events]
    assert len(steps) == len(set(steps)) and steps == sorted(steps) and max(steps) <= STEPS[-1]
    accepted = [e for e in events if "adam_steps" in e]
    assert len(accepted) == arm["pool_adam_optimizations"]
    seen = {m["formula"] for m in initial}
    members = list(initial)
    states = [(0, members)]
    for e in accepted:
        assert e["reason"] == "accepted" and "evicted_formula" not in e
        formula = e["formula"]
        assert formula not in seen and len(e["optimized_weights_before_eviction"]) == e["pool_size"] == len(members) + 1
        seen.add(formula)
        members = [*members, {**formula_record(formula, grammar), "name": formula,
                             "single_train_pearson_ic": e["single_train_pearson_ic"]}]
        members = [{**member, "weight": weight} for member, weight in
                   zip(members, e["optimized_weights_before_eviction"], strict=True)]
        assert np.isfinite([m["weight"] for m in members]).all()
        states.append((e["token_step"], members))
    by_step = {}
    for cp in arm["validation_checkpoints"]:
        verify_artifact(RUN, cp["pool"], cp["pool_sha256"])
        snapshot = read(RUN / cp["pool"])
        n = sum(token <= cp["step"] for token, _ in states[1:])
        assert snapshot["members"] == states[n][1] and snapshot["token_steps"] == cp["step"]
        by_step[cp["step"]] = (n, snapshot["members"], snapshot["combination_train_pearson_ic"],
                             cp["validation_combination_pearson_ic"])
    assert tuple(sorted(by_step)) == STEPS
    return events, accepted, states, by_step


def event_counts(histories):
    rows = []
    for strategy in METHODS:
        by_seed = {seed: h[0] for (name, seed), h in histories.items() if name == strategy}
        for seed, events in [*by_seed.items(), ("all", sum(by_seed.values(), []))]:
            complete = [e["formula"] for e in events if e["formula"] is not None]
            scorable = [e["formula"] for e in events if e.get("single_train_pearson_ic") is not None]
            accepted = [e["formula"] for e in events if "adam_steps" in e]
            event_key = "formula"
            rows.append({"strategy": strategy, "seed": seed, "identity": event_key,
                         "completed_events": len(complete), "unique_complete": len(set(complete)),
                         "repeated_complete_events": len(complete) - len(set(complete)),
                         "scorable_events": len(scorable), "unique_scorable": len(set(scorable)),
                         "optimization_events": len(accepted), "unique_optimized": len(set(accepted)),
                         "repeated_optimization_events": len(accepted) - len(set(accepted)),
                         "within_seed_repeated_optimizations": sum(
                             len(h[1]) - len({e["formula"] for e in h[1]})
                             for (name, sid), h in histories.items()
                             if name == strategy and (seed == sid or seed == "all"))})
    return rows


class Signals:
    def __init__(self, stage, grammar, initial):
        self.stage = stage
        self.grammar = grammar
        self.initial = initial
        self.old = {m["formula"] for m in initial}
        self.index = stage.open.loc[stage.start:stage.maturity].index
        self.columns = stage.open.columns
        self.full_eligible = stage.evaluator.eligible.to_numpy()
        self.slice = stage.open.index.slice_indexer(stage.start, stage.maturity)
        self.eligible = self.full_eligible[self.slice]
        self.score_index = stage.open.index[stage.sample]
        self.sample = self.index.get_indexer(self.score_index)
        assert (self.sample >= 0).all()
        self.labels = stage.labels.loc[self.score_index].to_numpy()
        self.cache = {}
        self.reward_cache = {}
        self.max_raw_split_error = 0.0

    def raw(self, member, *, score_window_only=True):
        node = self.grammar.parse_rpn(("BEG", *member["rpn"], "SEP"))
        assert node.formula() == member["formula"] and node.record() == member["ast"]
        raw = self.stage.evaluator(node)
        return raw.loc[self.index] if score_window_only else raw

    def panel(self, member):
        formula = member["formula"]
        if formula not in self.cache:
            values = self.raw(member, score_window_only=False).to_numpy(dtype=float)
            normalized = normalize(values, self.full_eligible, fill=True)
            self.cache[formula] = np.ascontiguousarray(np.where(
                self.full_eligible, normalized, 0.0)[self.slice])
        return self.cache[formula]

    def training_reward(self, members):
        # Pool.propose z-scores sampled inputs, whereas the exported signal does
        # this on the full historical panel. Reproduce both memory layouts.
        eligible = self.full_eligible[self.stage.sample]
        total = np.zeros(eligible.shape)
        for member in members:
            formula = member["formula"]
            if formula not in self.reward_cache:
                raw = self.raw(member, score_window_only=False).to_numpy(dtype=float)[self.stage.sample]
                self.reward_cache[formula] = np.where(eligible, normalize(raw, eligible, fill=True), 0.0)
            total += member["weight"] * self.reward_cache[formula]
        return mean(daily_ic(normalize(total, eligible, fill=True), self.labels)[0])

    def weighted(self, members):
        total = np.zeros(self.eligible.shape)
        for member in members:
            total += member["weight"] * self.panel(member)
        return total

    def standard(self, raw):
        return normalize(raw, self.eligible, fill=True)

    def split(self, members, initial_signal):
        old = [m for m in members if m["formula"] in self.old]
        new = [m for m in members if m["formula"] not in self.old]
        old_raw, new_raw, full_raw = map(self.weighted, (old, new, members))
        err = float(np.max(np.abs(old_raw + new_raw - full_raw)))
        assert err <= EPS
        self.max_raw_split_error = max(self.max_raw_split_error, err)
        return dict(A=initial_signal, B=self.standard(old_raw), C=self.standard(full_raw), D=self.standard(new_raw))

    def frame(self, array):
        return pd.DataFrame(array, index=self.index, columns=self.columns)

    def score(self, values, labels=None):
        labels = self.labels if labels is None else labels
        a = values[self.sample]
        return daily_ic(a, labels)[0], daily_ic(a, labels, rank=True)[0]


def mean(array):
    return float(np.nanmean(array)) if np.isfinite(array).any() else np.nan


def metric(scores, mask=None):
    p, r = scores
    if mask is not None:
        p, r = p[mask], r[mask]
    return {"pearson_ic": mean(p), "rank_ic": mean(r), "valid_days": int(np.isfinite(p).sum())}


def prefixed(prefix, values):
    return {f"{prefix}_{key}": value for key, value in values.items()}


def common_pairs(signals, arrays):
    """Intersect coin-days first, then require evaluable Pearson and rank on all legs."""
    keys = list(arrays)
    coins = np.isfinite(signals.labels)
    for a in arrays.values():
        coins &= np.isfinite(a[signals.sample])
    labels = np.where(coins, signals.labels, np.nan)
    scores = {name: signals.score(array, labels) for name, array in arrays.items()}
    dates = np.logical_and.reduce([np.isfinite(scores[k][0]) & np.isfinite(scores[k][1]) for k in keys])
    return scores, dates, coins


def composite(splits, part):
    arrays = [s[part] for s in splits]
    if part == "A":
        assert all(a is arrays[0] for a in arrays)
        return arrays[0]
    total = np.zeros_like(arrays[0])
    for array in arrays:
        total += array
    return total / len(arrays)


def weight_fields(members, old):
    w_old = sum(abs(m["weight"]) for m in members if m["formula"] in old)
    w_new = sum(abs(m["weight"]) for m in members if m["formula"] not in old)
    return {"pool_size": len(members), "new_formulas": sum(m["formula"] not in old for m in members),
            "old_abs_weight": w_old, "new_abs_weight": w_new, "new_has_nonzero_weight": w_new > 0,
            "new_abs_weight_share": w_new / (w_old + w_new) if w_old + w_new else np.nan}


def pair_attribution(sig, arrays, info, daily):
    scores, selected, coins = common_pairs(sig, {p: arrays[p] for p in "ABC"})
    cols = {"date": sig.score_index[selected], "eligible_label_coins": coins.sum(axis=1)[selected]}
    for p in "ABC":
        cols[f"{p}_pearson_ic"] = scores[p][0][selected]
        cols[f"{p}_rank_ic"] = scores[p][1][selected]
    result = {**info, "common_days": int(selected.sum()), "common_coin_days": int(coins[selected].sum())}
    for p in arrays:
        result.update(prefixed(f"{p}_native", metric(sig.score(arrays[p]))))
    stage = sig.stage
    dates = sig.score_index
    open_grid = (dates + pd.Timedelta(days=stage.profile.signal_delay_days)
                 - pd.Timestamp(stage.profile.anchor_date)).days % stage.profile.rebalance_days == 0
    bt_end = stage.maturity - pd.Timedelta(days=1 + stage.profile.rebalance_days)
    scheduled = selected & open_grid & (dates <= bt_end)
    # Form targets on the full PIT/quality pool, regardless of future label availability.
    # Unscheduled days and out-of-period liquidation are excluded from target comparisons.
    targets = {p: {leg: table.loc[dates[scheduled]] for leg, table in
                   target_weights(sig.frame(arrays[p]), stage.profile).items()} for p in "ABC"}
    for left, right in (("A", "B"), ("B", "C")):
        tag = f"{right}_minus_{left}"
        dp = cols[f"{right}_pearson_ic"] - cols[f"{left}_pearson_ic"]
        dr = cols[f"{right}_rank_ic"] - cols[f"{left}_rank_ic"]
        cols[f"{tag}_pearson_ic"] = dp
        cols[f"{tag}_rank_ic"] = dr
        rhs = np.where(coins, arrays[right][sig.sample], np.nan)
        rho = daily_ic(arrays[left][sig.sample], rhs, rank=True)[0]
        cols[f"{tag}_signal_rank_corr"] = rho[selected]
        result.update({f"{tag}_pearson_ic": mean(dp), f"{tag}_rank_ic": mean(dr),
                       f"{tag}_signal_rank_corr": mean(rho[selected])})
        for leg in ("long_short", "directional_long"):
            a, b = (targets[p][leg].to_numpy() for p in (left, right))
            delta = np.abs(a - b)
            l1 = delta.sum(axis=1)
            changed = (delta > 1e-10).any(axis=1)
            membership_changed = (np.sign(a) != np.sign(b)).any(axis=1)
            for key, vals in (("l1", l1), ("changed", changed), ("membership_changed", membership_changed)):
                series = pd.Series(vals, index=dates[scheduled])
                cols[f"{tag}_{leg}_{key}"] = series.reindex(dates[selected]).to_numpy()
                result[f"{tag}_{leg}_{key}_mean"] = mean(vals)
    daily.append(pd.DataFrame({**info, **cols}))
    result["common_rebalance_days"] = int(scheduled.sum())
    return result


def formula_coverage(sig, selected, initial_signal, histories):
    records = []
    n = int(sig.eligible[sig.sample].sum())
    for seed, members in selected.items():
        for m in members:
            if m["formula"] in sig.old:
                continue
            events = histories["dfq", seed][1]
            rank = next(i for i, e in enumerate(events, 1) if e["formula"] == m["formula"])
            raw = sig.raw(m).to_numpy()[sig.sample]
            avail = np.isfinite(raw) & sig.eligible[sig.sample]
            a = initial_signal[sig.sample]
            x = np.where(avail, raw, np.nan)
            raw_p = daily_ic(x, a)[0]
            raw_r = daily_ic(x, a, rank=True)[0]
            normalized = np.where(sig.eligible[sig.sample], sig.panel(m)[sig.sample], np.nan)
            signed = np.sign(m["weight"]) * normalized
            records.append({"seed": seed, "first_optimization_candidate": rank,
                            "first_optimization_token": events[rank-1]["token_step"],
                            "formula": m["formula"], "current_weight": m["weight"],
                            "absolute_weight_share_in_seed": abs(m["weight"]) / sum(abs(x["weight"]) for x in members),
                            "validation_raw_valid_coin_days": int(avail.sum()), "eligible_coin_days": n,
                            "validation_raw_coin_day_coverage": float(avail.sum() / n),
                            "validation_raw_days_with_3_coins": int((avail.sum(axis=1) >= 3).sum()),
                            "validation_raw_to_A_pearson_ic": mean(raw_p), "validation_raw_to_A_rank_corr": mean(raw_r),
                            "validation_raw_to_A_corr_days": int(np.isfinite(raw_p).sum()),
                            "validation_weight_signed_to_A_rank_corr_with_fill": mean(daily_ic(signed, a, rank=True)[0])})
    return records


def compare_reference(sig, label, signals, earlier, errors):
    scored = metric(sig.score(signals))
    arm = earlier["arms"][label]["ic"]
    expected = {"pearson_ic": arm["ic_mean"], "rank_ic": arm["rank_ic_mean"], "valid_days": arm["n_dates"]}
    ref = pd.read_parquet(RUN / f"evaluation/{sig.stage.name}_{label}_values.parquet")
    pd.testing.assert_index_equal(ref.index, sig.index)
    pd.testing.assert_index_equal(ref.columns, sig.columns)
    previous = ref.to_numpy()
    np.testing.assert_array_equal(np.isnan(signals), np.isnan(previous))
    value_error = float(np.nanmax(np.abs(signals - previous)))
    errors.append({"stage": sig.stage.name, "item": label, "max_signal_error": value_error,
                   **{f"{k}_error": abs(scored[k] - v) for k, v in expected.items()}})
    assert max(v for k, v in errors[-1].items() if k.endswith("_error")) <= EPS
    return scored


def save_curve(curve, out):
    colors = {"dfq": "#176d86", "random": "#b15f28"}
    names = {"dfq": "DFQ", "random": "随机"}
    available = {font.name for font in font_manager.fontManager.ttflist}
    has_cjk = next((name for name in ("PingFang SC", "Noto Sans CJK SC", "Songti SC") if name in available), None)
    plt.rcParams["font.family"] = [has_cjk, "DejaVu Sans"] if has_cjk else ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    data = pd.DataFrame(curve)
    fig, axes = plt.subplots(2, 2, figsize=(13.3, 8.5), facecolor="#fbfaf7")
    for i, stage in enumerate(("train", "validation")):
        for j, metric_id in enumerate(("pearson_ic", "rank_ic")):
            ax = axes[i, j]
            field = f"common_{metric_id}"
            scoped = data[data.stage == stage]
            baseline = scoped.loc[scoped.strategy == "initial", field].iloc[0]
            ax.axhline(baseline, color="#657078", linewidth=1.3, label="初始池" if has_cjk else "Initial")
            for method in METHODS:
                subset = scoped[scoped.strategy == method]
                for _, seed in subset[subset.kind == "seed"].groupby("seed"):
                    ax.plot(seed.token, seed[field], color=colors[method], alpha=.29, linewidth=1)
                    chosen = seed[seed.selected]
                    ax.scatter(chosen.token, chosen[field], marker="*", s=112, color=colors[method],
                               edgecolors="white", linewidths=.7, zorder=8)
                for kind, line_style, suffix in (
                    ("ensemble", "-", "集成" if has_cjk else "ensemble"),
                    ("seed_mean", "--", "种子均值" if has_cjk else "seed mean"),
                ):
                    arm = subset[subset.kind == kind]
                    label = (names[method] if has_cjk else {"dfq": "DFQ", "random": "Random"}[method])
                    ax.plot(arm.token, arm[field], line_style, color=colors[method], lw=2,
                            label=f"{label} {suffix}")
            phase = {"train": "训练", "validation": "验证"}[stage] if has_cjk else stage.capitalize()
            ax.set_title(f"{phase} · {'Pearson IC' if j == 0 else 'RankIC'}", loc="left", fontsize=14)
            ax.set_xticks(STEPS, [f"{x:,}" for x in STEPS])
            ax.grid(axis="y", alpha=.2)
            ax.set_facecolor("#fbfaf7")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(.5, .93), frameon=False)
    fig.suptitle("同一有效样本上的 DFQ 检查点学习曲线" if has_cjk else
                 "DFQ checkpoint curves on shared evaluable samples", fontsize=20, y=.98)
    footer = ("★ 逐种子原选点（种子 41–45）   DFQ  1024 / 0 / 0 / 0 / 1024"
              "      随机  1024 / 0 / 0 / 0 / 4096     横轴为 token")
    if not has_cjk:
        footer = ("★ Original selection (seeds 41–45)   DFQ 1024 / 0 / 0 / 0 / 1024   "
                  "Random 1024 / 0 / 0 / 0 / 4096   x-axis: token")
    fig.text(.5, .02, footer, ha="center", fontsize=11)
    fig.tight_layout(rect=(.03, .055, .98, .87))
    fig.savefig(out / "learning_curves.png", dpi=168, facecolor=fig.get_facecolor())
    plt.close(fig)


def stage_trajectories(sig, histories, chosen, output, split_daily, errors):
    stage = sig.stage.name
    a = sig.standard(sig.weighted(sig.initial))
    a_scores = sig.score(a)
    splits = {}
    raw_scores = {}
    metadata = {}
    for (method, seed), (_, _, _, snapshots) in histories.items():
        for token, (n, members, train_ref, val_ref) in snapshots.items():
            k = method, seed, token
            splits[k] = sig.split(members, a)
            detail = {"stage": stage, "strategy": method, "seed": seed, "token": token,
                      "optimized_distinct": n, "selected": token == chosen[(method, seed)],
                      **weight_fields(members, sig.old)}
            scores = sig.score(splits[k]["C"])
            raw_scores[k], metadata[k] = scores, detail
            p = metric(scores)["pearson_ic"]
            if stage == "train":
                replayed_reward = sig.training_reward(members)
                detail.update(logged_training_reward_ic=train_ref, replayed_training_reward_ic=replayed_reward,
                              production_minus_training_reward_ic=p - replayed_reward)
                checked, expected = replayed_reward, train_ref
            else:
                checked, expected = p, val_ref
            errors[f"{method}_{seed}_{token}"] = abs(checked - expected)
            assert abs(checked - expected) <= EPS, (stage, k, checked, expected)
            output["attribution"].append(pair_attribution(sig, splits[k], detail, split_daily))
    ensembles = {(m, t): [splits[m, s, t] for mm, s in chosen if mm == m] for m in METHODS for t in STEPS}
    e_scores = {key: sig.score(composite(x, "C")) for key, x in ensembles.items()}
    # All stages share production eligibility, which also excludes nonfinite prices.
    for parts in splits.values():
        for p in "ABC":
            np.testing.assert_array_equal(np.isnan(parts[p]), ~sig.eligible)
    fixed_dates = np.logical_and.reduce(
        [np.isfinite(p[0]) & np.isfinite(p[1]) for p in [a_scores, *raw_scores.values(), *e_scores.values()]])
    for key, scores in raw_scores.items():
        detail = {**metadata[key], "kind": "seed", **prefixed("native", metric(scores)),
                  **prefixed("common", metric(scores, fixed_dates))}
        output["checkpoints"].append(detail)
        output["curves"].append(detail)
    for step in STEPS:
        output["curves"].append({"stage": stage, "strategy": "initial", "token": step, "kind": "baseline",
                                 **prefixed("native", metric(a_scores)), **prefixed("common", metric(a_scores, fixed_dates))})
        for method in METHODS:
            mean_metrics = {}
            for scope, mask in (("native", None), ("common", fixed_dates)):
                values = [metric(v, mask) for k, v in raw_scores.items() if k[0] == method and k[2] == step]
                mean_metrics.update(prefixed(scope, {key: float(np.mean([x[key] for x in values]))
                                                     for key in values[0]}))
            common = {"stage": stage, "strategy": method, "token": step}
            output["curves"].append({**common, "kind": "seed_mean", **mean_metrics})
            output["curves"].append({**common, "kind": "ensemble", **prefixed("native", metric(e_scores[method, step])),
                                     **prefixed("common", metric(e_scores[method, step], fixed_dates))})
            parts = {p: composite(ensembles[method, step], p) for p in PARTS}
            output["attribution"].append(pair_attribution(
                sig, parts, {**common, "seed": "ensemble", "selected": False}, split_daily))
    selected = {m: {p: composite([splits[m, s, token] for (mm, s), token in chosen.items() if mm == m], p)
                    for p in PARTS} for m in METHODS}
    return a, selected, fixed_dates


def candidate_scores(sig, histories, a, output, errors):
    base = sig.score(a)
    scores = {}
    for key, (_, events, states, _) in histories.items():
        max_error = 0.0
        data = [base]
        for event, (token, members) in zip(events, states[1:], strict=True):
            assert event["token_step"] == token
            signal = sig.standard(sig.weighted(members))
            np.testing.assert_array_equal(np.isnan(signal), ~sig.eligible)
            score = sig.score(signal)
            if sig.stage.name == "train":
                err = abs(sig.training_reward(members) - event["combination_train_pearson_ic"])
                assert err <= EPS, (key, token, err)
                max_error = max(max_error, err)
            data.append(score)
        scores[key] = data
        if sig.stage.name == "train":
            errors[f"{key[0]}_{key[1]}"] = max_error
    for seed in sorted({seed for _, seed in histories}):
        left, right = (histories[m, seed] for m in METHODS)
        nmax = min(len(left[1]), len(right[1]))
        for n in range(nmax + 1):
            d, r = (scores[m, seed][n] for m in METHODS)
            selected = np.logical_and.reduce([np.isfinite(x) for pair in (base, d, r) for x in pair])
            rec = {"stage": sig.stage.name, "seed": seed, "matched_candidate": n, "paired_endpoint": n == nmax,
                   "dfq_token": left[2][n][0], "random_token": right[2][n][0],
                   "dfq_full_optimization_count": len(left[1]), "random_full_optimization_count": len(right[1]),
                   "shared_valid_days": int(selected.sum())}
            for name, vals in (("initial", base), ("dfq", d), ("random", r)):
                rec.update(prefixed(f"{name}_native", metric(vals)))
                rec.update(prefixed(f"{name}_common", metric(vals, selected)))
            rec.update(dfq_minus_random_common_pearson_ic=mean((d[0] - r[0])[selected]),
                       dfq_minus_random_common_rank_ic=mean((d[1] - r[1])[selected]))
            output.append(rec)


def audit_book(sig, selected, out, references):
    ledger_dir = out / "ledgers"
    benchmark = evaluate_benchmark(sig.stage, ledger_dir)
    output = []
    original_summary_errors = []
    for part in "ABC":
        values = sig.frame(selected[part]).reindex(sig.stage.open.index)
        arm = evaluate_stage(values, sig.stage, ledger_dir, part, benchmark=benchmark)
        for kind in ("long_short", "long_only"):
            for scenario, book in arm[kind].items():
                rec = {"stage": sig.stage.name, "part": part, "ledger": kind, "scenario": scenario,
                       "status": book["status"]}
                if book["full"]:
                    rec.update(book["full"])
                extra = arm["long_excess"][scenario]
                if kind == "long_only" and extra is not None:
                    rec.update(extra, benchmark_total_return=benchmark["metrics"][scenario]["full"]["total_return"])
                output.append(rec)
                if part in ("A", "C"):
                    ref_arm = "initial" if part == "A" else "dfq"
                    expected = references["arms"][ref_arm][kind][scenario]["full"]
                    assert (book["full"] is None) == (expected is None)
                    if expected:
                        for k, v in expected.items():
                            if v is None:
                                assert book["full"][k] is None
                            elif isinstance(v, (float, int)):
                                original_summary_errors.append(abs(book["full"][k] - v))
                    previous_date_returns = pd.read_csv(RUN / f"evaluation/ledgers/{sig.stage.name}_{ref_arm}_{kind}_{scenario}.csv")
                    new_date_returns = pd.read_csv(ledger_dir / f"{sig.stage.name}_{part}_{kind}_{scenario}.csv")
                    pd.testing.assert_frame_equal(previous_date_returns, new_date_returns, atol=EPS, rtol=0)
    for scenario, account in benchmark["metrics"].items():
        original = pd.read_csv(RUN / f"evaluation/ledgers/{sig.stage.name}_benchmark_{scenario}.csv")
        replay = pd.read_csv(ledger_dir / f"{sig.stage.name}_benchmark_{scenario}.csv")
        pd.testing.assert_frame_equal(original, replay, atol=EPS, rtol=0)
        output.append({"stage": sig.stage.name, "part": "benchmark", "ledger": "long_only",
                       "scenario": scenario, "status": account["status"], **(account["full"] or {})})
    max_error = max(original_summary_errors, default=0)
    assert max_error <= EPS
    return output, max_error


def main(out):
    out = out.resolve()
    if out == RUN or RUN in out.parents:
        raise ValueError("output cannot be inside the frozen run")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output must be empty")
    (out / "ledgers").mkdir()
    before = history_fingerprint()
    _, frozen, config = run_files(RUN)
    source = RUN / "market_snapshot.h5"
    assert before[source.name] == read(RUN / "market_snapshot.json")["sha256"]
    reference = read(RUN / "evaluation/metrics.json")["stages"]
    grammar = make_grammar(config)
    initial = read(RUN / "initial_pool.json")["members"]
    arms = {(a["strategy"], a["seed"]): a for a in frozen["arms"]}
    histories = {key: reconstruct(arm, initial, grammar) for key, arm in arms.items()}
    chosen = {key: a["selected_checkpoint"]["step"] for key, a in arms.items()}
    selected_members = {key: h[3][chosen[key]][1] for key, h in histories.items()}
    for method in METHODS:
        assert [pool for (name, _), pool in selected_members.items() if name == method] == frozen["ensembles"][method]
    tree = ast.parse((RUN / "export/crypto_dfq_frozen.py").read_text())
    exported, = (ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "ENSEMBLES")
    assert exported == frozen["ensembles"]["dfq"]
    assert read(RUN / "export/formulas.json") == frozen["ensembles"]
    output = {k: [] for k in ("checkpoints", "curves", "attribution", "candidate_budget", "frozen_reproduction",
                             "formula_attribution", "accounts", "candidate_events", "original_common_daily",
                             "initial_weights")}
    output["candidate_events"] = event_counts(histories)
    for key, h in histories.items():
        for token, (_, members, _, _) in h[3].items():
            by_formula = {m["formula"]: m["weight"] for m in members}
            for m in initial:
                output["initial_weights"].append({"strategy": key[0], "seed": key[1], "token": token,
                                                   "selected": chosen[key] == token, "formula": m["formula"],
                                                   "initial_weight": m["weight"],
                                                   "current_weight": by_formula.get(m["formula"], 0.0)})
    errors = {"checkpoints": {}, "event_training_pearson": {}, "frozen": [],
              "account_max_error": {}, "pre_normalization_additivity": {}}
    split_daily = []
    for stage_name in ("train", "validation", "test"):
        # Q4 is restricted to the pre-existing frozen arms and the selected DFQ fixed-weight split.
        stage = Stage(source, config, stage_name)
        fingerprints = stage.fingerprints(accounts=stage_name != "train")
        assert all(reference[stage_name]["fingerprints"][k] == v for k, v in fingerprints.items())
        sig = Signals(stage, grammar, initial)
        print(f"{stage_name}: verified source, scoring", flush=True)
        if stage_name == "test":
            a = sig.standard(sig.weighted(initial))
            dfq_pools = [sig.split(m, a) for m in frozen["ensembles"]["dfq"]]
            random_pools = [{"C": sig.standard(sig.weighted(m))} for m in frozen["ensembles"]["random"]]
            selected = {"dfq": {p: composite(dfq_pools, p) for p in "ABC"},
                        "random": {"C": composite(random_pools, "C")}}
        else:
            errors["checkpoints"][stage_name] = {}
            a, selected, _ = stage_trajectories(sig, histories, chosen, output, split_daily,
                                                errors["checkpoints"][stage_name])
            candidate_scores(sig, histories, a, output["candidate_budget"], errors["event_training_pearson"])
        original = {"initial": a, **{k: v["C"] for k, v in selected.items()}}
        common, selected_days, coins = common_pairs(sig, original)
        for label, signal in original.items():
            native = compare_reference(sig, label, signal, reference[stage_name], errors["frozen"])
            output["frozen_reproduction"].append({"stage": stage_name, "strategy": label,
                                                   **prefixed("native", native),
                                                   **prefixed("common", metric(common[label], selected_days)),
                                                   "common_coin_days": int(coins[selected_days].sum())})
            for date, p, r, n, match in zip(sig.score_index, *common[label], coins.sum(axis=1), selected_days, strict=True):
                output["original_common_daily"].append({"stage": stage_name, "strategy": label, "date": date,
                                                         "pearson_ic": p, "rank_ic": r, "common_coin_count": n,
                                                         "joint_evaluable_date": match})
        audited = METHODS if stage_name != "test" else ("dfq",)
        for method in audited:
            detail = {"stage": stage_name, "strategy": method, "seed": "selected_ensemble",
                      "token": "mixed", "selected": True}
            output["attribution"].append(pair_attribution(sig, selected[method], detail, split_daily))
        if stage_name == "validation":
            output["formula_attribution"] = formula_coverage(
                sig, {seed: members for (method, seed), members in selected_members.items() if method == "dfq"}, a, histories)
            assert len(output["formula_attribution"]) == 16
        for key, rows in output.items():
            if rows:
                pd.DataFrame(rows).to_csv(out / f"{key}.csv", index=False, na_rep="NA")
        if stage_name != "train":
            print(f"{stage_name}: replaying A/B/C ledgers and benchmark", flush=True)
            rows, err = audit_book(sig, selected["dfq"], out, reference[stage_name])
            output["accounts"].extend(rows)
            errors["account_max_error"][stage_name] = err
        errors["pre_normalization_additivity"][stage_name] = sig.max_raw_split_error
        del sig, stage, original, selected
    for key, rows in output.items():
        pd.DataFrame(rows).to_csv(out / f"{key}.csv", index=False, na_rep="NA")
    pd.concat(split_daily, ignore_index=True).to_csv(out / "paired_daily.csv", index=False, na_rep="NA")
    save_curve(output["curves"], out)
    assert before == history_fingerprint()
    receipt = {"source_run": str(RUN), "unchanged_source_file_count": len(before),
               "source_fingerprint_sha256": hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
               "reconstructed_checkpoints": 50, "reconstructed_optimized_events": 501,
               "new_ppo_training": 0, "new_random_search": 0, "new_fits": 0,
               "latest_market_date": config["stages"]["test"][1], "compared_portfolios": "validation and test A/B/C plus equal weight",
               "max_absolute_errors": errors}
    (out / "verification.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(f"verified and saved {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
