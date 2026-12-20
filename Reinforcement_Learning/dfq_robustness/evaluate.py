"""Freeze nested selections, replay the next quarter and emit paired ledgers."""
from concurrent.futures import ProcessPoolExecutor
import fcntl
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.pool import daily_ic, normalize
from . import alpha
from .common import ARMS, FOLDS, START, Account, compare_frames, config, grammar, joint_intervals, label_days, prefix, stage, values
from .selection import Inner, candidates, combine, max_test, order

ROLLING = {"P2-A": ("dfq_P2", "A"), "P2-P1": ("dfq_P2", "dfq_P1"),
           "R2-R1": ("random_P2", "random_P1"), "P2-R2": ("dfq_P2", "random_P2")}
INDEPENDENT = {"PPO F-A": ("dfq_F", "A"), "PPO F-B": ("dfq_F", "dfq_P0"),
               "random F-A": ("random_F", "A"), "PPO F-random F": ("dfq_F", "random_F")}


def basis(market, generated):
    raw = [values(market, member) for member in generated["base"]]
    eligible = market.eligible.to_numpy()
    base = sum(member["weight"] * normalize(panel.to_numpy(), eligible, fill=True)
               for member, panel in zip(generated["base"], raw, strict=True))
    return raw, pd.DataFrame(base, index=market.open.index, columns=market.open.columns)


def raw_panels(market, bank):
    return {key: values(market, candidate.member) for key, candidate in bank.items()}


def score(panels, eligible, *, fill=False):
    result = {}
    for key, panel in panels.items():
        z = normalize(panel.to_numpy(), eligible.to_numpy(), fill=fill)
        result[key] = pd.DataFrame(z, index=eligible.index, columns=eligible.columns)
    return result


def average(panels):
    return sum(panels) / len(panels)


def select(market, generated, inner_start, outer_start, *, min_positive_months=2):
    anchors, base = basis(market, generated)
    inner = Inner(market, inner_start, outer_start, base)
    groups = {(b["arm"], b["seed"]): candidates(b) for b in generated["banks"]}
    magnitude = .1 * np.mean([abs(m["weight"]) for m in generated["base"]])
    rolling, independent, residual_quality, lineage, overlaps, risk = [], [], [], [], [], []
    rolling_keys = {}
    for (arm, seed), group in groups.items():
        for c in group:
            raw = values(market, c.member).loc[inner.mature].to_numpy()
            z = normalize(raw, inner.eligible, fill=True)
            joined = base.loc[inner.mature].to_numpy() + magnitude * c.sign * z
            ic, levels, coverage = inner.ic(raw, base.loc[inner.mature].to_numpy(), joined)
            row = inner.record("rolling", c, ic, levels, coverage)
            rolling.append(row)
            rolling_keys[arm, seed, c.key] = row
    rolling_gate = max_test(rolling, inner.segments)
    single, selected = {}, {}
    normalized = {}
    for group_id, group in groups.items():
        single[group_id] = sorted(group, key=lambda c: (
            -c.sign * c.member["single_train_pearson_ic"], *order(c)))[:10]
        rows = {c.key: rolling_keys[*group_id, c.key] for c in group}
        passed = [c for c in group if rows[c.key].get("max_t_pass")
                  and sum(x > 0 for x in rows[c.key]["ic"]) >= min_positive_months
                  and min(rows[c.key]["ic"]) > -.005]
        passed.sort(key=lambda c: alpha.rank_key(c, rows[c.key]))
        final = []
        for c in passed[:20]:
            row = rows[c.key]
            if c.key not in normalized:
                normalized.update(score({c.key: values(market, c.member)}, market.eligible, fill=True))
            panel = combine(base, [c], normalized, market.eligible, magnitude)
            try:
                book = inner.books(panel)
            except RuntimeError as exc:
                row["account_error"] = str(exc)
                continue
            row["net_increment"] = inner.net(book)
            row["turnover_increment"] = float((book.turnover - inner.base_books.turnover).mean())
            levels = np.array(row["ic"])
            row["score"] = (levels.mean() - .5 * levels.std(ddof=1)) / .01 - (
                .1 * max(0., row["turnover_increment"]) / .01 + .05 * row["tokens"] / 20)
            if row["net_increment"] > 0 and row["score"] > 0:
                final.append(c)
        final.sort(key=lambda c: (-rows[c.key]["score"], *order(c)))
        final = final[:10]
        if final:
            panel = combine(base, final, normalized, market.eligible, magnitude)
            if inner.net(inner.books(panel)) <= 0:
                final = []
        selected[group_id] = final
    generation = label_days(market, START, inner_start - pd.Timedelta(days=1))
    window = market.open.index[market.open.index >= START]
    anchors = [panel.loc[window] for panel in anchors]
    eligible = market.eligible.loc[window]
    qualified, records = {arm: [] for arm in ARMS}, {}
    for arm in ARMS:
        seen = {}
        for (generator, _), group in groups.items():
            if generator == arm:
                for c in group:
                    seen.setdefault(c.key, []).append(c)
        for key, duplicates in seen.items():
            c = duplicates[0]
            conflict = len({item.sign for item in duplicates}) != 1
            row = {"arm": arm, "ast_sha256": key, "seeds": [item.seed for item in duplicates],
                   "conflicting_direction": conflict, "formula": c.member["formula"]}
            lineage.append(row)
            if conflict:
                continue
            panel, quality = alpha.residual(values(market, c.member).loc[window] * c.sign, anchors, eligible)
            daily_quality = pd.DataFrame(quality, columns=["date", "coins", "status", "rank", "retained", "max_corr"])
            for status, entries in daily_quality.groupby("status"):
                residual_quality.append({"arm": arm, "ast": key, "direction": c.sign, "status": status,
                                         "days": len(entries), "min_coins": entries.coins.min(),
                                         "min_rank": entries["rank"].min(), "min_retained": entries.retained.min(),
                                         "max_corr": entries.max_corr.max()})
            gen_ic, gen_n = daily_ic(panel.loc[generation].to_numpy(), market.labels.loc[generation].to_numpy())
            row["training_ic_days"] = int(((gen_n >= 8) & np.isfinite(gen_ic)).sum())
            if row["training_ic_days"] < 40:
                continue
            ic, levels, coverage = inner.ic(panel.loc[inner.mature].to_numpy())
            record = inner.record("independent", c, ic, levels, coverage)
            records[arm, key] = record
            independent.append(record)
            qualified[arm].append(c)
    independent_gate = max_test(independent, inner.segments)
    alpha_groups = {}
    account_days = inner.accounts[0].days.append([a.days for a in inner.accounts[1:]])
    base_targets = pd.concat([a.targets(base) for a in inner.accounts])
    for arm in ARMS:
        passed = [c for c in qualified[arm] if records[arm, c.key].get("max_t_pass")
                  and sum(x > 0 for x in records[arm, c.key]["ic"]) >= min_positive_months]
        passed.sort(key=lambda c: alpha.rank_key(c, records[arm, c.key]))
        ranked, targets = [], {}
        resid = {c.key: alpha.residual(values(market, c.member).loc[window] * c.sign, anchors, eligible)[0]
                 for c in passed[:40]}
        for c in passed[:40]:
            panel = resid[c.key]
            try:
                book = inner.books_for_targets([alpha.blend(a, base, panel, .1) for a in inner.accounts])
            except RuntimeError as exc:
                records[arm, c.key]["account_error"] = str(exc)
                continue
            net = inner.net(book)
            records[arm, c.key]["net_increment"] = net
            if net > 0:
                ranked.append(c)
                targets[c.key] = pd.concat([a.targets(panel) for a in inner.accounts]).loc[account_days]
        variants = {"D": ranked[:10]}
        for name, cap, corr in (("E", 10, .5), ("cap20", 20, .5), ("cap30", 30, .5), ("corr70", 10, .7)):
            checks = []
            variants[name] = alpha.distinct(ranked, {k: p.loc[inner.mature] for k, p in resid.items()},
                                            targets, base_targets, cap=cap, limit=corr, records=checks)
            overlaps.extend({"arm": arm, "variant": name, **rec} for rec in checks)
        budgets = {}
        for name, members in variants.items():
            if name == "D":
                continue
            panel = alpha.aggregate(members, resid, anchors, eligible)
            book = inner.books(panel)
            for share in ((.1, .2, .3) if name == "E" else (.2,)):
                coefficient, a_vol, r_vol, count = alpha.budget(inner.base_books, book, share)
                budgets[name, share] = coefficient
                risk.append({"arm": arm, "variant": name, "budget": share, "coefficient": coefficient,
                             "base_sd_bp": a_vol, "alpha_sd_bp": r_vol, "days": count, "members": len(members)})
        alpha_groups[arm] = (variants, budgets)
    return (groups, single, selected, alpha_groups, magnitude, rolling, independent, lineage,
            overlaps, risk, residual_quality, {"rolling": rolling_gate, "independent": independent_gate})


def construct(market, generated, spec, start, end):
    groups, single, selected, alpha_groups, magnitude = spec
    anchors, base = basis(market, generated)
    package = {c.key: c for subset in (single, selected) for group in subset.values() for c in group}
    package.update({c.key: c for variants, _ in alpha_groups.values()
                    for group in variants.values() for c in group})
    raw = raw_panels(market, package)
    normalized = score(raw, market.eligible, fill=True)
    account = Account(market, start, end)
    panels = {"A": base}
    target = {"A": account.targets(base)}
    alpha_info = {}
    for arm in ARMS:
        by_seed = [key for key in groups if key[0] == arm]
        terminal = [bank.get("terminal", [*generated["base"], *bank["members"]])
                    for bank in generated["banks"] if bank["arm"] == arm]
        panels[f"{arm}_P0"] = market.values(terminal, grammar())
        for name, lookup in (("P1", single), ("P2", selected)):
            panels[f"{arm}_{name}"] = average([
                combine(base, lookup[key], normalized, market.eligible, magnitude) for key in by_seed])
        variants, budgets = alpha_groups[arm]
        chosen = {c.key: c for members in variants.values() for c in members}
        raw_signed = {key: raw[key] * c.sign for key, c in chosen.items()}
        raw_signed = score(raw_signed, market.eligible)
        residuals = {key: alpha.residual(raw[key] * c.sign, anchors, market.eligible)[0]
                     for key, c in chosen.items()}
        combined = {name: alpha.aggregate(members, residuals, anchors, market.eligible)
                    for name, members in variants.items()}
        raw_combo = alpha.aggregate(variants["D"], raw_signed, anchors, market.eligible, project=False)
        for name, signal, coefficient in [
                ("C", raw_combo, .1), ("D", combined["D"], .1), ("E", combined["E"], .1),
                ("F", combined["E"], budgets["E", .2]),
                ("cap20", combined["cap20"], budgets["cap20", .2]),
                ("cap30", combined["cap30"], budgets["cap30", .2]),
                ("corr70", combined["corr70"], budgets["corr70", .2]),
                ("risk10", combined["E"], budgets["E", .1]), ("risk30", combined["E"], budgets["E", .3])]:
            target[f"{arm}_{name}"] = alpha.blend(account, base, signal, coefficient)
            alpha_info[f"{arm}_{name}"] = (signal, coefficient)
        for key in by_seed:
            seed_panel = combine(base, selected[key], normalized, market.eligible, magnitude)
            panels[f"{arm}_P2_{key[1]}"] = seed_panel
    target.update({name: account.targets(panel) for name, panel in panels.items()})
    return account, panels, target, alpha_info


def restore(generated, frozen):
    groups = {(bank["arm"], bank["seed"]): candidates(bank) for bank in generated["banks"]}
    single, selected, independent = {}, {}, {}
    for (arm, seed), group in groups.items():
        table = {c.key: c for c in group}
        single[arm, seed] = [table[k] for k in frozen["single"][f"{arm}_{seed}"]]
        selected[arm, seed] = [table[k] for k in frozen["rolling"][f"{arm}_{seed}"]]
    for arm in ARMS:
        table = {}
        for (strategy, _), group in groups.items():
            if strategy == arm:
                for candidate in group:
                    table.setdefault(candidate.key, candidate)
        variants = {key: [table[k] for k in members]
                    for key, members in frozen["independent"][arm].items()}
        budgets = {}
        for key, coefficient in frozen["risk"][arm].items():
            variant, amount = key.rsplit("_", 1)
            budgets[variant, float(amount)] = coefficient
        independent[arm] = variants, budgets
    return groups, single, selected, independent, frozen["magnitude"]


def evaluate_fold(out, fold):
    name, inner_start, start, end = fold
    path = out / name
    gen = path / "generated.json"
    runner.verify_artifact(path, gen.name, runner.load(path / "generation_receipt.json")["sha256"])
    generated = runner.load(gen)
    assert pd.Timestamp(generated["cutoff"]) < inner_start
    for bank in generated["banks"]:
        cp = bank["checkpoint"]
        runner.verify_artifact(path, cp["pool"], cp["pool_sha256"])
    if (path / "evaluation_access.json").exists() and (path / "residual_quality.parquet").exists():
        receipt = runner.load(path / "evaluation_access.json")
        runner.verify_artifact(path, "frozen.json", receipt["frozen_sha256"])
        frozen = runner.load(path / "frozen.json")
        assert frozen["generation_sha256"] == runner.digest(gen)
        return replay_outer(path, generated, restore(generated, frozen), start, end,
                            receipt["frozen_sha256"])
    market = stage(START, start - pd.Timedelta(days=1))
    spec = select(market, generated, inner_start, start)
    groups, single, selected, alpha_groups, magnitude, rolling, independent, lineage, overlaps, risk, quality, gates = spec
    serial = {"generation_sha256": runner.digest(gen), "screening": gates,
              "single": {f"{a}_{s}": [c.key for c in v] for (a, s), v in single.items()},
              "rolling": {f"{a}_{s}": [c.key for c in v] for (a, s), v in selected.items()},
              "independent": {arm: {k: [c.key for c in v] for k, v in variants.items()}
                              for arm, (variants, _) in alpha_groups.items()},
              "risk": {arm: {f"{k}_{s}": value for (k, s), value in budgets.items()}
                       for arm, (_, budgets) in alpha_groups.items()},
              "magnitude": magnitude}
    runner.dump(path / "frozen.json", serial)
    frozen_hash = runner.digest(path / "frozen.json")
    pd.DataFrame([dict(row, series=row["series"].tolist()) for row in rolling + independent]).to_parquet(
        path / "inner_scores.parquet")
    pd.DataFrame(lineage).to_csv(path / "candidate_lineage.csv", index=False)
    pd.DataFrame(overlaps).to_csv(path / "pairwise_overlap.csv", index=False)
    pd.DataFrame(risk).to_csv(path / "risk_budget.csv", index=False)
    pd.DataFrame(quality).to_parquet(path / "residual_quality.parquet", index=False)
    runner.dump(path / "evaluation_access.json", {"frozen_sha256": frozen_hash, "first": start, "end": end})
    return replay_outer(path, generated, spec[:5], start, end, frozen_hash)


def replay_outer(path, generated, spec, start, end, frozen_hash):
    outer = stage(START, end)
    account, panels, targets, alpha_info = construct(outer, generated, spec, start, end)
    # Independently reconstruct an earlier prefix including the final evaluation month's entry.
    cutoff = end - pd.Timedelta(days=21)
    cut_market = prefix(outer, cutoff)
    cut_account, cut_panels, cut_targets, cut_alpha = construct(cut_market, generated, spec, start, cutoff)
    checks = {arm: compare_frames(panel, cut_panels[arm]) for arm, panel in panels.items()}
    checks.update({arm + "_residual": compare_frames(panel, cut_alpha[arm][0])
                   for arm, (panel, _) in alpha_info.items()})
    for arm, target in targets.items():
        common = cut_account.days.intersection(account.days)
        assert compare_frames(target, cut_targets[arm].loc[common]) <= 1e-10
    assert frozen_hash == runner.digest(path / "frozen.json")
    raw_anchors, _ = basis(outer, generated)
    realized = {}
    for arm, (panel, coefficient) in alpha_info.items():
        independent = account.targets(panel)
        mixed = targets[arm]
        finite = independent.abs().sum(axis=1).gt(0)
        if not finite.any():
            pd.testing.assert_frame_equal(mixed, targets["A"])
        exposures = {}
        for member, raw_anchor in zip(generated["base"], raw_anchors, strict=True):
            raw_anchor = raw_anchor.loc[mixed.index]
            z = normalize(raw_anchor.to_numpy(), outer.eligible.loc[mixed.index].to_numpy(), fill=True)
            z = np.nan_to_num(z)
            exposures[member["name"]] = float(np.mean(np.abs(np.sum(mixed.to_numpy() * z, axis=1))))
        realized[arm] = {"coefficient": coefficient, "active_alpha_targets": int(finite.sum()),
                         "gross_after_netting": float(mixed.abs().sum(axis=1).mean()),
                         "mean_abs_anchor_exposure": exposures}
    books = {}
    for key, target in targets.items():
        equivalent = next((prior for prior in books if target.equals(targets[prior])), None)
        books[key] = books[equivalent] if equivalent else account.run(target)
    date = label_days(outer, start, end)
    labels = outer.labels.loc[date].to_numpy()
    ic = {}
    for key, panel in {**panels, **{k + "_residual": p for k, (p, _) in alpha_info.items()}}.items():
        ic[key] = daily_ic(panel.loc[date].to_numpy(), labels)[0]
        ic[key + "_rank"] = daily_ic(panel.loc[date].to_numpy(), labels, rank=True)[0]
    pd.DataFrame(ic, index=date).to_parquet(path / "daily_ic.parquet")
    pd.concat(books, names=["arm", "date"]).to_parquet(path / "ledgers.parquet")
    pd.concat(targets, names=["arm", "date"]).to_parquet(path / "targets.parquet")
    runner.dump(path / "realized_risk.json", realized)
    runner.dump(path / "checks.json", {"prefix_cutoff": cutoff, "max_abs_score_differences": checks,
                                       "target_checks": len(targets), "mature_dates": len(date),
                                       "accounts": len(books), "frozen_sha256": frozen_hash})
    return path.name


def evaluate_once(out, fold):
    path = out / fold[0]
    with (path / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return f"{fold[0]} in progress"
        if (path / "checks.json").is_file():
            return f"{fold[0]} already complete"
        return evaluate_fold(out, fold)


def summarize(out):
    books = {name: pd.read_parquet(out / name / "ledgers.parquet") for name, *_ in FOLDS}
    contrasts = {}
    for label, pairs in (("rolling", ROLLING), ("independent", INDEPENDENT)):
        frames = {fold: pd.DataFrame({k: book.loc[a].net_bp - book.loc[b].net_bp
                                     for k, (a, b) in pairs.items()}) for fold, book in books.items()}
        quarterly = pd.DataFrame({fold: frame.mean() for fold, frame in frames.items()}).T
        contrasts[label] = {
            "intervals": {str(block): joint_intervals(list(frames.values()), block) for block in (5, 10, 20)},
            "quarterly": quarterly.to_dict(), "equal_fold_mean": quarterly.mean().to_dict(),
            "without_best_fold": {col: pd.concat([f[col] for k, f in frames.items()
                                                  if k != quarterly[col].idxmax()]).mean() for col in quarterly},
        }
    runner.dump(out / "contrasts.json", contrasts)
    pd.concat(books, names=["fold", "arm", "date"]).to_parquet(out / "fold_ledgers.parquet")
    summaries = []
    for fold, book in books.items():
        daily = pd.read_parquet(out / fold / "daily_ic.parquet")
        targets = pd.read_parquet(out / fold / "targets.parquet")
        for arm, ledger in book.groupby(level="arm"):
            rets = ledger.net_bp / 1e4
            nav = (1 + rets).cumprod()
            column = arm if arm in daily else arm + "_residual"
            shared = daily[[column]].join(daily["A"].rename("base")).dropna()
            has_scores = not shared.empty
            summaries.append({"fold": fold, "arm": arm, **ledger.mean().to_dict(),
                              "max_drawdown": (nav / nav.cummax().clip(lower=1) - 1).min(),
                              "sharpe": np.sqrt(365) * rets.mean() / rets.std() if rets.std() else None,
                              "total_return": nav.iloc[-1] - 1,
                              "paired_ic_days": len(shared),
                              "pearson_on_shared_days": shared[column].mean() if has_scores else None,
                              "base_ic_on_shared_days": shared["base"].mean() if has_scores else None,
                              "rank_ic_on_shared_days": daily.loc[shared.index, column + "_rank"].mean()
                              if has_scores else None,
                              "mean_gross_exposure": targets.loc[arm].abs().sum(axis=1).mean()})
    pd.DataFrame(summaries).to_csv(out / "fold_metrics.csv", index=False)


def main(out, workers, selected_folds):
    with (out / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (out / "evaluation_design.json").exists():
            runner.dump(out / "evaluation_design.json", {"folds": FOLDS, "config": config(),
                        "primary_contrasts": {"rolling": ROLLING, "independent": INDEPENDENT},
                        "code": {p.name: runner.digest(p) for p in Path(__file__).parent.glob("*.py")}})
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate_once, out, fold) for fold in FOLDS
                if fold[0] in selected_folds and not (out / fold[0] / "checks.json").exists()]
        for job in jobs:
            print("Evaluated", job.result(), flush=True)
    if all((out / name / "checks.json").is_file() for name, *_ in FOLDS):
        with (out / ".evaluation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            summarize(out)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--fold", action="append", choices=[row[0] for row in FOLDS])
    args = cli.parse_args()
    main(args.out.resolve(), args.workers, args.fold or [row[0] for row in FOLDS])
