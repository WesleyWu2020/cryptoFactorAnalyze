"""Train the 2024 bank, select on 2025, and evaluate new combinations in 2026."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.pool import daily_ic, normalize
from . import alpha, dynamic, evaluate
from .common import (ARMS, BASE, START, Account, compare_frames, config, grammar, joint_intervals,
                     label_days, prefix, stage, verify_inputs)
from .generate import generate

VALIDATION = pd.Timestamp("2025-01-01")
TEST = pd.Timestamp("2026-01-01")
END = pd.Timestamp("2026-12-12")
PERIODS = {"train": (START, VALIDATION - pd.Timedelta(days=1)),
           "validation": (VALIDATION, TEST - pd.Timedelta(days=1)), "test": (TEST, END)}
MIN_POSITIVE_MONTHS = 8
PAIRS = {
    "dynamic_C - initial": ("dynamic_C", "initial"),
    "ppo_screened - initial": ("dfq_screened", "initial"),
    "ppo_screened - random_screened": ("dfq_screened", "random_screened"),
    "ppo_independent - initial": ("dfq_independent", "initial"),
    "random_independent - initial": ("random_independent", "initial"),
    "ppo_all - dynamic_C": ("dfq_all", "dynamic_C"),
    "ppo_all - ppo_previous": ("dfq_all", "dfq_previous"),
    "ppo_all - random_all": ("dfq_all", "random_all"),
}


def run_training(out):
    source = verify_inputs()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "generation_design.json"
    cfg = config()
    if path.exists():
        prior = runner.load(path)
        assert prior["inputs"] == source and prior["config"] == cfg
    else:
        runner.dump(path, {"inputs": source, "config": cfg, "generation": PERIODS["train"],
                          "code": {**runner.code_fingerprints(), **runner.mining_code_fingerprints()}})
    name = generate(out, ("training", VALIDATION, None, None))
    runner.dump(out / name / "generation_receipt.json", {"sha256": runner.digest(out / name / "generated.json")})


def load_generation(out):
    path = out / "training"
    verified = runner.load(path / "generation_receipt.json")["sha256"]
    runner.verify_artifact(path, "generated.json", verified)
    bank = runner.load(path / "generated.json")
    assert bank["cutoff"] == str(PERIODS["train"][1].date())
    for arm in bank["banks"]:
        cp = arm["checkpoint"]
        runner.verify_artifact(path, cp["pool"], cp["pool_sha256"])
    return bank, verified


def validate(out):
    bank, digest = load_generation(out)
    path = out / "validation"
    path.mkdir(exist_ok=True)
    runner.dump(path / "design.json", {
        "training_sha256": digest, "calendar": PERIODS, "positive_months": MIN_POSITIVE_MONTHS,
        "max_test_draws": 10000, "selection_calendar": "12 independent settlement months",
        "risk_budget": .2, "minimum_net_candidate": 0,
        "combined": "dynamic C with matched coefficient scale; exclude residual-pool ASTs from raw sleeve; "
                    "blend target holdings at the frozen risk coefficient",
        "contrasts": PAIRS, "source_sha256": runner.digest(Path(__file__)),
    })
    market = stage(START, PERIODS["validation"][1])
    spec = evaluate.select(market, bank, VALIDATION, TEST, min_positive_months=MIN_POSITIVE_MONTHS)
    groups, single, selected, independent, magnitude, rolling, residual, lineage, overlaps, risk, quality, gates = spec
    frozen = {"generation_sha256": digest, "screening": gates, "magnitude": magnitude,
              "single": {f"{a}_{s}": [c.key for c in cs] for (a, s), cs in single.items()},
              "rolling": {f"{a}_{s}": [c.key for c in cs] for (a, s), cs in selected.items()},
              "independent": {arm: {k: [c.key for c in cs] for k, cs in variants.items()}
                              for arm, (variants, _) in independent.items()},
              "risk": {arm: {f"{k}_{b}": v for (k, b), v in fees.items()}
                       for arm, (_, fees) in independent.items()},
              "budget_fit_through": PERIODS["validation"][1]}
    runner.dump(path / "frozen.json", frozen)
    pd.DataFrame([dict(row, series=row["series"].tolist()) for row in rolling + residual]).to_parquet(
        path / "inner_scores.parquet", index=False)
    pd.DataFrame(lineage).to_csv(path / "candidate_lineage.csv", index=False)
    pd.DataFrame(overlaps).to_csv(path / "pairwise_overlap.csv", index=False)
    pd.DataFrame(risk).to_csv(path / "risk_budget.csv", index=False)
    pd.DataFrame(quality).to_parquet(path / "residual_quality.parquet", index=False)
    _, restored_single, restored, restored_independent, _ = evaluate.restore(bank, frozen)
    assert (restored_single, restored, restored_independent) == (single, selected, independent)
    runner.dump(path / "freeze_receipt.json", {"validation_sha256": runner.digest(path / "frozen.json"),
                                              "design_sha256": runner.digest(path / "design.json")})
    print("Frozen validation selection", gates, flush=True)


def annual_holdings(market, account, bank, frozen, base, dyn, dyn_weights):
    groups, _, selected, independent, magnitude = evaluate.restore(bank, frozen)
    anchors, _ = evaluate.basis(market, bank)
    eligible = market.eligible
    panels = {"dynamic_B": dyn["B"], "dynamic_C": dyn["C"]}
    targets = {k: account.targets(v) for k, v in panels.items()}
    sleeve_info = {}
    package = {c.key: c for cs in selected.values() for c in cs}
    package.update({c.key: c for variants, _ in independent.values() for c in variants["E"]})
    raw = evaluate.raw_panels(market, package)
    z = evaluate.score(raw, eligible, fill=True)
    # Put the capped dynamic weights back in the frozen training absolute-weight units.
    columns = [m["name"] for m in bank["base"]]
    schedule = dyn_weights.pivot(index="month", columns="factor", values="weight_C").reindex(columns=columns)
    initial = pd.DataFrame([[m["weight"] for m in bank["base"]]], index=[base.index[0]], columns=columns)
    cap_weights = schedule * sum(abs(m["weight"]) for m in bank["base"])
    by_day = pd.concat([initial, cap_weights]).reindex(base.index, method="ffill")
    z_anchors = [normalize(a.to_numpy(), eligible.to_numpy(), fill=True) for a in anchors]
    dynamic_raw = pd.DataFrame(sum(a * by_day.iloc[:, j].to_numpy()[:, None]
                                   for j, a in enumerate(z_anchors)), index=base.index, columns=base.columns)
    for arm in ARMS:
        keys = [k for k in groups if k[0] == arm]
        roll = [selected[k] for k in keys]
        screened = evaluate.average([evaluate.combine(base, cs, z, eligible, magnitude) for cs in roll])
        panels[f"{arm}_screened"] = screened
        targets[f"{arm}_screened"] = account.targets(screened)
        variants, budgets = independent[arm]
        combined_members = variants["E"]
        unique = {c.key for c in combined_members}
        residuals = {c.key: alpha.residual(raw[c.key] * c.sign, anchors, eligible)[0] for c in combined_members}
        sleeve = alpha.aggregate(combined_members, residuals, anchors, eligible)
        risk = budgets["E", .2]
        targets[f"{arm}_independent"] = alpha.blend(account, base, sleeve, risk)
        main_candidates = [[c for c in cs if c.key not in unique] for cs in roll]
        if any(main_candidates):
            head = evaluate.average([evaluate.combine(dynamic_raw, cs, z, eligible, magnitude)
                                     for cs in main_candidates])
            active_base = dyn["C"].abs().sum(axis=1).gt(0)
            head.loc[~active_base] = dyn["C"].loc[~active_base]
        else:
            head = dyn["C"]
        targets[f"{arm}_all"] = alpha.blend(account, head, sleeve, risk)
        panels[f"{arm}_joint_main_score"] = head
        panels[f"{arm}_residual_score"] = sleeve
        residual_targets = account.targets(sleeve)
        initial_targets = account.targets(base)
        raw_active = residual_targets.abs().sum(axis=1).gt(0) & initial_targets.abs().sum(axis=1).gt(0)
        sleeve_info[arm] = {
            "screened_seed_entries": sum(map(len, roll)), "independent_members": len(combined_members),
            "entries_deduplicated_in_joint_main": sum(map(len, roll)) - sum(map(len, main_candidates)),
            "risk_coefficient": risk, "residual_active_grid_days": int(raw_active.sum()),
            "joint_changed_grid_days_from_dynamic": int(
                targets[f"{arm}_all"].sub(targets["dynamic_C"]).abs().max(axis=1).gt(1e-12).sum()),
            "screened_changed_grid_days_from_initial": int(
                targets[f"{arm}_screened"].sub(initial_targets).abs().max(axis=1).gt(1e-12).sum()),
        }
    return panels, targets, sleeve_info


def control_panels(market, bank):
    _, base = evaluate.basis(market, bank)
    controls = {"initial": base}
    for arm in ARMS:
        pools = [b.get("terminal", [*bank["base"], *b["members"]]) for b in bank["banks"] if b["arm"] == arm]
        controls[f"{arm}_previous"] = market.values(pools, grammar())
    return controls


def score_phase(out, role, bank, controls, market, frozen=None):
    start, end = PERIODS[role]
    account = Account(market, start, end)
    signals = dict(controls)
    targets = {name: account.targets(panel) for name, panel in controls.items()}
    dynamic_scores, weights, _ = dynamic.replay(market, bank["base"])
    pd.testing.assert_frame_equal(targets["initial"], account.targets(dynamic_scores["A"]))
    if role != "train":
        signals.update(dynamic_B=dynamic_scores["B"], dynamic_C=dynamic_scores["C"])
        targets.update({name: account.targets(signals[name]) for name in ("dynamic_B", "dynamic_C")})
    meta = {}
    checks = {}
    if role == "test":
        panels, new_targets, meta = annual_holdings(market, account, bank, frozen, controls["initial"],
                                                    dynamic_scores, weights)
        signals.update(panels)
        targets.update(new_targets)
        for cutoff in ("2026-03-31", "2026-09-30"):
            cut = prefix(market, pd.Timestamp(cutoff))
            sliced = Account(cut, start, pd.Timestamp(cutoff))
            _, cut_base = evaluate.basis(cut, bank)
            cut_dynamic, cut_weights, _ = dynamic.replay(cut, bank["base"])
            pd.testing.assert_frame_equal(weights[weights.month <= cutoff].reset_index(drop=True), cut_weights)
            cp, ct, _ = annual_holdings(cut, sliced, bank, frozen, cut_base, cut_dynamic, cut_weights)
            checks[cutoff] = {
                "scores": {key: compare_frames(panels[key], value) for key, value in cp.items()},
                "targets": {key: compare_frames(new_targets[key], value) for key, value in ct.items()},
            }
    books = {}
    for name, target in targets.items():
        shared = next((old for old in books if target.equals(targets[old])), None)
        books[name] = books[shared] if shared else account.run(target)
    score_days = label_days(market, start, end)
    labels = market.labels.loc[score_days].to_numpy()
    ic = {}
    for name, signal in signals.items():
        values = signal.loc[score_days].to_numpy()
        ic[name] = daily_ic(values, labels)[0]
        ic[name + "_rank"] = daily_ic(values, labels, rank=True)[0]
    daily = pd.DataFrame(ic, index=score_days)
    daily_positions = pd.DataFrame({name: daily_ic(target.where(market.eligible.loc[target.index]).to_numpy(),
                                                   market.labels.loc[target.index].to_numpy())[0]
                                    for name, target in targets.items()}, index=account.days)
    storage = out / role
    storage.mkdir(exist_ok=True)
    pd.concat(books, names=["arm", "date"]).to_parquet(storage / "ledgers.parquet")
    pd.concat(targets, names=["arm", "date"]).to_parquet(storage / "targets.parquet")
    daily.to_parquet(storage / "daily_ic.parquet")
    daily_positions.to_parquet(storage / "target_ic.parquet")
    weights.to_csv(storage / "dynamic_weights.csv", index=False)
    stats = {}
    for name, ledger in books.items():
        ret = ledger.net_bp / 1e4
        nav = (1 + ret).cumprod()
        stats[name] = {**ledger.mean().to_dict(),
                       "pearson": daily[name].mean() if name in daily else None,
                       "rank_ic": daily[name + "_rank"].mean() if name in daily else None,
                       "target_ic": daily_positions[name].mean(),
                       "cumulative": nav.iloc[-1] - 1,
                       "max_drawdown": (nav / nav.cummax().clip(lower=1) - 1).min(),
                       "sharpe": np.sqrt(365) * ret.mean() / ret.std() if ret.std() > 0 else None,
                       "mean_target_gross": targets[name].abs().sum(axis=1).mean(),
                       "forced_exits": ledger.attrs["forced_exits"]}
    out_doc = {"signals": len(score_days), "ledger_days": len(account.calendar), "stats": stats,
               "sleeves": meta, "cutoffs": checks}
    if role == "test":
        net = pd.DataFrame({key: books[a].net_bp - books[b].net_bp for key, (a, b) in PAIRS.items()})
        out_doc["contrasts"] = {str(block): joint_intervals([net], block) for block in (5, 10, 20)}
        net.groupby(net.index.to_period("M")).mean().to_csv(storage / "monthly_contrasts.csv")
    runner.dump(storage / "results.json", out_doc)
    print(f"Scored {role}: {len(books)} complete accounts", flush=True)


def run_replay(out, role):
    bank, digest = load_generation(out)
    frozen = None
    if role == "test":
        path = out / "validation"
        receipt = runner.load(path / "freeze_receipt.json")
        runner.verify_artifact(path, "frozen.json", receipt["validation_sha256"])
        runner.verify_artifact(path, "design.json", receipt["design_sha256"])
        frozen = runner.load(path / "frozen.json")
        assert frozen["generation_sha256"] == digest
        runner.dump(out / "test_access.json", {"training_sha256": digest, **receipt, "calendar": PERIODS["test"]})
    market = stage(START, PERIODS[role][1])
    controls = control_panels(market, bank)
    score_phase(out, role, bank, controls, market, frozen)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=["train", "validate", "train-replay", "validation-replay", "test"])
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.task == "train":
        run_training(args.out)
    elif args.task == "validate":
        validate(args.out)
    else:
        run_replay(args.out, args.task.split("-")[0])


if __name__ == "__main__":
    main()
