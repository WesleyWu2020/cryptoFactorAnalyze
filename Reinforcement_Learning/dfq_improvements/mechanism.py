"""Fixed A–E accounts and the incremental IC of C controlling A, B and E."""
import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v4.rewardx import residual_reward_fixed
from Reinforcement_Learning.pool import daily_ic, finite_mean
from Reinforcement_Learning.dfq_2026.protocol import label_maturity

from . import evaluate, panels, protocol as p
from .syntax import target_signature


def run(out, ext):
    folds, costs, paired = {}, [], []
    for train_end, test_start, test_end in p.FOLDS:
        splits = {}
        for role, start, end in (("train", p.START, train_end), ("next", test_start, test_end)):
            stage = p.stage(end, start=start, with_labels=True, extended=ext)
            maturity = label_maturity(stage, stage.config)
            assert maturity["labels_finite_beyond_maturity"] == 0
            scores, common = panels.orderflow(stage)
            dates = p.grid(stage.open.index, start, end)
            rows, returns = {}, {}
            label = stage.labels.iloc[stage.sample].to_numpy()
            all_costs = {}
            for name, values in scores.items():
                weights = evaluate.holdings(values, dates, start, end)
                ledger, stats = evaluate.account(stage, values, weights, start, end)
                stats["holdings_sha256"] = target_signature(weights.fillna(0))
                ic, _ = daily_ic(values.iloc[stage.sample].to_numpy(), label, rank=True)
                stats.update(rank_ic=finite_mean(ic), rank_ic_days=int(np.isfinite(ic).sum()))
                rows[name] = stats
                if ledger is not None:
                    returns[name] = ledger.net_bp
                    all_costs[name] = ledger
            if len(all_costs) != len(scores):
                p.dump(out / "mechanism_incomplete.json", {"split": role, "window": [start, end], "arms": rows})
                raise RuntimeError("incomplete mechanism account")
            controls = [scores[name].iloc[stage.sample].to_numpy() for name in ("A", "B", "E")]
            diagnostic = residual_reward_fixed(
                scores["C"].iloc[stage.sample].to_numpy(), controls, label,
                common.iloc[stage.sample].to_numpy(), stage.open.index[stage.sample],
                config={"min_rank": 3},
            )
            paired_returns = pd.DataFrame(returns)
            differences = pd.DataFrame({"C-A": paired_returns.C - paired_returns.A,
                                        "C-D": paired_returns.C - paired_returns.D})
            if role == "next":
                paired.append(differences)
            splits[role] = {"window": [start, end], "maturity": maturity, "arms": rows,
                            "net_contrasts_bp_per_day": differences.mean().to_dict(),
                            "C_controlled_pearson_ic": diagnostic}
            costs.append(pd.concat(all_costs, names=["arm", "date"]).assign(fold=test_start, split=role))
        folds[test_start] = splits
        print(f"mechanism {test_start} ledger pairs complete", flush=True)
    intervals = evaluate.intervals(pd.concat(paired))
    good = {key: bool("simultaneous_interval_bp" in value and value["mean_bp_per_day"] > p.FLOOR_BP
                      and value["simultaneous_interval_bp"][0] > 0) for key, value in intervals.items()}
    positive_folds = {
        key: sum(fold["next"]["net_contrasts_bp_per_day"][key] > 0 for fold in folds.values())
        for key in good
    }
    controlled = sum((fold["next"]["C_controlled_pearson_ic"]["components"].get("mean_ic", 0) or 0) > 0
                     for fold in folds.values())
    c_positive = sum(fold["next"]["arms"]["C"]["decomposition"]["net_bp"]
                     * fold["next"]["arms"]["C"]["days"] for fold in folds.values()) > 0
    if c_positive and all(good.values()) and all(x > 2 for x in positive_folds.values()) and controlled > 2:
        verdict = "pass"
    elif any(row.get("simultaneous_interval_bp", [0, float("inf")])[1] < p.FLOOR_BP
             for row in intervals.values()):
        verdict = "below_economic_requirement"
    else:
        verdict = "insufficient_precision"
    p.dump(out / "mechanism.json", {"verdict": verdict, "folds": folds,
                                    "paired_next_fold": intervals, "positive_folds": positive_folds,
                                    "positive_controlled_ic_folds": controlled})
    pd.concat(costs).to_parquet(out / "mechanism_ledgers.parquet")
    return verdict
