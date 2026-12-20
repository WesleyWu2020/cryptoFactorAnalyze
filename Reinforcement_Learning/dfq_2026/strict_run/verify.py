"""Verify checkpoint identity, candidate coverage, cutoff causality and data availability."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.data_provider import DataProvider
from factor_common.funding import check_funding_coverage
from factor_common.loader import load_factor, validate_factor_output
from factor_common.validation import check_cutoff, scan_future_leaks
from Reinforcement_Learning import runner
from Reinforcement_Learning.market import Stage
from Reinforcement_Learning.pool import daily_ic
from Reinforcement_Learning.research.forward_paper.bundle import dependencies
from .. import protocol
from . import runtime


def verify_artifacts(run, frozen, config):
    points = list(range(0, config["steps"] + 1, config["validate_every"]))
    initial = frozen["ensembles"]["initial"][0]
    rows = []
    for arm in frozen["arms"]:
        candidate_path = run / f"{arm['strategy']}_{arm['seed']}" / "candidates.jsonl"
        summary = protocol.load(candidate_path.with_name("summary.json"))
        assert summary["token_steps"] == config["steps"]
        if arm["strategy"] == "dfq":
            assert summary["ppo_rollout_updates"] == config["steps"] // config["ppo"]["n_steps"]
            assert summary["initial_parameter_sha256"] != summary["final_parameter_sha256"]
        validation = arm["validation_checkpoints"]
        assert [item["step"] for item in validation] == points
        best = max((item for item in validation if item["validation_combination_pearson_ic"] is not None),
                   key=lambda item: (item["validation_combination_pearson_ic"], -item["step"]))
        assert best == arm["selected_checkpoint"]
        for item in validation:
            runner.verify_artifact(run, item["pool"], item["pool_sha256"])
            if item.get("model"):
                runner.verify_artifact(run, item["model"], item["model_sha256"])
            pool = protocol.load(run / item["pool"])
            if item["step"] == 0:
                assert pool["members"] == initial
            rows.append({"strategy": arm["strategy"], "seed": arm["seed"], "step": item["step"],
                         "selected": item == best, "members": len(pool["members"]),
                         "train_pearson_ic": pool["combination_train_pearson_ic"],
                         "validation_pearson_ic": item["validation_combination_pearson_ic"]})
        seed_index = config["seeds"].index(arm["seed"])
        assert protocol.load(run / best["pool"])["members"] == frozen["ensembles"][arm["strategy"]][seed_index]
    return pd.DataFrame(rows)


def candidate_coverage(run, snapshot, frozen, config, out):
    import json

    grammar = runner.make_grammar(config)
    stage = Stage(snapshot, config, "train")
    dates = stage.open.index[stage.sample]
    eligible = stage.eligible.iloc[stage.sample].to_numpy()
    labels = stage.labels.iloc[stage.sample].to_numpy()
    appearances = defaultdict(Counter)
    logged_ic_days = defaultdict(set)
    terminal = defaultdict(Counter)
    for arm in frozen["arms"]:
        route = arm["strategy"]
        location = run / f"{route}_{arm['seed']}" / "candidates.jsonl"
        for line in location.read_text().splitlines():
            event = json.loads(line)
            reason = event["reason"]
            terminal[route][reason] += 1
            if event["formula"] is None:
                continue
            appearances[event["formula"]][(route, arm["seed"], reason)] += 1
            if "raw_ic_valid_days" in event:
                logged_ic_days[event["formula"]].add(event["raw_ic_valid_days"])

    initial_names = {m["formula"]: m["name"] for m in frozen["ensembles"]["initial"][0]}
    rows = []
    for formula in sorted(set(appearances) | set(initial_names)):
        node = grammar.parse_formula(formula)
        lag, _ = dependencies(node)
        raw = stage.evaluator(node).iloc[stage.sample].to_numpy()
        finite = np.isfinite(raw) & eligible
        ic, _ = daily_ic(raw, labels)
        ic_days = int(np.isfinite(ic).sum())
        if logged_ic_days[formula]:
            assert logged_ic_days[formula] == {ic_days}, formula
        counts = finite.sum(axis=1)
        # This is the theoretical series-boundary constraint. Missing values after
        # that boundary also capture per-coin PIT changes and degenerate operands.
        structural_warmup = dates < stage.open.index[0] + pd.Timedelta(days=lag)
        seen = appearances[formula]
        reasons = Counter()
        for (_, _, reason), count in seen.items():
            reasons[reason] += count
        rows.append({
            "formula": formula, "name_in_initial_pool": initial_names.get(formula),
            "required_lag_days": lag, "valid_signal_days": int((counts > 0).sum()),
            "valid_signal_days_ge3_coins": int((counts >= 3).sum()), "raw_pearson_ic_days": ic_days,
            "eligible_coin_days": int(eligible.sum()), "finite_coin_days": int(finite.sum()),
            "mean_finite_coins_per_mature_day": float(counts.mean()),
            "first_value_date": str(dates[counts > 0][0].date()) if finite.any() else None,
            "prehistory_insufficient_coin_days": int((eligible & ~finite)[structural_warmup].sum()),
            "nonfinite_coin_days_after_theoretical_warmup": int((eligible & ~finite)[~structural_warmup].sum()),
            "dfq_events": sum(n for (route, _, _), n in seen.items() if route == "dfq"),
            "random_events": sum(n for (route, _, _), n in seen.items() if route == "random"),
            "optimization_events": sum(n for reason, n in reasons.items() if reason.startswith("accepted")),
            "rejected_events": sum(n for reason, n in reasons.items() if not reason.startswith("accepted")),
            "event_reasons": "; ".join(f"{k}={n}" for k, n in sorted(reasons.items())),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "train_formula_coverage.csv", index=False)
    return {"formulas_including_initial": len(frame), "unique_generated": len(appearances),
            "longest_required_lag_days": int(frame["required_lag_days"].max()),
            "prehistory_limited_formulas": int((frame["prehistory_insufficient_coin_days"] > 0).sum()),
            "no_finite_raw_ic": int((frame["raw_pearson_ic_days"] == 0).sum()),
            "under_5_finite_raw_ic_days": int((frame["raw_pearson_ic_days"] < config["min_raw_ic_days"]).sum()),
            "no_finite_values": int((frame["valid_signal_days"] == 0).sum()),
            "reason_counts": terminal}


def verify_run(run: Path, out: Path):
    manifest, frozen, config = runtime.run_files(run)
    data = run / "market_snapshot.h5"
    source = protocol.load(run / "market_snapshot.json")
    assert protocol.digest(data) == source["sha256"]
    assert pd.Timestamp(source["time_utc"]) > pd.Timestamp(frozen["frozen_utc"])
    out.mkdir(parents=True, exist_ok=False)
    checkpoints = verify_artifacts(run, frozen, config)
    checkpoints.to_csv(out / "checkpoints.csv", index=False)
    coverage = candidate_coverage(run, data, frozen, config, out)
    quarterly = []
    for arm in frozen["ensembles"]:
        ic = pd.read_csv(run / "evaluation" / "ledgers" / f"validation_{arm}_ic.csv", parse_dates=["date"])
        for quarter, days in ic.groupby(ic["date"].dt.to_period("Q")):
            quarterly.append({"arm": arm, "quarter": str(quarter), "pearson_ic": days["ic"].mean(),
                              "rank_ic": days["rank_ic"].mean(), "valid_dates": days["ic"].count(),
                              "common_coin_days": days.loc[days["ic"].notna(), "n_pairs"].sum()})
    pd.DataFrame(quarterly).to_csv(out / "validation_ic_by_quarter.csv", index=False)
    initial = protocol.load(run / "initial_pool.json")
    assert initial["initialization_passes"] == 1
    assert len(initial["members"]) == 5
    evaluation = protocol.load(run / "evaluation" / "metrics.json")
    maturity = {name: evaluation["receipts"][name]["label_maturity"] for name in protocol.STAGE_ORDER}
    assert all(item["status"] == "verified" for item in maturity.values())

    grammar = runner.make_grammar(config)
    nodes = {key: grammar.parse_formula(formula) for key, formula in {
        "rolling": "TsMean(ret1, 20)", "rank": "Rank(TsPct(close, 20))",
        "two_input": "TsCorr(ret1, taker_share, 20)",
    }.items()}
    spec = load_factor(run / "export" / "crypto_dfq_frozen_2026.py")
    loader_matches = {}
    for name in ("test_1", "test_2"):
        stage = Stage(data, config, name, with_labels=False)
        actual = validate_factor_output(spec.calc_factor({**stage.context, "__eligible__": stage.eligible}))
        expected = pd.read_parquet(run / "evaluation" / f"{name}_dfq_values.parquet")
        pd.testing.assert_frame_equal(actual.loc[expected.index], expected, check_exact=True)
        loader_matches[name] = len(expected)

    cutoffs = tuple(pd.Timestamp(date) for date in ("2024-12-31", "2025-12-31", "2026-03-31", "2026-09-30"))

    def compute(cutoff):
        stage = Stage(data, config, "test_2", cutoff=cutoff, with_labels=False)
        result = {key: stage.evaluator(node) for key, node in nodes.items()}
        result.update({arm: stage.values(members, grammar) for arm, members in frozen["ensembles"].items()})
        return result

    full = compute(None)
    truncated = {day: compute(day) for day in cutoffs}
    dynamic = {key: check_cutoff(lambda day, k=key: full[k] if day is None else truncated[day][k],
                                 cutoffs, atol=1e-10) for key in full}
    static = scan_future_leaks([protocol.ROOT / path for path in (
        "Reinforcement_Learning/grammar.py", "Reinforcement_Learning/market.py",
        "Reinforcement_Learning/pool.py", "Genetic_Algorithm/operators.py",
    )] + [run / "export" / "crypto_dfq_frozen_2026.py"])
    assert not static and all(item["status"] == "verified" for item in dynamic.values())

    day = pd.Timestamp("2026-12-01")
    provider = DataProvider(data, as_of=day)
    members = provider.get_universe(start=day, end=day).loc[day]
    symbols = members.index[members].tolist()
    quality = provider.get_quality(start=day, end=day, symbols=symbols)
    bad = (~quality["has_complete_kline"].astype(bool) | quality["has_placeholder_kline"].astype(bool))
    genuine = provider.get_funding(start=day, end=day, symbols=symbols)
    genuine = genuine[genuine["rate_type"].ne("Interpolated")]
    _, final_quality = check_funding_coverage(
        [(symbol, day, day + pd.Timedelta(days=1)) for symbol in symbols], quality)
    proof = {"frozen_sha256": manifest["frozen_sha256"], "snapshot_sha256": source["sha256"],
             "initial_fit_passes": 1, "step_zero_all_arms_equal": True,
             "verified_checkpoints": len(checkpoints), "lookahead_static_findings": static,
             "label_maturity": maturity, "dynamic_snapshots": dynamic, "candidate_coverage": coverage,
             "load_factor_value_rows_identical": loader_matches,
             "final_day_data": {"date": str(day.date()), "pit_symbols": len(symbols),
                                "missing_or_placeholder_kline": quality.index[bad].get_level_values(1).tolist(),
                                "observed_funding_events": len(genuine), "funding_status": final_quality["status"],
                                "funding_unresolved": final_quality["unresolved"],
                                "last_observed_funding_utc": genuine["funding_time"].max().isoformat()}}
    protocol.dump(out / "verification.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    result = verify_run(run, args.out or run / "audit")
    print(f"Verified {result['verified_checkpoints']} checkpoints, cutoff maturity and loader")


if __name__ == "__main__":
    main()
