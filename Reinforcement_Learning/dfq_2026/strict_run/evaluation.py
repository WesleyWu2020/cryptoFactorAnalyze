"""Execute both frozen tests together and verify independent process replay."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from factor_common.data_provider import _daily_where
from factor_common.grouping import target_weights
from factor_common.labels import label_dates
from factor_common.metrics import _daily_ic, _ic_summary

from Reinforcement_Learning import runner
from Reinforcement_Learning.evaluation_revision import before_execution_revision
from Reinforcement_Learning.execution_report import write_execution_report
from Reinforcement_Learning.market import EXECUTION_PRICE_POLICY, Stage, audit_ic, evaluate_benchmark, frame_hash
from .. import pipeline, protocol, stats
from . import runtime, training
from .runtime import DEFAULT_DATA


PORTFOLIOS = ("initial", "random", "dfq")
BOOKS = ("long_short", "directional_long")
HERE = Path(__file__).resolve().parent


def seal(run: Path, data: Path):
    """Record adapter source before opening the snapshot; keep the freeze append-only."""
    manifest, frozen, _ = runtime.run_files(run)
    if (run / "market_snapshot.h5").exists():
        raise FileExistsError("test snapshot already exists")
    path = run / "receipts" / "strict_test_seal.json"
    if path.exists():
        raise FileExistsError(path)
    assert protocol.digest(Path(training.__file__)) == manifest["strict_training_sha256"]
    protocol.dump(path, {
        "sealed_utc": protocol.utc_now(), "model_sha256": manifest["frozen_sha256"],
        "design_sha256": frozen["test_protocol_sha256"],
        "training_sha256": manifest["strict_training_sha256"],
        "first_test_access": "After this seal, read both 2026 windows using the dated snapshot.",
        "data_source": str(data), "evaluation_sha256": protocol.digest(Path(__file__)),
        "snapshot_code_sha256": protocol.digest(Path(runtime.__file__)),
    })


def _proper_attribution(account: dict) -> dict:
    scenario = account["scenarios"]["all_costs"]
    ledger = scenario["ledger"]
    if scenario["status"] != "complete" or ledger.empty:
        return {"status": scenario["status"], "reconciled": False}
    holdings = scenario["positions"].shift(1).fillna(0.0)
    opens = scenario["valuation_prices"].reindex(index=ledger.index, columns=holdings.columns)
    price_changes = opens.diff().fillna(0.0)
    price_pnl = holdings * price_changes
    funds = stats._funding_by_day(account).reindex(index=ledger.index, columns=holdings.columns).fillna(0.0)
    costs = stats._cost_by_day(account).reindex(index=ledger.index, columns=holdings.columns).fillna(0.0)
    net = price_pnl + funds - costs
    expected = ledger["price_pnl"] + ledger["funding_cashflow"] - ledger["fee"] - ledger["slippage"]
    error = float((expected - net.sum(axis=1)).abs().max())
    price_error = float((ledger["price_pnl"] - price_pnl.sum(axis=1)).abs().max())
    reconciled = max(error, price_error) < 1e-10
    return {"status": scenario["status"], "reconciled": reconciled, "totals": {
        "price_pnl_long": float(price_pnl.where(holdings > 0, 0.0).to_numpy().sum()),
        "price_pnl_short": float(price_pnl.where(holdings < 0, 0.0).to_numpy().sum()),
        "funding_cashflow": float(funds.to_numpy().sum()), "fee": float(ledger["fee"].sum()),
        "slippage": float(ledger["slippage"].sum()), "net": float(expected.sum()),
        "days": len(ledger), "max_daily_accounting_residual": max(error, price_error),
    }, "per_coin_net": net.sum(axis=0)}


def _book_cost_notes(account, events):
    approx = events.loc[events["rate_type"].eq("Interpolated"), ["funding_time", "instrument"]]
    settled = account["scenarios"]["all_costs"]["funding"]
    if settled.empty or approx.empty:
        return []
    actual = settled.merge(approx, on=["funding_time", "instrument"], how="inner")
    return [{"time": row.funding_time.isoformat(), "instrument": row.instrument,
             "cashflow": float(row.cashflow)} for row in actual.itertuples(index=False)]


def _execution_dates(account, stage):
    diag = account["diagnostics"]
    slots = diag.get("usable_execution_dates", [])
    if not slots:
        return {"periods": 0}
    entries = list(map(pd.Timestamp, slots))
    delay = pd.Timedelta(days=stage.profile.signal_delay_days)
    hold = pd.Timedelta(days=stage.profile.rebalance_days)
    return {"periods": len(entries), "first_executed_signal": (entries[0] - delay).date().isoformat(),
            "last_executed_signal": (entries[-1] - delay).date().isoformat(),
            "first_entry": entries[0].date().isoformat(), "last_entry": entries[-1].date().isoformat(),
            "first_exit": (entries[0] + hold).date().isoformat(),
            "last_planned_exit": (entries[-1] + hold).date().isoformat()}


def _benchmark(stage, ledger):
    benchmark = evaluate_benchmark(stage, ledger)
    benchmark["metrics"]["all_costs"]["estimated_funding_used"] = _book_cost_notes(
        benchmark["account"], stage.events())
    return benchmark


def _stage(data, config, frozen, name, out):
    grammar = runner.make_grammar(config)
    stage = Stage(data, config, name)
    receipt = protocol.stage_receipt(stage, config)
    receipt["label_maturity"] = protocol.label_maturity(stage, config)
    if receipt["label_maturity"]["status"] != "verified":
        raise ValueError(f"{name}: finite labels crossed the frozen maturity date")
    positions = stage.sample
    entries, exits = label_dates(stage.open.index, config["label_days"])
    for key, values in (("entry", entries), ("exit", exits)):
        receipt[f"first_{key}"] = values[positions[0]].date().isoformat()
        receipt[f"last_{key}"] = values[positions[-1]].date().isoformat()
    events = stage.events()
    receipt["funding_last_observed_event_utc"] = events.loc[
        ~events["rate_type"].eq("Interpolated"), "funding_time"].max().isoformat()
    ledger = out / "ledgers"
    benchmark = _benchmark(stage, ledger)

    reports, spreads, decompositions, weights_by_arm, matrices = {}, {}, {}, {}, {}
    for arm in PORTFOLIOS:
        values = stage.values(frozen["ensembles"][arm], grammar).loc[stage.start:stage.maturity]
        path = out / f"{name}_{arm}_values.parquet"
        values.to_parquet(path)
        matrices[arm] = frame_hash(pd.read_parquet(path))
        targets = target_weights(values, stage.profile)
        weights_by_arm[arm] = {key: targets[key] for key in BOOKS}
        predecessor = next((key for key in reports if all(weights_by_arm[key][book].equals(targets[book])
                                                          for book in BOOKS)), None)
        if predecessor is None:
            report, accounts = pipeline.evaluate_stage_detail(values.reindex(stage.open.index), stage, ledger,
                                                               arm, benchmark=benchmark)
            for book in ("long_short", "long_only"):
                report[book]["all_costs"]["estimated_funding_used"] = _book_cost_notes(accounts[book], events)
            spreads[arm] = accounts["long_short"]
            decompositions[arm] = _proper_attribution(accounts["long_short"])
        else:
            report = deepcopy(reports[predecessor])
            report["identical_execution_targets_to"] = predecessor
            spreads[arm] = spreads[predecessor]
            decompositions[arm] = decompositions[predecessor]
            for book in ("long_short", "long_only"):
                for scenario in report[book]:
                    copyfile(ledger / f"{name}_{predecessor}_{book}_{scenario}.csv",
                             ledger / f"{name}_{arm}_{book}_{scenario}.csv")
        label_frame = stage.labels.iloc[stage.sample]
        score = values.loc[label_frame.index]
        daily = _daily_ic(score, label_frame)
        daily.to_csv(ledger / f"{name}_{arm}_ic.csv", index=False)
        reports[arm] = {**report, "ic": _ic_summary(daily, periods_per_year=365),
                        "reconciliation": audit_ic(score, label_frame),
                        "execution_calendar": _execution_dates(spreads[arm], stage)}

    paired = {}
    daily_diff = []
    for scenario in ("all_costs", "trading_net"):
        for left, right in (("dfq", "initial"), ("dfq", "random"), ("random", "initial")):
            comparison = f"{scenario}:{left}-{right}"
            left_book, right_book = (spreads[key]["scenarios"][scenario] for key in (left, right))
            row, returns = stats.compare_accounts(left_book, right_book, label=f"{name}:{comparison}",
                                                  periods_per_year=stage.profile.periods_per_year)
            if returns is not None:
                x, y = returns
                daily_diff.append(pd.DataFrame({"stage": name, "scenario": scenario, "comparison": f"{left}-{right}",
                                                "left_net_return": x, "right_net_return": y, "difference": x-y}))
            row.update(stage=name, scenario=scenario, left=left, right=right)
            paired[comparison] = row

    attribution = {}
    for right in ("initial", "random"):
        item = stats.compare_attribution(decompositions["dfq"], decompositions[right])
        if item["reconciled"]:
            left_coins = decompositions["dfq"]["per_coin_net"]
            right_coins = decompositions[right]["per_coin_net"]
            coins = left_coins.subtract(right_coins, fill_value=0.0).rename("dfq_minus_" + right)
            coins.to_csv(ledger / f"{name}_dfq_minus_{right}_coin_pnl.csv", index_label="instrument")
            item["n_coins_with_nonzero_difference"] = int(coins.ne(0.0).sum())
        attribution[f"dfq-{right}"] = item

    return {"benchmark": benchmark["metrics"], "arms": reports, "paired": paired,
            "attribution": attribution, "fingerprints": {"values": matrices},
            "decomposition": {key: {field: item.get(field) for field in ("status", "reconciled", "totals")}
                              for key, item in decompositions.items()}}, receipt, daily_diff


def run_evaluation(run, output, replay, workers, stages=None):
    stages = tuple(protocol.STAGE_ORDER if stages is None else stages)
    if not stages or len(set(stages)) != len(stages) or not set(stages).issubset(protocol.STAGE_ORDER):
        raise ValueError("select unique registered stages")
    manifest, frozen, config = runtime.run_files(run)
    receipt = protocol.load(run / "receipts" / "strict_test_seal.json")
    assert receipt["model_sha256"] == manifest["frozen_sha256"]
    current_evaluation_sha = protocol.digest(Path(__file__))
    source_key = "Reinforcement_Learning/dfq_2026/strict_run/evaluation.py"
    prior_evaluation_sha = before_execution_revision({source_key: current_evaluation_sha})[source_key]
    if receipt["evaluation_sha256"] not in (current_evaluation_sha, prior_evaluation_sha):
        revision_path = run / "code_revision"
        revision = protocol.load(revision_path / "receipt.json")
        assert revision["current_sha256"] in (current_evaluation_sha, prior_evaluation_sha)
        assert revision["sealed_sha256"] == receipt["evaluation_sha256"]
        assert protocol.digest(revision_path / "original" / "evaluation.py") == revision["sealed_sha256"]
    snapshot_key = "Reinforcement_Learning/dfq_2026/strict_run/runtime.py"
    snapshot_sha = protocol.digest(Path(runtime.__file__))
    assert receipt["snapshot_code_sha256"] in (
        snapshot_sha, before_execution_revision({snapshot_key: snapshot_sha})[snapshot_key],
    )
    file = run / "market_snapshot.h5"
    snapshot = protocol.load(run / "receipts" / "access_test_snapshot.json")
    # Earlier stages verify the dated input panels, without scanning bytes from the 2026 tables.
    reads_test = any(name.startswith("test_") for name in stages)
    if reads_test:
        assert protocol.digest(file) == snapshot["sha256"]
    assert pd.Timestamp(snapshot["time_utc"]) > pd.Timestamp(receipt["sealed_utc"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "ledgers").mkdir()
    results = {"run": str(run), "data_source": str(file), "replay": replay,
               "frozen_sha256": manifest["frozen_sha256"], "config_sha256": manifest["config_sha256"],
               "stages": {}, "receipts": {}, "stages_registered_at_freeze": config["stages"],
               "evaluation_sha256": current_evaluation_sha,
               "execution_price_policy": EXECUTION_PRICE_POLICY, "stages_evaluated": stages}
    date_frames = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs = {name: executor.submit(_stage, file, config, frozen, name, output) for name in stages}
        for name, job in jobs.items():
            bundle, stage_receipt, frames = job.result()
            if name in ("train", "validation"):
                assert manifest["stages"][name]["receipt"]["hashes"] == stage_receipt["hashes"]
            else:
                target = output / "receipts" / f"access_{name}.json"
                protocol.dump(target, {"authorization": config["authorization"], "frozen_utc": frozen["frozen_utc"],
                                       "data_source": str(file), **stage_receipt})
            results["stages"][name] = bundle
            results["receipts"][name] = stage_receipt
            date_frames.extend(frames)
            print(f"Account and IC complete: {name}", flush=True)
    if date_frames:
        pd.concat(date_frames).to_csv(output / "paired_daily.csv", index_label="date")
    else:
        pd.DataFrame(columns=["stage", "scenario", "comparison", "left_net_return", "right_net_return",
                              "difference"]).to_csv(output / "paired_daily.csv", index_label="date")
    summary = [value for stage in results["stages"].values() for value in stage["paired"].values()]
    pd.DataFrame(summary).to_csv(output / "paired_daily_summary.csv", index=False)
    if "test_2" in stages:
        day = pd.Timestamp(config["stages"]["test_2"][1])
        with pd.HDFStore(file, mode="r") as recording:
            close_rows = recording.select("klines_daily", where=_daily_where("date", start=day, end=day),
                                          columns=["symbol", "close_time"])
        results["last_market_close_time"] = str(close_rows["close_time"].max())
    if replay:
        reference = protocol.load(run / "evaluation" / "metrics.json")
        same_policy = reference.get("execution_price_policy") == EXECUTION_PRICE_POLICY
        for name in stages:
            if same_policy and results["stages"][name] != reference["stages"][name]:
                raise RuntimeError("frozen stage metrics differ in independent replay")
            for arm in PORTFOLIOS:
                path = f"{name}_{arm}_values.parquet"
                pd.testing.assert_frame_equal(pd.read_parquet(output / path),
                                              pd.read_parquet(run / "evaluation" / path), check_exact=True)
        results["frozen_values_match_exactly"] = True
        if same_policy:
            results["formal_metrics_and_values_match_exactly"] = True
        else:
            results["archive_account_comparison"] = "archive uses a different execution price policy"
    protocol.dump(output / "metrics.json", results)
    write_execution_report(output, results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("seal", "evaluate", "replay"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--stage", action="append", choices=protocol.STAGE_ORDER)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.command == "seal":
        seal(run, args.data.resolve())
    else:
        run_evaluation(run, args.out or run / ("replay" if args.command == "replay" else "evaluation"),
                       args.command == "replay", args.workers, args.stage)


if __name__ == "__main__":
    main()
