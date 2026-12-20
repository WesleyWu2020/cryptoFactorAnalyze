"""B0 only: one all-costs return batch on the sealed A2 execution targets."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from data.crypto_quant.delistings import DEFAULT_MANIFEST, load_manifest, settlement_panel
from factor_common.backtest import run_target_backtest
from factor_common.data_provider import DataProvider
from factor_common.profiles import resolve_profile
from factor_common.validation import scan_future_leaks

from .dfq_v6 import common, inference
from .preflight_dfq_real import FOLDS, PROFILE, _dump, schedule

A2 = common.FIX_RUNS.parent / "dfq_real_preflight_2026-12-11_a2"
A2_SHA = "85d8ab783599320f51593558a2a78c3b6680da30bce68a1b742abb0e528a1076"
DATA_SHA = "ad2d8b9155554cb3f8049ac3456d7160f38f021c25f27fd0b5a1ed3074b6a7d9"
DELISTING_SHA = "2c0f37b2b855cabb2b9fe34572adb55176a4ac04b875031f4b7697c47a404194"
ARMS = ("base", "overlay", "replacement_rm", "zero")
ACCOUNT_FIELDS = ("ledger", "positions", "orders", "funding", "valuation_prices", "funding_coverage")
COMPONENT_SIGNS = {"price_pnl": 1., "funding_cashflow": 1., "fee": -1., "slippage": -1.}
SEGMENTS = tuple(FOLDS.values())
EXPECTED = pd.date_range("2024-01-25", "2025-12-30", name="date")
TOL = 1e-12
SE_LIMIT = .804
BLOCK, DRAWS, SEED, MIN_BLOCKS = 5, 10000, 20261210, 6
TESTS = (
    "tests/test_dfq_measurement_preflight.py", "tests/test_dfq_v6.py", "tests/test_dfq_v6_fix.py",
    "tests/factor_common/test_backtest.py", "tests/factor_common/test_target_backtest.py",
    "tests/test_candspace_2026_12_10.py::test_overlay_zero_weight_is_identity",
    "tests/test_dfq_real_preflight.py", "tests/test_dfq_real_preflight_a2.py",
    "tests/test_crypto_quant_universe.py", "tests/test_portfolio_universe.py",
    "tests/test_delisting_settlement.py", "tests/test_dfq_real_return_measurement.py",
)
EXIT = {"PRECISION_SUFFICIENT": 0, "PRECISION_INSUFFICIENT": 2, "PRECHECK_INVALID": 3,
        "LEDGER_INVALID": 4, "INFERENCE_INSUFFICIENT": 5}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def restore_targets(source, opens, signals):
    require(source.index.is_unique and list(source.index.names) == ["date", "instrument"],
            "invalid frozen target keys")
    require(opens.index.is_unique and opens.columns.is_unique and signals.isin(opens.index).all(),
            "invalid target calendar")
    target_keys = pd.MultiIndex.from_product([signals, opens.columns], names=source.index.names)
    require(len(source.index) == len(target_keys) and source.index.difference(target_keys).empty,
            "frozen keys do not match execution axes")
    restored = {}
    for arm in ARMS:
        original = source[f"target_{arm}"]
        require(np.isfinite(original.to_numpy()).all(), f"nonfinite frozen {arm} target")
        frame = original.unstack().reindex(index=opens.index, columns=opens.columns)
        check = frame.loc[signals].to_numpy().ravel()
        require(np.array_equal(check, original.reindex(target_keys).to_numpy()),
                f"changed frozen {arm} target")
        require(frame.loc[~frame.index.isin(signals)].isna().all().all(), "non-signal targets must be missing")
        restored[arm] = frame
    require(restored["base"].equals(restored["zero"]), "zero-weight target differs")
    return restored


def execute_batch(targets, opens, events, quality, profile, registry, signals, *, on_completed=None):
    one_day = pd.Timedelta(days=1)
    liquidation_signal = signals[-1] + pd.Timedelta(days=profile.rebalance_days)
    require(liquidation_signal + one_day in opens.index, "explicit terminal open is absent")
    settlement = settlement_panel(opens.index, opens.columns, registry)
    books = {}
    for arm in ARMS:
        instructions = targets[arm].copy()
        # Additional execution instruction only; the sealed signal panel remains untouched.
        instructions.loc[liquidation_signal] = 0.0
        account = run_target_backtest(
            instructions, opens, events, quality, profile, signal_start=signals[0],
            signal_end=signals[-1], settlement_prices=settlement, scenario_names=("all_costs",),
            strict_execution_prices=True,
        )
        books[arm] = account
        if on_completed is not None:
            on_completed(arm, account)
    return books


def cash_components(ledger, initial_equity):
    previous = ledger.equity.shift(1, fill_value=initial_equity)
    components = ledger[list(COMPONENT_SIGNS)].mul(pd.Series(COMPONENT_SIGNS))
    return previous, components.div(previous, axis=0)


def audit_batch(books, dates, profile, registry, *, a2_settlements=None):
    results = {}
    for arm, account in books.items():
        book = account["scenarios"]["all_costs"]
        ledger, positions, marks = (book[key] for key in ("ledger", "positions", "valuation_prices"))
        orders, funds, diagnostics = (book[key] for key in ("orders", "funding", "diagnostics"))
        residual = diagnostics.get("final_quantities", {})
        date_ok = ledger.index.equals(dates) and positions.index.equals(dates) and marks.index.equals(dates)
        missing_marks = int((positions.ne(0.) & (~np.isfinite(marks) | marks.le(0.))).to_numpy().sum())
        failed = int((orders.status != "filled").sum())
        unresolved = int((~funds.resolved.astype(bool)).sum())
        approximated = int(funds.price_approximated.astype(bool).sum())
        coverage = book["funding_coverage"]
        coverage_ok = bool(len(coverage) and coverage.accepted.all()
                           and not coverage.status.eq("interpolated").any())
        previous, components = cash_components(ledger, profile.initial_equity)
        cash_net = ledger[list(COMPONENT_SIGNS)].mul(pd.Series(COMPONENT_SIGNS)).sum(axis=1, skipna=False)

        def error(residuals):
            return float(residuals.abs().max()) if len(residuals) and np.isfinite(residuals).all() else None

        equity_error = error(ledger.equity - (previous + cash_net))
        return_error = error(ledger["return"] - (ledger.equity / previous - 1.))
        component_error = error(ledger["return"] - components.sum(axis=1, skipna=False))
        flat = bool(len(positions) and positions.iloc[-1].eq(0.).all() and not residual)
        settlements = orders.loc[orders.reason.eq("contract_settlement")]
        settlement_rows = []
        lifecycle_ok = True
        for row in settlements.to_dict("records"):
            record = registry.get(row["instrument"])
            if record is None:
                lifecycle_ok = False
                continue
            coin = row["instrument"]
            later_orders = orders.loc[orders.instrument.eq(coin) & orders.date.gt(row["date"])]
            lifecycle_ok &= (row["date"] == pd.Timestamp(record.last_valid_date)
                             and abs(row["price"] - record.settlement_price) <= TOL
                             and row["target_quantity"] == 0 and later_orders.empty
                             and positions.loc[row["date"]:, coin].eq(0.).all())
            settlement_rows.append({**row, "settlement_price_basis": record.settlement_price_basis,
                                    "settlement_price_is_exchange_published": not record.is_proxy})
        if a2_settlements is not None:
            lifecycle_ok &= settlements.instrument.value_counts().to_dict() == a2_settlements[arm]
        passed = (account["status"] == book["status"] == "complete" and date_ok and flat
                  and diagnostics.get("liquidation_reached", False) and missing_marks == failed == unresolved == 0
                  and approximated == 0 and coverage_ok and lifecycle_ok
                  and all(value is not None and value <= TOL
                          for value in (equity_error, return_error, component_error)))
        results[arm] = {
            "passed": bool(passed), "account_status": account["status"], "scenario_status": book["status"],
            "dates_exact": date_ok, "days": len(ledger),
            "first": ledger.index[0] if len(ledger) else None, "last": ledger.index[-1] if len(ledger) else None,
            "failed_orders": failed, "missing_held_marks": missing_marks, "unresolved_funding": unresolved,
            "approximated_funding": approximated, "funding_coverage_ok": coverage_ok,
            "terminal_residual_quantities": residual, "flat": flat, "lifecycle_ok": bool(lifecycle_ok),
            "equity_max_abs_diff": equity_error, "return_max_abs_diff": return_error,
            "components_max_abs_diff": component_error, "settlements": settlement_rows,
        }
    base, zero = (books[name]["scenarios"]["all_costs"] for name in ("base", "zero"))
    fields = {name: base[name].equals(zero[name]) for name in ACCOUNT_FIELDS}
    identity = all(fields.values()) and base["diagnostics"] == zero["diagnostics"]
    return {"passed": bool(identity and all(row["passed"] for row in results.values())),
            "arms": results, "zero_weight": {"passed": identity, "fields_exact": fields,
                                            "max_abs_diff": 0. if identity else None},
            "tolerance": TOL}


def measure_precision(returns, dates, *, segments=SEGMENTS):
    if not returns.index.equals(dates) or not np.isfinite(returns.to_numpy()).all():
        return {"decision": "INFERENCE_INSUFFICIENT", "reason": "paired dates or values missing"}
    parts = inference.segment_parts(returns, segments)
    folds = [{"start": a, "end": b, "days": len(part), "full_blocks": len(part) // BLOCK}
             for (a, b), part in zip(segments, parts, strict=True)]
    if sum(len(part) for part in parts) != len(dates) or any(f["full_blocks"] < MIN_BLOCKS for f in folds):
        return {"decision": "INFERENCE_INSUFFICIENT", "reason": "incomplete folds or too few full blocks",
                "folds": folds}
    # paired_controls forms candidate minus control. Negation lets the base
    # anchor both differences on one set of fold-local draws. The diagnostic
    # uses the unadjusted non-family slot in the existing API.
    result = inference.paired_controls(-returns, candidate="base", direct=["overlay"],
                                       placebos=["replacement_rm"], segments=segments,
                                       block=BLOCK, draws=DRAWS, seed=SEED)
    comparisons = result["comparisons"]
    output = {"decision": "INFERENCE_INSUFFICIENT", "folds": folds,
              "primary": comparisons.get("overlay"), "diagnostic": comparisons.get("replacement_rm"),
              "block_days": BLOCK, "draws": DRAWS, "seed": SEED, "simultaneous_family": ["overlay"],
              "reason": result["reason"]}
    for slot in ("primary", "diagnostic"):
        row = output[slot]
        if row is not None:
            row["one_sided_5pct_lower_bp"] = row["low_bp"]
            for fold in row["folds"].values():
                mean = fold["mean_bp"]
                fold["direction"] = ("positive" if mean > 0 else "negative" if mean < 0 else "zero"
                                     ) if mean is not None else "unavailable"
    if all(output[slot] and output[slot]["status"] == "evaluated"
           and output[slot]["days"] == len(dates) and output[slot]["draws_used"] == DRAWS
           for slot in ("primary", "diagnostic")):
        se = output["primary"]["se_block_bp"]
        output["decision"] = "PRECISION_SUFFICIENT" if se <= SE_LIMIT else "PRECISION_INSUFFICIENT"
    return output


def precheck(a2):
    require(a2.resolve() == A2.resolve(), "unexpected A2 directory")
    manifest = a2 / "SHA256SUMS"
    require(common.sha256_file(manifest) == A2_SHA, "A2 manifest hash differs")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(common.sha256_file(a2 / name) == expected, f"A2 artifact hash differs: {name}")
    registered = common.load(a2 / "prereg.json")
    require(common.sha256_file(a2 / "prereg.json") == (a2 / "prereg.sha256").read_text().strip(),
            "A2 prereg hash differs")
    require(registered["design"] == "risk_matched_replacement_v2"
            and registered["execution"] == asdict(PROFILE), "A2 execution profile differs")
    require(registered["window"] == ["2024-01-22", "2025-12-31"], "A2 development window differs")
    receipt = common.load(a2 / "summary.json")
    require(receipt["decision"] == "PRECISION_UNCERTAIN" and all(receipt["passed"].values())
            and receipt["archived_overlay_targets_exact"], "A2 contains a failed gate")
    for name, digest in {**registered["code"], **registered["additional_code"]}.items():
        require(common.sha256_file(common.ROOT / name) == digest, f"A2 source hash differs: {name}")
    require(registered["data"]["sha256"] == DATA_SHA and common.sha256_file(common.DATA) == DATA_SHA,
            "HDF5 hash differs")
    require(registered["eos_registration"]["sha256"] == DELISTING_SHA
            and common.sha256_file(DEFAULT_MANIFEST) == DELISTING_SHA, "delisting registry hash differs")

    grid = pd.read_csv(a2 / "schedule.csv", parse_dates=["signal", "entry", "exit"])
    require(grid.equals(schedule(*registered["window"])) and len(grid) == 235
            and grid.entry.iloc[0] == EXPECTED[0] and grid.exit.iloc[-1] == EXPECTED[-1],
            "A2 schedule differs")
    risks = pd.read_csv(a2 / "active_risk.csv", index_col="date", parse_dates=True)
    require(risks.index.equals(pd.DatetimeIndex(grid.signal))
            and int(risks.informative.sum()) == 183
            and int((~risks.informative).sum()) == 52, "A2 active risk calendar differs")
    registry = load_manifest()
    execution, lifecycle, reconciliation = (common.load(a2 / f"{key}.json")
                                             for key in ("execution", "lifecycle", "reconciliation"))
    require(execution["passed"] and reconciliation["passed"] and all(execution["identity"].values()),
            "A2 execution or reconciliation failed")
    require(execution["delisting_registry"] == {k: v.to_dict() for k, v in registry.items()}
            and lifecycle["eos"] == registry["EOSUSDT"].to_dict(), "EOS or FTM registration differs")
    profile = resolve_profile("perp_1d", registered["execution"])
    source = pd.read_parquet(a2 / "target_weights.parquet")
    return registered, grid, risks, registry, reconciliation, profile, source


def paired_daily(books, profile, grid, risks):
    ledgers = {name: books[name]["scenarios"]["all_costs"]["ledger"] for name in ARMS}
    returns = pd.DataFrame({name: ledger["return"] for name, ledger in ledgers.items()})
    components = {name: cash_components(ledger, profile.initial_equity)[1] for name, ledger in ledgers.items()}
    table = returns.add_prefix("return_")
    contributions = {}
    for name in ("overlay", "replacement_rm"):
        table[f"{name}_minus_base"] = returns[name] - returns["base"]
        delta = components[name] - components["base"]
        for column in delta:
            table[f"{name}_minus_base_{column}"] = delta[column]
        residual = (table[f"{name}_minus_base"] - delta.sum(axis=1)).abs().max()
        require(np.isfinite(residual) and residual <= TOL, "paired component decomposition failed")
        contributions[name] = {**(delta.mean() * inference.BP).to_dict(), "max_abs_diff": float(residual)}
    keys = pd.Series(grid.signal.to_numpy(), index=pd.DatetimeIndex(grid.entry))
    table["governing_signal"] = keys.reindex(table.index, method="ffill")
    table["governing_signal_informative"] = table.governing_signal.map(risks.informative)
    require(table.governing_signal_informative.notna().all(), "unassigned booking day")
    return table, returns, contributions


def save_book(out, arm, account):
    folder = out / arm
    folder.mkdir()
    book = account["scenarios"]["all_costs"]
    for key in ACCOUNT_FIELDS:
        book[key].to_parquet(folder / f"{key}.parquet")
    _dump(folder / "diagnostics.json", {"account_status": account["status"],
                                        "scenario_status": book["status"],
                                        "account": account["diagnostics"], "scenario": book["diagnostics"]})


def checkout_code():
    paths = sorted({str(Path(__file__).relative_to(common.ROOT)), "factor_common/backtest.py",
                    "factor_common/data_provider.py", "factor_common/funding.py", "factor_common/profiles.py",
                    "data/crypto_quant/delistings.py", "data/crypto_quant/store.py",
                    "data/crypto_quant/reader.py", "data/crypto_quant/panel.py",
                    "Reinforcement_Learning/dfq_v6/inference.py", "Reinforcement_Learning/dfq_v4/power.py",
                    *[name.split("::")[0] for name in TESTS]})
    return {name: common.sha256_file(common.ROOT / name) for name in paths}


def run(out, a2, summary, commands):
    test_cmd = [sys.executable, "-m", "pytest", "-q", *TESTS]
    commands.append({"command": shlex.join(test_cmd), "exit": None})
    with (out / "regression.log").open("x") as log:
        done = subprocess.run(test_cmd, cwd=common.ROOT, stdout=log, stderr=subprocess.STDOUT)
    commands[-1]["exit"] = done.returncode
    require(done.returncode == 0, "synthetic/contract regression failed")

    registered, grid, risks, registry, rec, profile, source = precheck(a2)
    code = checkout_code()
    paths = [Path(__file__), common.ROOT / "tests/test_dfq_real_return_measurement.py",
             common.ROOT / "tests/test_delisting_settlement.py", common.ROOT / "factor_common/backtest.py",
             common.ROOT / "Reinforcement_Learning/dfq_v6/inference.py",
             common.ROOT / "Reinforcement_Learning/dfq_v4/power.py"]
    findings = scan_future_leaks(paths)
    _dump(out / "static.json", {"paths": [str(p.relative_to(common.ROOT)) for p in paths], "hits": findings})
    require(not findings, "static scan failed")

    # Open only execution inputs, with a hard date bound. No account calculation
    # is invoked until after all input checks and the exclusive prereg receipt.
    provider = DataProvider(common.DATA, as_of=EXPECTED[-1])
    start, end = pd.Timestamp(registered["window"][0]), EXPECTED[-1]
    opens = provider.get_single_data("open", start=start, end=end)
    signals = pd.DatetimeIndex(grid.signal)
    targets = restore_targets(source, opens, signals)
    quality = provider.get_quality(start=start, end=end, symbols=opens.columns)
    events = provider.get_funding(start=start, end=end, symbols=opens.columns)
    require(opens.index.max() == end and (events.funding_time < (end + pd.Timedelta(days=1))
                                         .tz_localize("UTC")).all(), "execution inputs exceed the date bound")

    prereg = {"stage": "B0", "authorized_batches": 1, "a2_manifest_sha256": A2_SHA,
              "a2_prereg": common.file_receipt(a2 / "prereg.json"),
              "frozen_artifacts": {name: common.file_receipt(a2 / name) for name in (
                  "target_weights.parquet", "schedule.csv", "active_risk.csv", "lifecycle.json",
                  "execution.json", "reconciliation.json")},
              "hdf_sha256": DATA_SHA, "delisting_registry_sha256": DELISTING_SHA, "code": code,
              "profile": asdict(profile), "scenario_names": ["all_costs"], "strict_execution_prices": True,
              "arms": ARMS, "ledger_days": len(EXPECTED), "first": EXPECTED[0], "last": EXPECTED[-1],
              "primary": "overlay - base", "diagnostic": "replacement_rm - base",
              "include_non_informative": True, "segments": SEGMENTS, "block_days": BLOCK,
              "draws": DRAWS, "seed": SEED, "minimum_full_blocks_per_fold": MIN_BLOCKS,
              "alpha_one_sided": .05, "planning_power": .80, "target_bp_day": 2.,
              "plugin_se_limit_bp_day": SE_LIMIT, "phase_c_authorized": False,
              "mechanism_promotion_authorized": False, "synthetic_regression_exit": done.returncode}
    _dump(out / "prereg.json", prereg)
    (out / "prereg.sha256").write_text(common.sha256_file(out / "prereg.json") + "\n")
    _dump(out / "batch_started.json", {"authorized_attempt": 1, "phase": "B0", "no_rerun": True})
    summary["budget"]["return_measurement_runs"] = 1
    summary["decision"] = "LEDGER_INVALID"

    def persist(arm, account):
        summary["budget"]["return_ledgers"] += 1
        save_book(out, arm, account)

    books = execute_batch(targets, opens, events, quality, profile, registry, signals, on_completed=persist)
    audit = audit_batch(books, EXPECTED, profile, registry,
                        a2_settlements={arm: rec["arms"][arm]["settlements_by_symbol"] for arm in ARMS})
    _dump(out / "reconciliation.json", audit)
    require(audit["passed"], "ledger or reconciliation gate failed")
    require(checkout_code() == code and common.sha256_file(common.DATA) == DATA_SHA
            and common.sha256_file(DEFAULT_MANIFEST) == DELISTING_SHA, "execution source changed after freeze")
    paired, returns, contributions = paired_daily(books, profile, grid, risks)
    paired.to_parquet(out / "paired_daily.parquet")
    summary["decision"] = "INFERENCE_INSUFFICIENT"
    measured = measure_precision(returns, EXPECTED)
    measured["contributions_bp_day"] = contributions
    measured["non_informative_signal_days"] = int((~risks.informative).sum())
    measured["booking_days_governed_by_non_informative"] = int((~paired.governing_signal_informative).sum())
    _dump(out / "inference.json", measured)
    summary.update(decision=measured["decision"], paired_days=len(paired),
                   primary_se_block_bp=(measured.get("primary") or {}).get("se_block_bp"),
                   primary_plugin_se_limit_bp=SE_LIMIT, ledger_valid=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    command = shlex.join(["./.venv/bin/python", "-m", __spec__.name,
                          "--a2", str(args.a2), "--out", str(args.out)])
    summary = {"decision": "PRECHECK_INVALID", "stage": "B0",
               "budget": {"return_measurement_runs": 0, "return_ledgers": 0,
                          "future_ret_calculations": 0, "ic_calculations": 0,
                          "ppo_training_runs": 0, "return_2026_opens": 0}}
    commands = [{"command": command, "exit": None}]
    try:
        run(args.out, args.a2, summary, commands)
    except Exception as error:
        summary["error"] = str(error)
        (args.out / "error.log").write_text(traceback.format_exc())
    status = EXIT[summary["decision"]]
    commands[0]["exit"] = status
    (args.out / "commands.txt").write_text(
        "".join(f"[exit {row['exit']}] {row['command']}\n" for row in commands))
    _dump(args.out / "summary.json", summary)
    print(summary["decision"], args.out / "summary.json")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
