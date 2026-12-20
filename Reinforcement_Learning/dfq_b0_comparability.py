"""B0-R: reconcile frozen ledgers and their provenance without opening market data."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shlex
import sys

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v4.power import _aligned, _segment_draws, block_se, mde, power_for

ROOT = Path(__file__).resolve().parents[1]
MODULE = Path(__file__).resolve().relative_to(ROOT)
TEST = Path("tests/test_dfq_b0_comparability.py")
TEST_COMMAND = ("./.venv/bin/python -m pytest -q tests/test_dfq_b0_comparability.py "
                "tests/test_dfq_real_return_measurement.py tests/test_delisting_settlement.py")
MANIFESTS = {
    "a2": "85d8ab783599320f51593558a2a78c3b6680da30bce68a1b742abb0e528a1076",
    "b0": "9b8d4c74fce1adebb17468e1e8a3f4fc3fd105602e86ccb912784a949e500a39",
}
OLD_SHA = "c2f047b477d3ae0729b3b9b1a86ef464eda32c68b6e463e146e2156f23878731"
NEW_SHA = "ad2d8b9155554cb3f8049ac3456d7160f38f021c25f27fd0b5a1ed3074b6a7d9"
ARMS = ("base", "overlay", "replacement_rm", "zero")
COMPONENTS = {"price_pnl": 1, "funding_cashflow": 1, "fee": -1, "slippage": -1}
BP = 10_000
TOL = 1e-12
BUDGET = dict.fromkeys(("new_return_ledgers", "new_return_measurement_runs", "future_ret_calculations",
                        "ic_calculations", "ppo_training_runs", "return_2026_opens", "new_candidates"), 0)


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def dump(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def inventory(directory):
    require(directory.is_dir(), f"Missing archive {directory}")
    files = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink(), f"Unexpected archive symlink {path}")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = sha256(path)
    return files


def verify_manifest(directory, files, seal=None):
    if seal:
        require(files.get("SHA256SUMS") == seal, f"Manifest seal differs in {directory}")
    if "SHA256SUMS" not in files:
        return None
    expected = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("./")
        require(name not in expected, f"Duplicate checksum entry {name}")
        expected[name] = digest
    require(expected == {k: v for k, v in files.items() if k != "SHA256SUMS"},
            f"Manifest differs from archive bytes in {directory}")
    return len(expected)


def verify_source_map(expected):
    for name, digest in expected.items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and path.suffix in {".py", ".json"},
                f"Invalid source fingerprint path {name}")
        require(sha256(path) == digest, f"Source fingerprint differs for {name}")
    return len(expected)


def verify_inputs(paths, snapshots):
    manifests = {k: verify_manifest(p, snapshots[k], MANIFESTS.get(k)) for k, p in paths.items()}
    old, a2, b0 = (paths[k] for k in ("candspace", "a2", "b0"))
    old_reg, a2_reg, b0_reg = (load(p / "prereg.json") for p in (old, a2, b0))
    receipt = load(old / "registration_used.json")
    registration = json.dumps(old_reg["registration"], ensure_ascii=False, sort_keys=True).encode()
    require(hashlib.sha256(registration).hexdigest() == old_reg["digest"] == receipt["digest"],
            "Historical registration digest differs")
    require(old_reg["data_fingerprint"] == receipt["data"]
            and receipt["data"]["sha256"] == OLD_SHA, "Historical data receipt differs")
    for path in (a2, b0):
        require((path / "prereg.sha256").read_text().strip() == sha256(path / "prereg.json"),
                f"Preregistration hash differs in {path}")
    require(b0_reg["a2_manifest_sha256"] == snapshots["a2"]["SHA256SUMS"]
            and b0_reg["a2_prereg"]["sha256"] == snapshots["a2"]["prereg.json"]
            and all(snapshots["a2"].get(k) == v["sha256"] for k, v in b0_reg["frozen_artifacts"].items()),
            "B0 frozen A2 references differ")
    require(a2_reg["data"]["sha256"] == b0_reg["hdf_sha256"] == NEW_SHA, "A2/B0 data receipt differs")
    registry = ROOT / a2_reg["delisting_manifest"]["path"]
    registry_sha = b0_reg["delisting_registry_sha256"]
    require(a2_reg["delisting_manifest"]["sha256"] == registry_sha, "Registry receipts disagree")
    verify_source_map({str(registry.relative_to(ROOT)): registry_sha})
    code_counts = {"a2": verify_source_map(a2_reg["code"] | a2_reg["additional_code"]),
                   "b0": verify_source_map(b0_reg["code"]), "candspace": None}
    commands = {}
    for key, entry in (("a2", "--design risk_matched_replacement_v2"),
                       ("b0", "-m Reinforcement_Learning.dfq_real_return_measurement")):
        commands[key] = (paths[key] / "commands.txt").read_text()
        require(entry in commands[key], f"Unexpected archived command in {key}")
    commands["candspace"] = ("commands.txt absent; registration_used.json records the ledger read. "
                             "CLI subcommands are documented in the archived round's source.")
    historical_sources = (
        "Reinforcement_Learning/candspace_sample_2026_12_10/__main__.py",
        "Reinforcement_Learning/candspace_sample_2026_12_10/run.py",
        "Reinforcement_Learning/candspace_sample_2026_12_10/infer.py",
        "Reinforcement_Learning/dfq_v2/acceptance.py",
    )
    receipts = {"manifest_entries_verified": manifests, "preregistration_verified": True,
                "historical_source_current_checkout_sha256": {name: sha256(ROOT / name)
                                                              for name in historical_sources},
                "source_files_verified": code_counts, "registry_sha256": registry_sha,
                "historical_provenance_limit": "No original file manifest, command log or run-specific code hash map.",
                "archived_commands": commands}
    return old_reg, a2_reg, b0_reg, load(registry), receipts


def _date_keys(values, source):
    kind = pd.api.types.infer_dtype(values, skipna=True)
    require(not pd.isna(values).any(), f"{source}: null date keys")
    require(kind in {"date", "datetime", "datetime64", "string", "empty"},
            f"{source}: date keys must be dates or ISO 8601 strings")
    if kind == "string":
        pattern = r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
        require(values.str.fullmatch(pattern).all(), f"{source}: date keys must specify a complete ISO date")
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(values, format="ISO8601" if kind == "string" else None,
                                                errors="raise"), name="date")
    except (TypeError, ValueError) as exc:
        raise AuditError(f"{source}: invalid date keys ({exc})") from exc
    if dates.tz is not None:
        require(str(dates.tz) in {"UTC", "Etc/UTC", "GMT", "Etc/GMT"}, f"{source}: date keys must use UTC")
        dates = dates.tz_localize(None)
    require((dates == dates.normalize()).all(), f"{source}: date keys must be midnight UTC")
    require(not dates.has_duplicates, f"{source}: duplicate date keys")
    require(dates.is_monotonic_increasing, f"{source}: date keys are out of order")
    return dates


def dated(frame, expected, *, source="ledger"):
    """Validate the original daily keys and return a frame indexed by UTC date."""
    index_has_date = "date" in frame.index.names
    has_column = "date" in frame.columns
    require(not index_has_date or isinstance(frame.index, pd.DatetimeIndex),
            f"{source}: date index must be a single DatetimeIndex")
    require(has_column or index_has_date, f"{source}: missing date column or named DatetimeIndex")
    if has_column:
        require(isinstance(frame["date"], pd.Series), f"{source}: duplicate date columns")
        dates = _date_keys(frame["date"], f"{source} date column")
        if index_has_date:
            index_dates = _date_keys(frame.index, f"{source} date index")
            require((dates == index_dates).all(), f"{source}: conflicting column and index date keys")
    else:
        dates = _date_keys(frame.index, f"{source} date index")
    calendar = _date_keys(expected, "expected calendar")
    require(len(dates) == len(calendar) and (dates == calendar).all(),
            f"{source}: date keys differ from the expected calendar")
    return frame.drop(columns="date", errors="ignore").set_axis(calendar)


def max_error(series):
    values = np.asarray(series, dtype=float)
    require(np.isfinite(values).all(), "Nonfinite ledger value")
    return float(np.abs(values).max(initial=0))


def account_components(ledger, initial_equity, expected, *, source="ledger"):
    ledger = dated(ledger, expected, source=source)
    previous = ledger["equity"].shift(1, fill_value=initial_equity)
    require((previous > 0).all(), f"{source}: nonpositive opening equity")
    components = ledger[list(COMPONENTS)].mul(pd.Series(COMPONENTS)).div(previous, axis=0)
    require(max_error(components.sum(axis=1, skipna=False) - ledger["return"]) <= TOL,
            f"{source}: Cash components fail to tie to account return")
    require(max_error(ledger["equity"] / previous - 1 - ledger["return"]) <= TOL,
            f"{source}: equity fails to tie to account return")
    return components


def compare(old_pair, paired, old_books, new_books, expected, initial_equity):
    historical = dated(old_pair, expected, source="candspace/ledger/paired_ctrl_mom_e1-base_all_costs.csv")["diff"]
    frozen = dated(paired, expected, source="b0/paired_daily.parquet")
    expected = frozen.index
    comparison = pd.DataFrame(index=expected)
    for era, books, archived in (("old", old_books, historical), ("new", new_books, frozen["overlay_minus_base"])):
        components = {}
        for name in ("base", "overlay"):
            old_name = "ctrl_mom_e1" if name == "overlay" else name
            source = (f"candspace/ledger/pooled_is_{old_name}_long_short_all_costs.csv" if era == "old"
                      else f"b0/{name}/ledger.parquet")
            book = dated(books[name], expected, source=source)
            comparison[f"{era}_{name}"] = book["return"]
            components[name] = account_components(book, initial_equity, expected, source=source)
            for column in COMPONENTS:
                comparison[f"{era}_{name}_{column}"] = components[name][column]
        comparison[f"{era}_pair"] = comparison[f"{era}_overlay"] - comparison[f"{era}_base"]
        require(max_error(comparison[f"{era}_pair"] - archived) <= TOL, f"{era} saved pair does not reconcile")
        for column in COMPONENTS:
            difference = components["overlay"][column] - components["base"][column]
            comparison[f"{era}_pair_{column}"] = difference
            if era == "new":
                require(max_error(difference - frozen[f"overlay_minus_base_{column}"]) <= TOL,
                        f"Saved B0 pair component differs for {column}")
    comparison["new_minus_old"] = comparison["new_pair"] - comparison["old_pair"]
    for name in ("base", "overlay", "pair"):
        for component in COMPONENTS:
            comparison[f"new_minus_old_{name}_{component}"] = (
                comparison[f"new_{name}_{component}"] - comparison[f"old_{name}_{component}"])
    error = max_error(comparison[[f"new_minus_old_pair_{c}" for c in COMPONENTS]].sum(axis=1)
                      - comparison["new_minus_old"])
    require(error <= TOL, "Change in pair components fails to tie to change in pair return")
    comparison["new_minus_old_base"] = comparison["new_base"] - comparison["old_base"]
    comparison["new_minus_old_overlay"] = comparison["new_overlay"] - comparison["old_overlay"]
    comparison = comparison.join(comparison.mul(BP).add_suffix("_bp"))
    comparison["fold"] = [f"{day.year}H{1 if day.month <= 6 else 2}" for day in expected]
    return comparison, error


def settlement_sensitivity(orders, ledgers, profile, registry, expected):
    """Local derivative holding quantities, prior equity and all other cashflows fixed."""
    records = {row["symbol"]: row for row in registry["records"]}
    events = {}
    for arm, frame in orders.items():
        book = dated(ledgers[arm], expected, source=f"b0/{arm}/ledger.parquet")
        previous = book["equity"].shift(1, fill_value=profile["initial_equity"])
        for order in frame[frame["reason"].eq("contract_settlement")].itertuples(index=False):
            record = records[order.instrument]
            date = pd.Timestamp(order.date)
            require(order.status == "filled" and order.price == record["settlement_price"]
                    and date.strftime("%Y-%m-%d") == record["last_valid_date"],
                    f"b0/{arm}/orders.parquet: settlement order differs from registry for {order.instrument}")
            key = (order.instrument, date.strftime("%Y-%m-%d"))
            event = events.setdefault(key, {"instrument": key[0], "date": key[1], "proxy_price": order.price,
                                           "settlement_price_is_exchange_published":
                                               record["settlement_price_is_exchange_published"],
                                           "account_delta_bp_per_plus_1pct": dict.fromkeys(ARMS, 0.0)})
            rate = profile["fee_rate"] + profile["slippage"]
            quantity = -order.order_quantity
            delta = (quantity - abs(quantity) * rate) * (0.01 * order.price)
            event["account_delta_bp_per_plus_1pct"][arm] += delta / previous.loc[date] * BP
    for event in events.values():
        delta = event["account_delta_bp_per_plus_1pct"]
        event["pair_delta_bp_per_plus_1pct"] = {
            "overlay_minus_base": delta["overlay"] - delta["base"],
            "replacement_rm_minus_base": delta["replacement_rm"] - delta["base"],
            "zero_minus_base": delta["zero"] - delta["base"]}
    return list(events.values())


def read_b0(path, expected, paired, profile):
    ledgers, orders, operations = {}, {}, {}
    frames = {}
    frozen = dated(paired, expected, source=str(path / "paired_daily.parquet"))
    expected = frozen.index
    for arm in ARMS:
        directory = path / arm
        ledger, order, position, funding = [
            pd.read_parquet(directory / f"{name}.parquet") for name in ("ledger", "orders", "positions", "funding")]
        diagnostic = load(directory / "diagnostics.json")
        ledger_path = str(directory / "ledger.parquet")
        book = dated(ledger, expected, source=ledger_path)
        positions = dated(position, expected, source=str(directory / "positions.parquet"))
        require(max_error(book["return"] - frozen[f"return_{arm}"]) <= TOL,
                f"{ledger_path}: saved return differs from paired_daily.parquet")
        account_components(book, profile["initial_equity"], expected, source=ledger_path)
        failures = int(order["status"].ne("filled").sum())
        unresolved = int(funding["resolved"].ne(True).sum())
        require(pd.to_datetime(order["date"]).isin(expected).all()
                and pd.to_datetime(funding["funding_time"], utc=True).dt.tz_localize(None)
                .dt.normalize().isin(expected).all(), f"{directory}: out-of-window orders or funding rows")
        scenario = diagnostic["scenario"]
        require(diagnostic["account_status"] == diagnostic["scenario_status"] == "complete"
                and failures == unresolved == scenario["failed_orders"] == 0
                and len(order) == scenario["filled_orders"] and not scenario["final_quantities"]
                and max_error(positions.iloc[-1]) == 0, f"{directory}: B0 operational checks fail")
        funding_dates = pd.to_datetime(funding["funding_time"], utc=True).dt.tz_localize(None).dt.normalize()
        by_day = funding.groupby(funding_dates)["cashflow"].sum().reindex(expected, fill_value=0)
        require(max_error(by_day - book["funding_cashflow"]) <= TOL,
                f"{directory}: funding.parquet cash does not reconcile with ledger.parquet")
        if arm == "replacement_rm":
            difference = book["return"] - frozen["return_base"]
            require(max_error(difference - frozen["replacement_rm_minus_base"]) <= TOL,
                    f"{ledger_path}: replacement_rm saved pair does not reconcile with paired_daily.parquet")
        ledgers[arm], orders[arm] = book, order
        frames[arm] = (ledger, order, position, funding)
        operations[arm] = {"status": "complete", "order_rows": len(order), "position_days": len(position),
                           "funding_rows": len(funding), "failed_orders": failures,
                           "unresolved_funding": unresolved, "terminal_max_abs_qty": 0.0}
    require(all(l.equals(r) for l, r in zip(frames["base"], frames["zero"], strict=True)),
            "B0 base and zero archive tables differ")
    return ledgers, orders, operations


def comparison_stats(frame, old_reg, old_stat, new_reg, new_stat, error):
    old, new = frame["old_pair"], frame["new_pair"]
    segments = new_reg["segments"]
    block = new_reg["block_days"]
    old_calendar = _aligned(old, *old_reg["window"])
    draws = _segment_draws(old_calendar, old_reg["block_days"], new_reg["draws"],
                           np.random.default_rng(new_reg["seed"]))
    old_se = float(np.std(draws[np.isfinite(draws)], ddof=1) * BP)
    parts = [new.loc[start:end] for start, end in segments]
    new_se = block_se(parts, segments, block=block)["se_bp"]
    require(abs(old_se - old_stat["se_bp"]) < TOL and abs(new_se - new_stat["se_block_bp"]) < TOL,
            "Recomputed SE differs from the registered implementation")
    metrics = {
        "old_pair_mean_bp": float(old.mean() * BP), "new_pair_mean_bp": float(new.mean() * BP),
        "new_minus_old_mean_bp": float(frame["new_minus_old_bp"].mean()),
        "max_abs_daily_difference_bp": max_error(frame["new_minus_old_bp"]),
        "pair_correlation": float(old.corr(new)), "old_se_bp": old_se, "new_plugin_se_bp": new_se,
        **{f"{era}_{arm}_mean_bp": float(frame[f"{era}_{arm}_bp"].mean())
           for era in ("old", "new") for arm in ("base", "overlay")},
    }
    anchors = {
        "old_pair_mean_bp": 3.258018583, "new_pair_mean_bp": 2.019600,
        "new_minus_old_mean_bp": -1.238418522, "max_abs_daily_difference_bp": 297.242593,
        "pair_correlation": 0.803181603, "old_se_bp": 1.244889607, "new_plugin_se_bp": 1.258700,
        "old_base_mean_bp": 1.170820856, "new_base_mean_bp": 1.912712407,
        "old_overlay_mean_bp": 4.428839439, "new_overlay_mean_bp": 3.932312468,
    }
    anchor_errors = {k: {"anchor": v, "observed": metrics[k], "error": metrics[k] - v}
                     for k, v in anchors.items()}
    anchors_match = all(abs(r["error"]) <= 1e-6 for r in anchor_errors.values())
    folds = {}
    for fold, rows in frame.groupby("fold", sort=True):
        estimates = {}
        for era in ("old", "new"):
            mean = float(rows[f"{era}_pair_bp"].mean())
            estimates[era] = {"mean_bp": mean, "direction": "positive" if mean > 0 else "negative" if mean < 0 else "zero"}
        folds[fold] = {"days": len(rows), **estimates}
    largest = (frame.loc[frame["new_minus_old_bp"].abs().nlargest(20).index,
                         ["fold", "old_pair_bp", "new_pair_bp", "new_minus_old_bp",
                          "new_minus_old_base_bp", "new_minus_old_overlay_bp",
                          *[f"new_minus_old_pair_{c}_bp" for c in COMPONENTS]]]
               .reset_index().to_dict(orient="records"))
    for record in largest:
        record["date"] = record["date"].date().isoformat()
    dates = frame.index.strftime("%Y-%m-%d")
    digest = hashlib.sha256("\n".join(dates).encode()).hexdigest()
    require(digest == new_stat["paired_dates_sha256"], "B0 paired date key hash differs")
    return {
        "date_keys": {"first": dates[0], "last": dates[-1], "days": len(dates), "missing": 0,
                      "duplicates": 0, "keys_equal": True, "sha256": digest},
        "units": "Fraction of opening equity; bp columns multiply by 10,000. Fee and slippage contributions are signed.",
        "metrics": metrics, "old_daily_sd_bp": float(old.std(ddof=1) * BP),
        "new_daily_sd_bp": float(new.std(ddof=1) * BP),
        "old_se_method": "Archived contiguous 5-day bootstrap SD, reproduced without generating an interval.",
        "new_se_method": "Archived non-overlapping 5-day plug-in SE with four half-year segments.",
        "new_archived_bootstrap_se_bp": new_stat["se_boot_bp"],
        "delta_quantiles_bp": {str(q): float(frame["new_minus_old_bp"].quantile(q))
                               for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)},
        "folds": folds, "largest_20_dates": largest,
        "changes_bp_day": {arm: {
            "return": float(frame["new_minus_old_bp" if arm == "pair" else f"new_minus_old_{arm}_bp"].mean()),
            **{c: float(frame[f"new_minus_old_{arm}_{c}_bp"].mean()) for c in COMPONENTS},
        } for arm in ("base", "overlay", "pair")},
        "components_reconciliation_max_abs_error": error,
        "anchors_match": anchors_match, "anchor_recalculation": anchor_errors,
    }


def find_version_evidence(old_size):
    """Inventory by name and file size. No HDF file is opened or hashed."""
    size_matches, target_matches, hdf_paths, update_paths = [], [], [], []
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in {".git", ".venv", "__pycache__", "node_modules"}]
        for name in files:
            path = Path(directory) / name
            relative = path.relative_to(ROOT).as_posix()
            lower = relative.lower()
            if not path.is_symlink() and path.stat().st_size == old_size:
                size_matches.append(relative)
            if name.lower().endswith((".h5", ".hdf", ".hdf5", ".h5.bak", ".h5.gz")):
                hdf_paths.append(relative)
            if "candspace" in lower and name.endswith((".csv", ".parquet", ".pkl", ".feather", ".json")):
                if any(token in name.lower() for token in ("target", "position", "weight", "orders")):
                    target_matches.append(relative)
            if lower.startswith(("data/", "logs/", "daily_pipeline/")) and (
                "manifest" in name.lower() or "receipt" in name.lower() or "update" in name.lower()
            ) and path.suffix in {".json", ".log", ".txt", ".md", ".jsonl"}:
                update_paths.append(relative)
    matching_metadata = []
    for name in update_paths:
        if OLD_SHA in (ROOT / name).read_text(errors="replace"):
            matching_metadata.append(name)
    return {"exact_historical_byte_count_candidates": sorted(size_matches),
            "candspace_target_filename_candidates": sorted(target_matches),
            "hdf_like_paths_metadata_only": sorted(hdf_paths),
            "update_manifest_or_receipt_paths_by_name": sorted(update_paths),
            "update_metadata_with_old_fingerprint": sorted(matching_metadata)}


def attribution(old_reg, a2_reg, new_reg, old_window, a2_summary, support, lifecycle, sensitivity, changes, provenance):
    old = old_reg["registration"]
    version_search = find_version_evidence(old_reg["data_fingerprint"]["bytes"])
    audit = ROOT / "Reinforcement_Learning/audits"
    coverage = load(audit / "candspace_sample_2026-12-10/gates.json")["coverage"]
    context = load(audit / "candspace_2026-12-10/data/summary.json")["fingerprints"]
    require(context["data"]["sha256"] == OLD_SHA, "Historical corroborating data receipt differs")
    # The earlier candspace audit is from another round. Preserve its reported code
    # map as context instead of using it as a run-specific sample-round code seal.
    scheduled = support.loc[support["scheduled"]]
    require(len(scheduled) == a2_summary["scheduled_days"]
            and int(scheduled["pass"].sum()) == a2_summary["passing_support_days"],
            "A2 support table differs from summary")
    return {
        **provenance,
        "target_level_reconciliation_possible": False,
        "field_vintage_reconciliation_possible": False,
        "field_first_publication_and_revision_history": "UNVERIFIED",
        "version_search": version_search,
        "causal_attribution_complete": False,
        "causes": {
            "hdf5_version": {
                "status": "Different byte identities confirmed by archived receipts; changed fields and return contribution unverified.",
                "historical": old_reg["data_fingerprint"], "b0_sha256": new_reg["hdf_sha256"],
                "earlier_candspace_audit_fingerprints": context,
                "current_hdf5_content_opened": False,
            },
            "pit_quality_common_support": {
                "status": "Gate/construction differences documented; historical per-key masks unverified.",
                "old_accounting": old["accounting"], "old_min_coverage": old["min_coverage"],
                "old_eligible_coin_days": old_window["eligible_coin_days"],
                "old_fixture_coverage": coverage["candidates"]["ctrl_mom_e1"],
                "a2_scheduled_days": len(scheduled), "a2_passing_support_days": int(scheduled["pass"].sum()),
                "a2_scheduled_min_support_share": float(scheduled["fraction"].min()),
                "a2_min_pit_fraction": a2_reg["min_pit_fraction"],
            },
            "scores_and_target_weights": {
                "status": "Different support/scoring/order paths; realized historical score and target deltas unverified.",
                "old_base_members": old_window["base_members"], "old_overlay_weight": old["weight"],
                "a2_overlay_weight": a2_reg["overlay_weight"],
                "a2_exact_overlay_comparison": a2_reg["original_target_receipt"],
                "historical_targets_saved_in_sample_archive": False,
            },
            "execution_and_placeholders": {
                "status": "Policy difference confirmed. Historical per-order impacts unverified.",
                "old_strict_execution_prices": False, "b0_strict_execution_prices": new_reg["strict_execution_prices"],
                "old_execution_source": "Reinforcement_Learning/dfq_v2/acceptance.py::_accounts",
                "b0_profile": new_reg["profile"], "b0_execution_source": "B0 prereg and complete order/funding archives",
            },
            "delistings_and_valuation_proxy": {
                "status": "B0 proxy settlements confirmed. Historical per-order prices unverified.",
                "a2_lifecycle": lifecycle, "proxy_sensitivity": sensitivity,
                "sensitivity_assumption": "Same-day mechanical effect only. Holds quantities, opening equity, "
                                          "marks and funding fixed; includes proportional fees and slippage. "
                                          "A 1% decrease reverses the reported sign.",
            },
            "inference": {
                "status": "May change SE and intervals. Cannot change saved daily returns or their arithmetic mean.",
                "historical": "One contiguous segment, 18-member family; archived SE is bootstrap SD.",
                "b0": "Four independent resampling segments, one primary family member, non-overlapping plug-in SE gate.",
            },
            "unexplained_residual": {
                "status": "Causal shares remain unidentified. Accounting components alone do not identify sources.",
                "observed_change_by_accounting_component_bp_day": changes,
            },
        },
    }


def precision_and_gate(stats, reg, inference):
    se = stats["metrics"]["new_plugin_se_bp"]
    target = reg["plugin_se_limit_bp_day"]
    days = stats["date_keys"]["days"]
    target_effect = reg["target_bp_day"]
    detectable = mde(se, alpha=reg["alpha_one_sided"], power=reg["planning_power"])["mde_bp"]
    power = power_for(target_effect, se, alpha=reg["alpha_one_sided"])["detect_vs_zero"]
    require(abs(detectable - inference["primary"]["mde_bp"]) <= TOL
            and abs(power - inference["primary"]["power"]["detect_zero_at_target"]) <= TOL,
            "MDE or planning power differs from B0")
    extrapolated = days * (detectable / target_effect) ** 2
    exact_gate = days * (se / target) ** 2
    precision = {
        "b0_decision": "PRECISION_INSUFFICIENT", "days": days,
        "non_informative_booking_days_retained": inference["booking_days_governed_by_non_informative"],
        "current_plugin_se_bp_day": se, "target_plugin_se_bp_day": target,
        "historical_bootstrap_se_bp_day": stats["metrics"]["old_se_bp"],
        "required_relative_se_reduction": 1 - target / se,
        "required_relative_variance_reduction": 1 - (target / se) ** 2,
        "mde_bp_day": detectable, "power_for_plus_2_bp_day_against_zero": power,
        "total_days_for_80pct_power_at_plus_2": math.ceil(extrapolated),
        "additional_days_for_80pct_power_at_plus_2": math.ceil(extrapolated) - days,
        "total_days_for_exact_rounded_se_gate": math.ceil(exact_gate),
        "additional_days_for_exact_rounded_se_gate": math.ceil(exact_gate) - days,
        "assumption": "Same daily dispersion and dependence. MDE-based planning and the exact rounded SE threshold differ slightly.",
        "prohibited": [
            "Scan block lengths and select a favorable result", "Drop the 156 non-informative booking days",
            "Use informative-only samples", "Change the bootstrap to pass", "Scale the effect and SE by the same weight",
            "Restore old execution or data semantics to revise B0", "Open 2026 to add observations",
            "Pool the overlapping development ledgers as independent observations",
        ],
    }
    gate = {
        "b1_authorized": False, "phase_c_authorized": False, "measurement_2026_authorized": False,
        "new_mechanism_selected": False, "ready_to_design_label_free_preflight_protocol": True,
        "ready_to_run_new_preflight_or_measurement": False,
        "before_b1_requires_separate_registration": [
            "Mechanism ID, formula, direction, rival explanation and source/data fingerprints",
            "All 2024–2025 label exposure and selection history",
            "Common support, strict executable opens, risk matching, costs and cutoff rules",
            "Precision rationale independent of B0 hindsight, with expected plug-in SE <= 0.804 bp/day",
            "One real ledger batch, minimum necessary arms, and one primary contrast",
            "Separate decisions on precision, return hurdle, and candidate promotion",
            "Without a genuinely unexposed window, call it development evidence or a fixed-design historical test",
        ],
        "inference": {"block_days": 5, "draws": 10000, "seed": 20261210, "synchronized_within_fold": True},
        "ctrl_mom_e1": "Exposed measurement fixture only; no promotion based on the point estimate.",
        "replacement_rm": "Diagnostic only; no amplification, reweighting or refitting.",
    }
    return precision, gate


def scan_sources():
    paths = [MODULE, TEST]
    validator = runpy.run_path(str(ROOT / "factor_common/validation.py"))
    findings = validator["scan_future_leaks"]([ROOT / path for path in paths])
    banned = {"run_backtest", "run_target_backtest", "Stage", "DataProvider", "PPO",
              "read_hdf", "HDFStore", "target_account", "execute_batch"}
    tree = ast.parse((ROOT / MODULE).read_text())
    forbidden = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            if name in banned:
                forbidden.append({"line": node.lineno, "call": name})
    return {"files": [str(p) for p in paths], "future_leak_findings": findings, "forbidden_calls": forbidden,
            "clean": not (findings or forbidden), "dynamic_cutoff": "NOT_APPLICABLE",
            "dynamic_cutoff_reason": "Only archived observations and accounting algebra; no factors are computed."}


def write_report(out, decision, stats, sources, precision, gate, before):
    m = stats["metrics"]
    changes = stats["changes_bp_day"]["pair"]
    folds = stats["folds"]
    largest = stats["largest_20_dates"][0]
    lines = [
        "# B0-R 历史可比性审计",
        "",
        f"裁决 **{decision}**。B0 裁决仍为 **PRECISION_INSUFFICIENT**。",
        "",
        f"新旧账本逐日日期键相同，覆盖 {stats['date_keys']['first']} 至 {stats['date_keys']['last']}，共 "
        f"{stats['date_keys']['days']} 日。历史配对 {m['old_pair_mean_bp']:+.6f}，B0 "
        f"{m['new_pair_mean_bp']:+.6f}，差 {m['new_minus_old_mean_bp']:+.6f} bp/日。"
        f"逐日相关 {m['pair_correlation']:.9f}，最大绝对差 {m['max_abs_daily_difference_bp']:.6f} bp"
        f"（{largest['date']}）。B0 原登记 90% 区间为 [−0.023760, +4.295730] bp/日。"
        "B0 replacement_rm−base 为 −2.577974 bp/日，原区间 [−4.430864, −0.711239]。",
        "",
        f"基础臂由 {m['old_base_mean_bp']:+.6f} 变为 {m['new_base_mean_bp']:+.6f} bp/日。"
        f"叠加臂由 {m['old_overlay_mean_bp']:+.6f} 变为 {m['new_overlay_mean_bp']:+.6f} bp/日。",
        "",
        "| 折 | 日期数 | 历史配对 bp/日 | B0 配对 bp/日 |",
        "|---|---:|---:|---:|",
        *[f"| {fold} | {row['days']} | {row['old']['mean_bp']:+.6f} | {row['new']['mean_bp']:+.6f} |"
          for fold, row in folds.items()],
        "",
        f"配对差的账簿分解为价格盈亏 {changes['price_pnl']:+.6f}、资金费 "
        f"{changes['funding_cashflow']:+.6f}、手续费 {changes['fee']:+.6f}、滑点 "
        f"{changes['slippage']:+.6f} bp/日。逐日分解最大对账误差 "
        f"{stats['components_reconciliation_max_abs_error']:.3g}（收益原单位）。",
        "",
        "存档指纹证实 HDF5 版本不同。历史按 PIT Top50 和覆盖门执行，B0 使用 A2 的共同支持权重"
        "及严格可成交开盘。A2 的 overlay 权重恒等依据是 A v2 目标归档。历史原始目标持仓、"
        "可核验的旧行情快照及逐字段首次发布与修订历史均未找到或未验证。"
        "已量化的价格及费用变化无法再拆为各设计因素的因果贡献。",
        "",
        "结算代理上调 1% 的当日影响如下。金额按各臂期初权益归一，以 bp 表示，持仓、估值和资金费固定。",
        "",
        "| 合约 | 日期 | base | overlay | replacement_rm | zero | overlay−base | replacement_rm−base |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for event in sources["causes"]["delistings_and_valuation_proxy"]["proxy_sensitivity"]:
        values = [event["account_delta_bp_per_plus_1pct"][arm] for arm in ARMS]
        pairs = event["pair_delta_bp_per_plus_1pct"]
        values.extend(pairs[k] for k in ("overlay_minus_base", "replacement_rm_minus_base"))
        lines.append(f"| {event['instrument']} | {event['date']} | " +
                     " | ".join(f"{x:+.6f}" for x in values) + " |")
    lines += [
        "",
        f"历史自助法 SE {m['old_se_bp']:.6f} bp/日，B0 插件 SE {m['new_plugin_se_bp']:.6f} bp/日，"
        f"门限 {precision['target_plugin_se_bp_day']:.3f}。达到门限需要 SE 下降 "
        f"{precision['required_relative_se_reduction']:.1%}、方差下降 "
        f"{precision['required_relative_variance_reduction']:.1%}。保持当前分布和依赖结构时，"
        f"+2 bp/日的 80% 功效规划约需 {precision['total_days_for_80pct_power_at_plus_2']:,} 日"
        f"（新增 {precision['additional_days_for_80pct_power_at_plus_2']:,} 日）。"
        f"当前 MDE {precision['mde_bp_day']:.6f}，规划功效 "
        f"{precision['power_for_plus_2_bp_day_against_zero']:.2%}。保留全部 156 个关联账本日。",
        "",
        "现有材料可用于设计下一轮无标签预检协议。具体机制和独立精度依据仍待另行预登记。"
        "B1、阶段 C 和 2026 测量均未授权。",
        "",
        "动态 cutoff 为 NOT_APPLICABLE，本轮仅核对归档。三个目录的文件字节前后 SHA-256 一致"
        f"（candspace {len(before['candspace'])}、A2 {len(before['a2'])}、B0 {len(before['b0'])}）。"
        "历史目录缺独立 SHA256SUMS、原命令日志和当轮源码哈希表。历史设计摘要及数据访问收据已核验。",
        "",
        "预算七项均为零。命令、测试结果、逐日对账及下一轮门禁见本目录对应文件。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def execute(paths, out):
    before = {}
    step, affected = "input_inventory", list(paths.values())
    try:
        before = {k: inventory(p) for k, p in paths.items()}
        step = "verify_input_manifests_and_source_fingerprints"
        old_reg, a2_reg, new_reg, registry, provenance = verify_inputs(paths, before)
        step, affected = "static_scan", [MODULE, TEST]
        static = scan_sources()
        dump(out / "static.json", static)
        require(static["clean"], "Static audit failed")
        old, a2, b0 = (paths[k] for k in ("candspace", "a2", "b0"))
        step, affected = "verify_calendar_and_historical_receipts", [
            b0 / "prereg.json", b0 / "summary.json", b0 / "inference.json",
            old / "ledger/window.json", old / "inference.json"]
        new_summary = load(b0 / "summary.json")
        require(new_summary["decision"] == "PRECISION_INSUFFICIENT" and new_summary["ledger_valid"],
                "Unexpected B0 decision or validity")
        inference = load(b0 / "inference.json")
        require(new_reg["scenario_names"] == ["all_costs"] and new_reg["strict_execution_prices"] is True
                and inference["booking_days_governed_by_non_informative"] == 156,
                "B0 execution or non-informative retention receipt differs")
        expected = pd.date_range("2024-01-25", "2025-12-30", name="date")
        require(len(expected) == new_reg["ledger_days"] == new_summary["paired_days"]
                and str(expected[0].isoformat()) == new_reg["first"]
                and str(expected[-1].isoformat()) == new_reg["last"], "B0 registered calendar differs")
        old_window = load(old / "ledger/window.json")
        require(all(old_window["account_status"][key] == "complete" for key in ("base", "ctrl_mom_e1")),
                "Historical account did not complete")
        old_stat = load(old / "inference.json")["candidates"]["ctrl_mom_e1"]
        step, affected = "read_paired_daily", [b0 / "paired_daily.parquet"]
        paired = pd.read_parquet(b0 / "paired_daily.parquet")
        require(int(paired["governing_signal_informative"].eq(False).sum()) == 156, "B0 retention differs")
        old_pair_path = old / "ledger/paired_ctrl_mom_e1-base_all_costs.csv"
        old_book_paths = {arm: old / f"ledger/pooled_is_{name}_long_short_all_costs.csv"
                          for arm, name in (("base", "base"), ("overlay", "ctrl_mom_e1"))}
        step, affected = "read_historical_csv", [old_pair_path, *old_book_paths.values()]
        old_pair = pd.read_csv(old_pair_path, float_precision="round_trip")
        old_books = {arm: pd.read_csv(file, float_precision="round_trip") for arm, file in old_book_paths.items()}
        step, affected = "read_and_reconcile_b0", [
            b0 / "paired_daily.parquet", *(b0 / arm / f"{table}.parquet" for arm in ARMS
                                          for table in ("ledger", "positions", "orders", "funding")),
            *(b0 / arm / "diagnostics.json" for arm in ARMS)]
        books, orders, operations = read_b0(b0, expected, paired, new_reg["profile"])
        step, affected = "compare_daily_returns_and_components", [
            old_pair_path, *old_book_paths.values(), b0 / "paired_daily.parquet",
            *(b0 / arm / "ledger.parquet" for arm in ("base", "overlay"))]
        frame, error = compare(old_pair, paired, old_books, books, expected, new_reg["profile"]["initial_equity"])
        step, affected = "recompute_registered_anchors_and_precision", [
            old / "prereg.json", old / "inference.json", b0 / "prereg.json", b0 / "inference.json"]
        stats = comparison_stats(frame, old_reg["registration"], old_stat, new_reg, inference["primary"], error)
        precision, gate = precision_and_gate(stats, new_reg, inference)
        step, affected = "settlement_sensitivity", [
            ROOT / a2_reg["delisting_manifest"]["path"],
            *(b0 / arm / f"{table}.parquet" for arm in ARMS for table in ("ledger", "orders"))]
        sensitivity = settlement_sensitivity(orders, books, new_reg["profile"], registry, expected)
        step, affected = "attribute_archive_differences", [
            old / "ledger/window.json", a2 / "summary.json", a2 / "support_days.csv", a2 / "lifecycle.json",
            ROOT / "Reinforcement_Learning/audits/candspace_sample_2026-12-10/gates.json",
            ROOT / "Reinforcement_Learning/audits/candspace_2026-12-10/data/summary.json"]
        sources = attribution(old_reg, a2_reg, new_reg, old_window, load(a2 / "summary.json"),
                              pd.read_csv(a2 / "support_days.csv"), load(a2 / "lifecycle.json"),
                              sensitivity,
                              stats["changes_bp_day"], provenance)
        decision = "COMPARABILITY_PARTIAL" if stats["anchors_match"] else "COMPARABILITY_UNRESOLVED"
        if decision == "COMPARABILITY_UNRESOLVED":
            gate["ready_to_design_label_free_preflight_protocol"] = False
        step, affected = "write_audit_outputs", [out]
        frame.to_parquet(out / "comparison.parquet")
        for name, data in (("comparison", stats), ("attribution", sources), ("precision_plan", precision),
                           ("next_measurement_gate", gate)):
            dump(out / f"{name}.json", data)
        summary = {"decision": decision, "b0_decision": new_summary["decision"], "budget": BUDGET,
                   "b0_operations": operations, "paired_days": len(frame), "phase_b1_authorized": False,
                   "phase_c_authorized": False}
        write_report(out, decision, stats, sources, precision, gate, before)
    except Exception as exc:
        summary = {"decision": "AUDIT_INVALID", "budget": BUDGET, "error": f"{type(exc).__name__}: {exc}",
                   "failed_step": step, "affected_paths": [str(path) for path in affected]}
    try:
        after = {k: inventory(p) for k, p in paths.items()}
        unchanged = before == after
        dump(out / "input_integrity.json", {"before": before, "after": after, "unchanged": unchanged})
        require(unchanged, "Input archive inventory changed or could not be completed")
        summary["input_archives_unchanged"] = True
    except Exception as exc:
        summary.update(decision="AUDIT_INVALID", input_integrity_error=str(exc),
                       input_integrity_failed_step="verify_input_inventory_after_run",
                       input_integrity_affected_paths=[str(path) for path in paths.values()])
    if summary["decision"] == "AUDIT_INVALID":
        (out / "REPORT.md").write_text("# B0-R 审计停止\n\n" + json.dumps(summary, ensure_ascii=False) + "\n")
    dump(out / "summary.json", summary)
    return 0 if summary["decision"] == "COMPARABILITY_PARTIAL" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candspace", "a2", "b0", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    paths = {k: getattr(args, k).resolve() for k in ("candspace", "a2", "b0")}
    require(not any(out.is_relative_to(p) or p.is_relative_to(out) for p in paths.values()),
            "Output must be independent of the frozen inputs")
    env_log = os.environ.get("DFQ_B0R_REGRESSION_LOG")
    out.mkdir(parents=True, exist_ok=False)
    if env_log:
        (out / "regression.log").write_bytes(Path(env_log).read_bytes())
    status = execute(paths, out)
    command = shlex.join(["./.venv/bin/python", "-m", "Reinforcement_Learning.dfq_b0_comparability", *sys.argv[1:]])
    test_command = f"[exit 0] {TEST_COMMAND}\n" if env_log else ""
    (out / "commands.txt").write_text(test_command + f"[exit {status}] {command}\n")
    (out / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in inventory(out).items()))
    print((out / "summary.json").read_text(), end="")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
