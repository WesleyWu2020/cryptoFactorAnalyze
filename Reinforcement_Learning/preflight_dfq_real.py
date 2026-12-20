"""Phase A only: frozen DFQ fixtures on real coin-days, with no return labels."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shlex
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from data.crypto_quant.delistings import (
    DEFAULT_MANIFEST, Delisting, DelistingError, load_manifest, settlement_panel, verify_manifest,
)
from data.crypto_quant.universe import HISTORICAL_CONTRACT_END_DATES
from factor_common.profiles import resolve_profile
from factor_common.validation import scan_future_leaks
from factor_common.value_engine import _quality_mask_from_frame

from .candspace_2026_12_10 import panels
from .candspace_sample_2026_12_10 import common as fixture, gates
from .dfq_preflight_costs import cost_dry_run, reconcile_cost_run
from .dfq_v2 import grammar2
from .dfq_v6 import common, gate, lookahead
from .market import frame_hash
from .preflight_dfq_measurement import (
    EXECUTION, OVERLAY_WEIGHT, RISK_DAYS, active_risk, common_scores, risk_covariance, risk_gate,
)

CUTOFFS = (*gate.REQUIRED_CUTOFFS, "2024-12-31", "2025-06-30")
TOLERANCE = 1e-10
PROFILE = resolve_profile("perp_1d", {**EXECUTION, "anchor_date": "2024-01-01"})
REGISTRATION = fixture.RUNS / "prereg.json"
REGISTRATION_SHA = "207bee7b4a44b4c483cccc0588a2fc78669284d87573572a3c95722bf78722bb"
SKILL_PATH = common.ROOT / "reference/factor-mine/SKILL.md"
SKILL_SHA = "9ce7eb6e2df71ecac451a61026c00d63ce499150f974a8a07223ee8444a69aeb"
BUDGET = {"label_looks": 0, "return_ledgers": 0, "ppo_training_runs": 0, "opened_2026": False}
FIXED_OVERLAY = "fixed_overlay_v1"
RISK_MATCHED = "risk_matched_replacement_v2"
A2_BUDGET = {**BUDGET, "future_ret_calculations": 0, "ic_calculations": 0,
             "nav_or_equity_ledgers": 0, "return_2026_opens": 0}
RISK_TOLERANCE = 1e-12
MIN_INFORMATIVE_PER_FOLD = 10
FOLDS = {
    "2024H1": ("2024-01-01", "2024-06-30"),
    "2024H2": ("2024-07-01", "2024-12-31"),
    "2025H1": ("2025-01-01", "2025-06-30"),
    "2025H2": ("2025-07-01", "2025-12-31"),
}
V1_EXECUTION = fixture.RUNS.parent / "dfq_real_preflight_2026-12-11_v2" / "execution.json"
V1_EXECUTION_SHA = "6e2971b18797ec851d9916e539d831a8c3368befac5c6488f31445236679ffea"
V1_TARGETS = V1_EXECUTION.with_name("target_weights.parquet")
V1_TARGETS_SHA = "fe02f3f12a0e5b1726b6641c6c955c25c188abb11ba3f95824842e4cb55166b2"
SCAN_FILES = (
    "Reinforcement_Learning/preflight_dfq_real.py",
    "Reinforcement_Learning/dfq_preflight_costs.py",
    "Reinforcement_Learning/dfq_preflight_calibration.py",
    "Reinforcement_Learning/preflight_dfq_measurement.py",
    "Reinforcement_Learning/candspace_2026_12_10/common.py",
    "Reinforcement_Learning/candspace_2026_12_10/panels.py",
    "Reinforcement_Learning/candspace_sample_2026_12_10/common.py",
    "Reinforcement_Learning/candspace_sample_2026_12_10/gates.py",
    "Reinforcement_Learning/dfq_v2/grammar2.py",
    "Reinforcement_Learning/dfq_v2/variants.py",
    "Reinforcement_Learning/dfq_v2/windows.py",
    "Reinforcement_Learning/dfq_v6/common.py",
    "Reinforcement_Learning/dfq_v6/gate.py",
    "Reinforcement_Learning/dfq_v6/inference.py",
    "Reinforcement_Learning/dfq_v6/lookahead.py",
    "Reinforcement_Learning/grammar.py",
    "Reinforcement_Learning/market.py",
    "Reinforcement_Learning/pool.py",
    "Genetic_Algorithm/operators.py",
    "factor_common/backtest.py",
    "factor_common/data_provider.py",
    "factor_common/funding.py",
    "factor_common/grouping.py",
    "factor_common/profiles.py",
    "factor_common/validation.py",
    "factor_common/value_engine.py",
    "data/crypto_quant/panel.py",
    "data/crypto_quant/delistings.py",
    "data/crypto_quant/reader.py",
    "data/crypto_quant/schemas.py",
    "data/crypto_quant/store.py",
    "data/crypto_quant/universe.py",
)
A2_SCAN_FILES = (*SCAN_FILES, "tests/test_dfq_real_preflight.py",
                 "tests/test_dfq_real_preflight_a2.py", "factor_common/labels.py")


class DesignStop(ValueError):
    def __init__(self, decision, message):
        super().__init__(message)
        self.decision = decision


def match_replacement(base, overlay, replacement, covariance, *, gross_limit):
    """Match the diagnostic replacement to the unchanged overlay's active risk."""
    def risk(delta):
        squared = float(delta @ covariance @ delta)
        if not np.isfinite(squared) or squared < 0.:
            raise DesignStop("RISK_NUMERIC_INVALID", "invalid active risk variance")
        return float(np.sqrt(squared))

    delta_o, delta_r = overlay - base, replacement - base
    r_o, r_r = risk(delta_o), risk(delta_r)
    scale, ratio = 0., None
    if r_o == 0.:
        if np.abs(delta_o).max(initial=0.) > RISK_TOLERANCE:
            raise DesignStop("RISK_NUMERIC_INVALID", "zero overlay risk has nonzero active weights")
        matched = base.copy()
    elif r_o > r_r:
        raise DesignStop("PRIMARY_ESTIMAND_CHANGED", f"overlay risk {r_o:.17g} exceeds replacement risk {r_r:.17g}")
    else:
        scale = r_o / r_r
        if not 0. < scale <= 1.:
            raise DesignStop("RISK_NUMERIC_INVALID", "invalid convex shrinkage scale")
        matched = base + scale * delta_r
    recomputed = risk(matched - base)
    if r_o > 0.:
        if recomputed == 0.:
            raise DesignStop("RISK_NUMERIC_INVALID", "positive overlay risk matched to zero")
        ratio = r_o / recomputed
    gross_o, gross_rm = float(np.abs(overlay).sum()), float(np.abs(matched).sum())
    net_o, net_rm = float(overlay.sum()), float(matched.sum())
    exposure_ok = (max(abs(net_o), abs(net_rm)) <= RISK_TOLERANCE
                   and max(gross_o, gross_rm) <= gross_limit + RISK_TOLERANCE)
    detail = {"informative": r_o > 0., "scale": scale, "overlay": r_o,
              "replacement_original": r_r, "replacement_rm": recomputed, "ratio": ratio,
              "risk_difference": abs(recomputed - r_o), "overlay_net": net_o,
              "replacement_rm_net": net_rm, "overlay_gross": gross_o,
              "replacement_rm_gross": gross_rm, "exposure_ok": exposure_ok}
    return matched, detail


def risk_matched_targets(full, dates):
    original = full["targets"]
    result = original["base"].loc[dates].copy()
    rows = []
    for day, support in full["support"].loc[dates].iterrows():
        symbols = support.index[support]
        covariance = risk_covariance(full["history"], day, symbols)
        if covariance is None:
            raise DesignStop("DESIGN_NOT_COMPARABLE", f"{day.date()}: missing common risk covariance")
        if any(weights.loc[day, ~support].ne(0.).any() for weights in original.values()):
            raise DesignStop("IMPLEMENTATION_INVALID", f"{day.date()}: target outside common support")
        vectors = [original[name].loc[day, symbols].to_numpy()
                   for name in ("base", "overlay", "replacement")]
        try:
            matched, detail = match_replacement(*vectors, covariance, gross_limit=PROFILE.gross_exposure)
        except DesignStop as exc:
            raise DesignStop(exc.decision, f"{day.date()}: {exc}") from exc
        result.loc[day, symbols] = matched
        rows.append(detail)
    targets = {"base": original["base"], "overlay": original["overlay"],
               "replacement_rm": result, "zero": original["zero"]}
    return {**full, "targets": targets, "risk_matched": pd.DataFrame(rows, index=dates)}


def risk_match_checks(metrics):
    info = metrics.loc[metrics.informative]
    folds = {name: int(metrics.loc[start:end, "informative"].sum())
             for name, (start, end) in FOLDS.items()}
    rms = float(np.sqrt(info.overlay.pow(2).mean() / info.replacement_rm.pow(2).mean())) if len(info) else None
    maximum = float(info.risk_difference.max()) if len(info) else None
    return {"informative": len(info), "non_informative": len(metrics) - len(info),
            "informative_by_fold": folds, "rms_ratio": rms, "max_abs_risk_diff": maximum,
            "overlay_gross_max": float(metrics.overlay_gross.max()),
            "replacement_rm_gross_max": float(metrics.replacement_rm_gross.max()),
            "overlay_abs_net_max": float(metrics.overlay_net.abs().max()),
            "replacement_rm_abs_net_max": float(metrics.replacement_rm_net.abs().max()),
            "passed": bool(rms is not None and .8 <= rms <= 1.25
                           and maximum <= RISK_TOLERANCE and metrics.exposure_ok.all()
                           and all(count >= MIN_INFORMATIVE_PER_FOLD for count in folds.values()))}


def _dump(path, payload):
    def encode(value):
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return pd.Timestamp(value).isoformat()
        return common._json_default(value)

    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, default=encode, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def schedule(start, maturity, *, anchor=PROFILE.anchor_date):
    signals = pd.date_range(start, maturity, name="signal")
    entry = signals + pd.Timedelta(days=PROFILE.signal_delay_days)
    exit_day = entry + pd.Timedelta(days=PROFILE.rebalance_days)
    keep = ((entry - pd.Timestamp(anchor)).days % PROFILE.rebalance_days == 0
            ) & (exit_day <= pd.Timestamp(maturity))
    return pd.DataFrame({"signal": signals[keep], "entry": entry[keep], "exit": exit_day[keep]})


def risk_inputs(close):
    valid = close.where(np.isfinite(close) & close.gt(0.))
    history = valid / valid.shift(1) - 1.
    available = (np.isfinite(history).rolling(RISK_DAYS, min_periods=RISK_DAYS)
                 .sum().shift(1).eq(RISK_DAYS))
    return history, available


def frozen_fixture():
    if common.sha256_file(REGISTRATION) != REGISTRATION_SHA:
        raise ValueError("fixture registration differs from the frozen archive")
    archive = fixture.load(REGISTRATION)
    members = archive["registration"]["base"]["members"]
    candidate = next(row for row in archive["registration"]["candidates"] if row["name"] == "ctrl_mom_e1")
    variant = fixture.load(common.ROOT / common.VARIANT_SOURCE)
    if (members != fixture.base_members() or len(members) != 5
            or candidate != fixture.CANDIDATE_BY_NAME["ctrl_mom_e1"]
            or candidate["kind"] != "plain" or candidate["direction"] != 1
            or candidate["epsilon_days"] != 1 or panels.common.BETA_WINDOW != 60):
        raise ValueError("archived B or C does not match the running fixture definition")
    grammar = grammar2.make_grammar(variant)
    nodes = {member["name"]: grammar.parse_rpn(("BEG", *member["rpn"], "SEP")) for member in members}
    return members, candidate, grammar, nodes


def build(members, candidate, grammar, nodes, cutoff=None):
    stage = gates.stage_for(with_labels=False, cutoff=cutoff, cache=16)
    if stage.labels is not None or stage.maturity > pd.Timestamp(fixture.WINDOW[1]):
        raise RuntimeError("stage breached the no-label development scope")
    pit = stage.universe
    quality = _quality_mask_from_frame(stage.quality, expected=(pit.index, pit.columns))
    base = stage.values([members], grammar).where(stage.eligible)
    ctx = panels.context(stage)
    returns = panels._returns(ctx)
    market = panels._market(ctx, returns)
    beta = panels._beta(market, returns, panels.common.BETA_WINDOW)
    control = (panels._epsilon(ctx, market, beta, candidate["epsilon_days"])
               .where(stage.eligible) * candidate["direction"])
    control = control.where(np.isfinite(control))
    # Observed bars outside PIT can supply risk history. Explicitly known
    # placeholders and incomplete bars cannot.
    known_bad = (stage.quality.has_placeholder_kline.eq(True)
                 | stage.quality.has_complete_kline.eq(False)).unstack()
    valid_open = stage.open.gt(0.) & np.isfinite(stage.open)
    raw = stage.context
    ohlc = valid_open.copy()
    flat = raw["volume"].eq(0.)
    for field in ("high", "low", "close"):
        ohlc &= np.isfinite(raw[field]) & raw[field].gt(0.)
        flat &= raw[field].eq(stage.open)
    close = raw["close"].where(ohlc & np.isfinite(raw["volume"]) & raw["volume"].ge(0.)
                               & ~flat & ~known_bad)
    history, available = risk_inputs(close)
    dates = pd.date_range(stage.start, stage.maturity, name="date")
    base, control = base.reindex(dates), control.reindex(dates)
    pit, quality = pit.reindex(dates), quality.reindex(dates)
    available = available.reindex(dates)
    result = common_scores(base, control, pit, quality, available)
    fields = {"input_" + field: np.isfinite(frame.reindex(dates))
              for field, frame in stage.context.items()}
    fields.update({"valid_open": valid_open.reindex(dates),
                   "valid_close": (stage.context["close"].gt(0.)
                                   & np.isfinite(stage.context["close"])).reindex(dates)})
    member_values = {name: stage.evaluator(node).reindex(dates) for name, node in nodes.items()}
    return {"stage": stage, "base": base, "candidate": control, "pit": pit, "quality": quality,
            "eligible": stage.eligible.reindex(dates), "risk_available": available,
            "history": history, "fields": fields, "members": member_values, **result}


def compare_cutoff(full, short, cutoff, grid):
    dates = short["pit"].index
    columns = full["pit"].columns.union(short["pit"].columns)
    axes = {"index": dates, "columns": columns}
    masks = {}
    for key in ("pit", "quality", "eligible", "risk_available", "support"):
        left, right = (data[key].reindex(**axes, fill_value=False) for data in (full, short))
        masks[key] = int((left != right).to_numpy().sum())
    values = {}
    for key in ("base", "candidate"):
        left, right = (data[key].reindex(**axes) for data in (full, short))
        values[key] = lookahead._diff_pair(left, right, dates, TOLERANCE)
    for name in full["members"]:
        left, right = (data["members"][name].reindex(**axes) for data in (full, short))
        values[f"member_{name}"] = lookahead._diff_pair(left, right, dates, TOLERANCE)
    target_dates = pd.DatetimeIndex(grid.loc[grid.signal <= pd.Timestamp(cutoff), "signal"])
    for arm in full["targets"]:
        left, right = (data["targets"][arm].reindex(index=target_dates, columns=columns, fill_value=0.)
                       for data in (full, short))
        values[f"target_{arm}"] = lookahead._diff_pair(left, right, target_dates, TOLERANCE)
    if "risk_matched" in full:
        left, right = (data["risk_matched"].loc[target_dates] for data in (full, short))
        masks["informative"] = int((left.informative != right.informative).sum())
        masks["risk_ratio_na"] = int((left.ratio.isna() != right.ratio.isna()).sum())
        columns = ["overlay", "replacement_original", "replacement_rm", "scale"]
        values["a2_active_risk"] = lookahead._diff_pair(left[columns], right[columns], target_dates, TOLERANCE)
        if left.ratio.notna().any() or right.ratio.notna().any():
            values["a2_risk_ratio"] = lookahead._diff_pair(left[["ratio"]], right[["ratio"]],
                                                         target_dates, TOLERANCE)
    return {"cutoff": cutoff, "dates": len(dates), "target_dates": len(target_dates),
            "common_keys": int(short["support"].to_numpy().sum()),
            "masks_mismatched": masks, "values": values,
            "passed": bool(short["support"].to_numpy().any() and not any(masks.values())
                           and all(row["clean"] for row in values.values())),
            "boundary_signals_without_mature_exit": int((dates + pd.Timedelta(days=4) > dates[-1]).sum())}


def _flatten(panels):
    first = next(iter(panels.values()))
    index = pd.MultiIndex.from_product([first.index, first.columns], names=["date", "instrument"])
    return pd.DataFrame({name: frame.reindex_like(first).to_numpy().ravel()
                         for name, frame in panels.items()}, index=index)


def save_support(full, out, grid):
    flags = {"pit": full["pit"], "quality": full["quality"], "eligible": full["eligible"],
             **full["fields"], "base_finite": np.isfinite(full["base"]),
             "candidate_finite": np.isfinite(full["candidate"]), "risk_available": full["risk_available"],
             "common_support": full["support"]}
    table = _flatten({**flags, "base_raw": full["base"], "candidate_raw": full["candidate"],
                      **{f"score_{arm}": score for arm, score in full["scores"].items()}})
    exclusions = _flatten(full["excluded"])
    table["first_exclusion"] = np.select([exclusions[key] for key in exclusions],
                                         list(exclusions), default="")
    table.loc[table.first_exclusion.eq("base_nonfinite") & ~(table.valid_open & table.valid_close),
              "first_exclusion"] = "invalid_open_or_close"
    table.to_parquet(out / "coin_day.parquet")
    targets = {f"target_{arm}": frame.loc[grid.signal] for arm, frame in full["targets"].items()}
    targets.update({f"active_{arm}": weights - targets["target_base"]
                    for arm, weights in list(targets.items()) if arm != "target_base"})
    _flatten(targets).to_parquet(out / "target_weights.parquet")


def save_risk(full, grid, out):
    dates = pd.DatetimeIndex(grid.signal, name="date")
    subset = {"support": full["support"].loc[dates], "days": full["days"].loc[dates],
              "targets": {arm: weights.loc[dates] for arm, weights in full["targets"].items()}}
    history = full["history"]
    history.to_parquet(out / "risk_input_history.parquet")
    if "risk_matched" in full:
        metrics = full["risk_matched"]
    else:
        metrics = active_risk(subset, history).reindex(
            columns=["replacement", "overlay",
                     *[f"{arm}_{metric}" for arm in ("replacement", "overlay")
                       for metric in ("active_l1", "max_abs_active_weight", "long_gross", "short_gross", "net")]])
        metrics["daily_ratio"] = (metrics.overlay / metrics.replacement).where(
            metrics.overlay.gt(0.) & metrics.replacement.gt(0.))
        metrics["aligned"] = metrics.daily_ratio.between(.80, 1.25)
    metrics.to_csv(out / "active_risk.csv")
    receipts, snapshots = [], []
    for day, support in subset["support"].iterrows():
        symbols = support.index[support]
        covariance = risk_covariance(history, day, symbols)
        if covariance is None:
            continue
        cov = pd.DataFrame(covariance, index=symbols, columns=symbols)
        cov.index.name = "instrument"
        input_rows = history.loc[:day - pd.Timedelta(days=1), symbols].tail(RISK_DAYS)
        receipts.append({"signal": day, "input_start": input_rows.index[0],
                         "input_end": input_rows.index[-1], "input_hash": frame_hash(input_rows),
                         "covariance_hash": frame_hash(cov), "symbols": list(symbols)})
        snapshots.append(cov.rename_axis(columns="other_instrument").stack().rename("covariance")
                         .reset_index().assign(signal=day))
    if snapshots:
        pd.concat(snapshots, ignore_index=True).to_parquet(out / "covariance.parquet", index=False)
    _dump(out / "risk_snapshots.json", receipts)
    common_dates = metrics.loc[subset["days"]["pass"]]
    check = risk_match_checks(metrics) if "risk_matched" in full else risk_gate(common_dates)
    return {**check, "snapshots": len(receipts),
            "days_without_supported_risk": int(len(metrics) - len(common_dates))}


def correlation_diagnostics(full):
    support = full["support"]
    c = full["candidate"].where(support)
    reference = {"base": full["base"], **full["members"], "ctrl_rev_e1": -c,
                 "ctrl_abs_eps1": -c.abs()}
    rows = []
    for name, frame in reference.items():
        both = c.notna() & frame.notna()
        left, right = c.where(both), frame.where(both)
        # Pairwise ranks retain the same cross section on both sides.
        daily = left.rank(axis=1).corrwith(right.rank(axis=1), axis=1)
        rows.append({"reference": name, "daily_spearman_mean": float(daily.mean()) if daily.notna().any() else None,
                     "days": int(daily.notna().sum())})
    valid = [row for row in rows if row["days"]]
    return {"scope": "same-snapshot base, frozen members and exact epsilon controls",
            "rows": rows, "nearest": max(valid, key=lambda row: abs(row["daily_spearman_mean"]), default=None),
            "formula_conflicts": ["ctrl_rev_e1 is the exact sign inverse of ctrl_mom_e1"],
            "threshold": .85, "applies_to_new_candidates": True, "fixture_only": True}


def dry_runs(full, grid, out, registry, *, audit=False):
    stage = full["stage"]
    events = stage.events()
    terminal_prices = settlement_panel(stage.open.index, stage.open.columns, registry)
    runs = {}
    keys = ("positions", "orders", "funding", "coverage", "cash")
    if audit:
        keys = (*keys, "target_actual")
    for name, target in full["targets"].items():
        runs[name] = run = cost_dry_run(target, grid, stage.open, events, stage.quality, PROFILE,
                                      settlement_prices=terminal_prices, audit_targets=audit)
        folder = out / name
        folder.mkdir()
        for key in keys:
            run[key].to_parquet(folder / f"{key}.parquet")
        if audit:
            # Keep the real strict funding contract even where the general
            # framework permits an interpolated funding-quality flag.
            check = run["checks"]
            funding_ok = (check["approximated_funding_events"] == 0
                          and not check["coverage"]["status_counts"].get("interpolated", 0))
            check["strict_funding"] = funding_ok and check["coverage"]["status"] == "complete"
            run["passed"] = run["passed"] and check["strict_funding"]
    same = {
        **{key: runs["base"][key].equals(runs["zero"][key])
           for key in keys},
        **{key: full[key]["base"].equals(full[key]["zero"]) for key in ("scores", "targets")},
    }
    return {"identity": same, "delisting_registry": {name: row.to_dict() for name, row in registry.items()},
            "arms": {arm: {"passed": run["passed"], **run["checks"]}
                                       for arm, run in runs.items()},
            "passed": all(same.values()) and all(run["passed"] for run in runs.values())}


def _verified_registry(out, audit):
    if not audit:
        if common.sha256_file(V1_EXECUTION) != V1_EXECUTION_SHA:
            raise ValueError("original v1 execution receipt has changed")
        return {name: Delisting.from_dict(row) for name, row in
                common.load(V1_EXECUTION)["delisting_registry"].items()}
    try:
        verification = verify_manifest(database=common.DATA)
        registry = {symbol: record for symbol, record in load_manifest().items()
                    if pd.Timestamp(record.decision_cutoff) <= pd.Timestamp(fixture.WINDOW[1])}
        eos = registry["EOSUSDT"]
        cutoff = HISTORICAL_CONTRACT_END_DATES["EOSUSDT"]
        raw = common.load(DEFAULT_MANIFEST)
        raw_eos = next(row for row in raw["records"] if row["symbol"] == "EOSUSDT")
        if (cutoff != pd.Timestamp("2025-05-21") or eos.decision_cutoff != str(cutoff.date())
                or eos.effective_date != "2025-05-22" or eos.reason != "contract_delisted"
                or not eos.is_proxy or raw_eos.get("settlement_price_is_exchange_published") is not False):
            raise DelistingError("EOS lifecycle facts, cutoff or proxy provenance disagree")
    except (ValueError, OSError, KeyError, StopIteration) as exc:
        raise DesignStop("EXECUTION_UNRESOLVED", f"cannot verify EOS lifecycle registry: {exc}") from exc
    _dump(out / "lifecycle.json", {"eos": eos.to_dict(), "verification": verification,
                                  "proof": next(row for row in raw["evidence"] if row["symbol"] == "EOSUSDT")})
    return registry


def run(out, design=FIXED_OVERLAY):
    from dataclasses import asdict

    if common.sha256_file(SKILL_PATH) != SKILL_SHA:
        raise ValueError("factor-mine skill changed, recheck the acceptance protocol")
    members, candidate, grammar, nodes = frozen_fixture()
    audit = design == RISK_MATCHED
    budget = A2_BUDGET if audit else BUDGET
    base_result = {"budget": budget, "design": design}
    scan_files = A2_SCAN_FILES if audit else SCAN_FILES
    code = common.code_digest()
    extra = {name: common.sha256_file(common.ROOT / name) for name in scan_files if name not in code}
    data = common.data_fingerprint()
    grid = schedule(*fixture.WINDOW)
    manifest_source = DEFAULT_MANIFEST if audit else V1_EXECUTION
    delisting_receipt = common.file_receipt(manifest_source)
    registration = {"stage": "A2" if audit else "A", "authorized": "real label-free preflight only",
                    "design": design, "budget": budget, "window": fixture.WINDOW, "cutoffs": CUTOFFS,
                    "base": members, "candidate": candidate, "overlay_weight": OVERLAY_WEIGHT,
                    "execution": asdict(PROFILE), "sizing": "fixed initial notional, cost cash only",
                    "risk_days": RISK_DAYS, "risk_shrinkage_to_diagonal": .5,
                    "min_pit_fraction": .8, "min_symbols": 10, "risk_ratio": [.8, 1.25],
                    "min_risk_aligned_fraction": .8, "fixture_sha256": REGISTRATION_SHA,
                    "skill_sha256": SKILL_SHA, "code": code, "additional_code": extra,
                    "fingerprint_schema": common.FINGERPRINT_SCHEMA, "data": data,
                    "five_min": common.five_min_fingerprint(), "delisting_manifest": delisting_receipt,
                    "primary_comparison": "overlay - base",
                    "diagnostic_comparison": "replacement_rm - base" if audit else "replacement - base",
                    "phase_b_authorized": False, "phase_c_authorized": False, "python": sys.version,
                    "versions": {key: importlib.metadata.version(key) for key in (
                        "numpy", "pandas", "scipy", "tables", "torch", "stable-baselines3",
                        "sb3-contrib", "gymnasium", "pyarrow")}}
    if audit:
        prior_target_receipt = common.file_receipt(V1_TARGETS)
        registration.update({
            "risk_match": {"formula": "wO_A2 = wO; wR_A2 = wB + (rO/rR) * (wR-wB) for 0 < rO <= rR",
                           "zero_risk": "If rO equals zero, require dO within 1e-12; set wR_A2=wB "
                                        "and omit the day from the risk ratio and effective treatment count.",
                           "stop_if": {"rO > rR": "PRIMARY_ESTIMAND_CHANGED",
                                       "rO=0 and dO beyond tolerance": "RISK_NUMERIC_INVALID"},
                           "gross_limit": PROFILE.gross_exposure, "net_target": 0,
                           "numerical_tolerance": RISK_TOLERANCE},
            "informative_gate": {"folds": FOLDS, "minimum_per_fold": MIN_INFORMATIVE_PER_FOLD},
            "eos_registration": delisting_receipt,
            "original_target_receipt": prior_target_receipt,
            "stop_rules": ["IMPLEMENTATION_INVALID on scan, replay, zero identity or fingerprint failure",
                           "EXECUTION_UNRESOLVED on registry, fills, funding, flat tail or cash failure",
                           "DESIGN_NOT_COMPARABLE on support, risk match or fold count failure",
                           "No second design attempt or return work"],
        })
    _dump(out / "prereg.json", registration)
    (out / "prereg.sha256").write_text(common.sha256_file(out / "prereg.json") + "\n")
    grid.to_csv(out / "schedule.csv", index=False)
    hits = scan_future_leaks(common.ROOT / name for name in scan_files)
    static = {"paths": scan_files, "hits": hits, "passed": not hits}
    _dump(out / "static.json", static)
    if hits:
        return {**base_result, "decision": "IMPLEMENTATION_INVALID", "static_clean": False}

    registry = _verified_registry(out, audit)
    full = build(members, candidate, grammar, nodes)
    days = full["days"].assign(scheduled=full["days"].index.isin(grid.signal))
    days.to_csv(out / "support_days.csv")
    support = bool(days.loc[grid.signal, "pass"].all())
    base_result.update(static_clean=True, scheduled_days=len(grid),
                       passing_support_days=int(days.loc[grid.signal, "pass"].sum()),
                       min_scheduled_support_share=float(days.loc[grid.signal, "fraction"].min()))
    if audit:
        if not support:
            return {**base_result, "decision": "DESIGN_NOT_COMPARABLE", "passed": {"support": False}}
        if prior_target_receipt["sha256"] != V1_TARGETS_SHA:
            raise DesignStop("IMPLEMENTATION_INVALID", "original target receipt has changed")
        dates = pd.DatetimeIndex(grid.signal, name="date")
        full = risk_matched_targets(full, dates)
        original_overlay = pd.read_parquet(V1_TARGETS, columns=["target_overlay"])["target_overlay"]
        current_overlay = _flatten({"target_overlay": full["targets"]["overlay"].loc[dates]})["target_overlay"]
        if not original_overlay.equals(current_overlay):
            raise DesignStop("PRIMARY_ESTIMAND_CHANGED", "registered overlay targets changed against archive")
        base_result["archived_overlay_targets_exact"] = True
        risk = save_risk(full, grid, out)
        base_result["risk"] = risk
        if not risk["passed"]:
            return {**base_result, "decision": "DESIGN_NOT_COMPARABLE", "passed": {"risk": False}}

    cutoffs = []
    for cutoff in CUTOFFS:
        short = build(members, candidate, grammar, nodes, cutoff)
        if audit:
            dates = pd.DatetimeIndex(grid.loc[grid.signal <= pd.Timestamp(cutoff), "signal"], name="date")
            short = risk_matched_targets(short, dates)
        receipt = compare_cutoff(full, short, cutoff, grid)
        cutoffs.append(receipt)
        if audit and not receipt["passed"]:
            break
    _dump(out / "cutoff.json", cutoffs)
    cutoff_ok = all(row["passed"] for row in cutoffs)
    if audit and not cutoff_ok:
        return {**base_result, "decision": "IMPLEMENTATION_INVALID", "passed": {"cutoffs": False}}

    save_support(full, out, grid)
    corr = correlation_diagnostics(full)
    _dump(out / "correlation.json", corr)
    if not audit:
        risk = save_risk(full, grid, out)
    execution = dry_runs(full, grid, out, registry, audit=audit)
    _dump(out / "execution.json", execution)
    passed = {"cutoffs": cutoff_ok, "support": support,
              "risk": risk["passed"], "dry_run": execution["passed"],
              "source_fingerprints_unchanged": data == common.data_fingerprint()
              and code == common.code_digest()
              and registration["five_min"] == common.five_min_fingerprint()
              and delisting_receipt == common.file_receipt(manifest_source)
              and all(digest == common.sha256_file(common.ROOT / name) for name, digest in extra.items())}
    if audit:
        passed["source_fingerprints_unchanged"] &= prior_target_receipt == common.file_receipt(V1_TARGETS)
        books = {name: reconcile_cost_run(out / name, PROFILE) for name in full["targets"]}
        passed["reconciliation"] = all(book["passed"] for book in books.values())
        _dump(out / "reconciliation.json", {"arms": books, "passed": passed["reconciliation"]})
    decision = "PRECISION_UNCERTAIN"
    if not (passed["cutoffs"] and passed["source_fingerprints_unchanged"]
            and all(execution["identity"].values())):
        decision = "IMPLEMENTATION_INVALID"
    elif audit and not (passed["dry_run"] and passed["reconciliation"]):
        decision = "EXECUTION_UNRESOLVED"
    elif not all(passed.values()):
        decision = "DESIGN_NOT_COMPARABLE"
    return {**base_result, "decision": decision, "passed": passed, "risk": risk,
            "precision_evidence": "No same-construction, same-support, same-risk and same-execution lead evidence verified"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--design", choices=(FIXED_OVERLAY, RISK_MATCHED), default=FIXED_OVERLAY)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "command.txt").write_text(shlex.join(
        ["./.venv/bin/python", "-m", "Reinforcement_Learning.preflight_dfq_real",
         "--design", args.design, "--out", str(args.out)]) + "\n", encoding="utf-8")
    budget = A2_BUDGET if args.design == RISK_MATCHED else BUDGET
    try:
        result = run(args.out, args.design)
    except (ValueError, RuntimeError, OSError, KeyError, StopIteration, TypeError) as error:
        (args.out / "error.log").write_text(traceback.format_exc())
        result = {"decision": error.decision if isinstance(error, DesignStop) else "IMPLEMENTATION_INVALID",
                  "error": str(error), "budget": budget, "design": args.design}
    _dump(args.out / "summary.json", result)
    print(result["decision"], args.out / "summary.json")
    return {"PRECISION_UNCERTAIN": 0, "DESIGN_NOT_COMPARABLE": 2, "IMPLEMENTATION_INVALID": 3,
            "EXECUTION_UNRESOLVED": 4, "PRIMARY_ESTIMAND_CHANGED": 5,
            "RISK_NUMERIC_INVALID": 6}[result["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
