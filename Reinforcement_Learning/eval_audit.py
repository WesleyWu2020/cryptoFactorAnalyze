"""One-shot development-only audit of the frozen DFQ v6 evaluation device."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from factor_common.backtest import run_backtest
from factor_common.data_provider import FUNDING_FIELDS, QUALITY_FIELDS
from factor_common.profiles import resolve_profile
from .dfq_v6 import common, flow, lookahead
from . import dfq_v6_diagnose as diag

OUTPUT = common.FIX_AUDITS.parent / "dfq_v6_eval_audit_2026-12-10"
START, END = map(pd.Timestamp, common.WINDOW)
HORIZONS = (1, 2, 3, 5, 10, 20)
TARGETS = (0., .01, .03, .05, .08)
RULE_NAMES = ("C1", "C2", "C3", "C4", "D1", "D2", "M1", "R1", "R2", "R3")
SEED = 20261212
TOL = 1e-10
ARTIFACTS = {"panel.json", "variance.json", "calibration.json", "mapping.json",
             "residual.json", "horizon.json", "provenance.json",
             "AUDIT.md", "mapping.svg", "panel.parquet"}


def now():
    return datetime.now(timezone.utc).isoformat()


def output_path(name):
    path = OUTPUT / name
    if name not in ARTIFACTS or OUTPUT.resolve() != OUTPUT or path.is_symlink():
        raise ValueError(f"not a writable audit artifact: {name}")
    return path


def write_json(name, value, exclusive=False):
    def check(item):
        if isinstance(item, dict):
            if {"advanced", "verdict_kind"} & item.keys():
                raise ValueError("a candidate verdict cannot be an audit field")
            for child in item.values():
                check(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                check(child)

    check(value)
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with output_path(name).open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def check_registration(registration):
    if set(registration.get("rules", {})) != set(RULE_NAMES):
        raise ValueError("rules and input_available must be registered before capture")
    for name, rule in registration["rules"].items():
        if type(rule.get("input_available")) is not bool or not rule.get("basis") or not rule.get("rule"):
            raise ValueError(f"{name}: input_available, basis and rule are required")


def forward_returns(opens, dates, hold, *, maturity=END):
    """Evaluation-only future open ratios. Never called to create a factor."""
    maturity = pd.Timestamp(maturity)
    if maturity > END:
        raise ValueError("requested maturity exceeds 2025-12-31")
    return diag.forward_open(opens, dates, hold, maturity)


def holdings_contribution(positions, marks, equity):
    previous = positions.shift(1, fill_value=0.)
    move = marks.diff()
    return previous.mul(move).where(previous.ne(0) & move.notna(), 0.).div(
        equity.shift(1, fill_value=1.), axis=0)


def reconcile_daily_gross(rebuilt, archived):
    if not rebuilt.index.equals(archived.index):
        raise ValueError("rebuilt and archived gross dates differ")
    error = float((rebuilt - archived).abs().max())
    if not np.isfinite(error) or error > TOL:
        raise ValueError(f"gross return reconciliation failed: {error:.12g}")
    return error


def standardize(frame):
    scale = frame.std(axis=1, ddof=0).replace(0., np.nan)
    return frame.sub(frame.mean(axis=1), axis=0).div(scale, axis=0)


def implant(returns, eligible, rho, *, run):
    """Evaluation-only oracle score used to calibrate the account machinery."""
    index = TARGETS.index(rho)
    labels = returns.where(eligible)
    mask = labels.notna()
    rng = np.random.default_rng([SEED, index, run])
    noise = pd.DataFrame(rng.standard_normal(labels.shape), index=labels.index, columns=labels.columns)
    observed_noise = noise.where(mask)
    epsilon = noise.sub(observed_noise.mean(axis=1), axis=0).div(
        observed_noise.std(axis=1, ddof=0).replace(0., np.nan), axis=0).where(eligible)
    if rho == 0:
        return epsilon
    z = standardize(labels.rank(axis=1))
    return (rho * z + np.sqrt(1 - rho * rho) * epsilon).where(mask, epsilon)


def monotonicity(rows):
    ordered = sorted(rows, key=lambda x: x["achieved_ic"])
    reversals = []
    for lower, higher in zip(ordered, ordered[1:]):
        if higher["net_bp_per_day"] >= lower["net_bp_per_day"]:
            continue
        endpoints = (*lower["ci90"], *higher["ci90"])
        overlap = (max(endpoints[0], endpoints[2]) <= min(endpoints[1], endpoints[3])
                   if all(x is not None for x in endpoints) else None)
        reversals.append({"lower_ic": lower["achieved_ic"], "higher_ic": higher["achieved_ic"],
                          "net_drop_bp_per_day": lower["net_bp_per_day"] - higher["net_bp_per_day"],
                          "intervals_overlap": overlap})
    return {"passed": not reversals, "reversals": reversals}


def null_calibration(lowers):
    n = len(lowers)
    if not n or not np.isfinite(np.asarray(lowers, dtype=float)).all():
        raise ValueError("all null runs need measured interval lower bounds")
    positives = int(np.count_nonzero(np.asarray(lowers) > 0))
    lo = float(beta.ppf(.05, positives, n - positives + 1)) if positives else 0.
    hi = float(beta.ppf(.95, positives + 1, n - positives)) if positives < n else 1.
    return {"n": n, "positives": positives, "rate": positives / n, "ci90": [lo, hi],
            "within_nominal_rate": positives / n <= .05, "hard_stop": lo > .05}


@dataclass
class Panel:
    opens: pd.DataFrame
    scores: dict
    support: pd.DataFrame
    liquidity: pd.DataFrame
    labels: dict
    events: pd.DataFrame
    quality: pd.DataFrame
    profile: object


def stack_grid(frame):
    return frame.rename_axis(index="date", columns="instrument").stack(future_stack=True)


def funding_cells(events):
    cells = {}
    for event in events.to_dict("records"):
        ts = pd.Timestamp(event["funding_time"])
        event["funding_time"] = ts.isoformat()
        key = (ts.tz_convert("UTC").tz_localize(None).normalize(), event["instrument"])
        cells.setdefault(key, []).append(event)
    series = pd.Series({key: json.dumps(values) for key, values in cells.items()}, dtype=str)
    if not series.empty:
        series.index.names = ["date", "instrument"]
    return series


def build_features(raw, daily, eligible):
    smoothed = {name: flow._smooth(raw[name], eligible) for name in diag.ARMS}
    common_support = flow.common_support({"smoothed": smoothed, "eligible": eligible})
    day = diag.score_days(daily, eligible).where(common_support)
    candidate = smoothed[flow.CANDIDATE].where(common_support)
    residual, _ = diag.orthogonalize(candidate, day)
    result = {name: score.where(common_support) for name, score in smoothed.items()}
    return common_support, {**result, "day_only": day, "intraday_residual": residual}


def feature_invariance(raw, daily, eligible, support, scores):
    result = {}
    for cutoff in ("2024-06-15", "2025-06-30"):
        prefix = lambda grid: grid.loc[:cutoff]
        cut_support, cut_scores = build_features({k: prefix(v) for k, v in raw.items()},
                                                 {k: prefix(v) for k, v in daily.items()},
                                                 prefix(eligible))
        days = cut_support.index
        checks = {name: lookahead._diff_pair(score, cut_scores[name], days, tol=TOL)
                  for name, score in scores.items()}
        mask_diff = diag.support_disagreement(support, cut_support, days)
        if mask_diff or not all(check["clean"] for check in checks.values()):
            raise ValueError(f"causal score cutoff validation failed at {cutoff}")
        result[cutoff] = {"max_abs_diff": max(check["max_abs_diff"] for check in checks.values()),
                          "support_mask_diff": mask_diff, "scores": checks}
    return result


def label_invariance(opens, labels):
    checks = {}
    for cutoff in ("2024-06-15", "2025-06-30"):
        horizon_checks = {}
        for hold, full in labels.items():
            dates = opens.index[(opens.index >= START) &
                                (opens.index + pd.Timedelta(days=1 + hold) <= pd.Timestamp(cutoff))]
            uncut = forward_returns(opens, dates, hold, maturity=cutoff)
            cut = forward_returns(opens.loc[:cutoff], dates, hold, maturity=cutoff)
            np.testing.assert_allclose(uncut, cut, atol=0., rtol=0., equal_nan=True)
            np.testing.assert_allclose(uncut.where(full.loc[dates].notna()), full.loc[dates],
                                       atol=0., rtol=0., equal_nan=True)
            horizon_checks[str(hold)] = {"matched_signal_dates": len(dates), "max_abs_diff": 0.}
        checks[cutoff] = horizon_checks
    return checks


def capture(registration):
    """The sole query boundary. An incomplete receipt never permits a retry."""
    if not (OUTPUT / "variance.json").is_file():
        raise ValueError("run variance A without labels before capture")
    query = registration["query"]
    if query["authorizations"] != 1 or query["range"] != list(common.WINDOW):
        raise ValueError("one fixed-window query required")
    if output_path("panel.parquet").exists() or output_path("panel.json").exists():
        raise ValueError("the one-shot query is already recorded")
    if current_receipts(registration)[1] != registration["start_provenance"]["sha256"]:
        raise ValueError("frozen input drifted before panel capture")
    started = {"query_count": 1, "query": query["name"], "requested_range": query["range"],
               "started_at_utc": now(), "state": "started"}
    write_json("panel.json", started, exclusive=True)
    print("Opening the one registered source query", flush=True)
    stage = flow.stage(with_labels=False)
    if stage.maturity != END or stage.start != START or stage.labels is not None:
        raise ValueError("the frozen source scope or label path changed")
    if any(getattr(stage.profile, k) != value for k, value in registration["execution"].items()):
        raise ValueError("the execution profile differs from the historical ledger")
    built = flow.panels(stage)
    daily = diag.day_aggregates(stage)
    support, scores = build_features(built["raw"], daily, built["eligible"])
    historical = common.load(diag.LEDGER / "ledger.json")["common_support"]
    support_receipt = {"coin_days": int(support.to_numpy().sum()), "days": int(support.any(axis=1).sum()),
                       "median_names": float(support.sum(axis=1).median())}
    if support_receipt != historical:
        raise ValueError("frozen support receipt does not reconcile")

    opens = stage.open.loc[START:END]
    label_frames = {}
    for hold in HORIZONS:
        dates = opens.index[opens.index + pd.Timedelta(days=1 + hold) <= END]
        label_frames[hold] = forward_returns(opens, dates, hold).reindex(opens.index).where(support)
    matrices = {"open": opens, "close": stage.context["close"], "pit": stage.universe,
                "supported": support, "liquidity": daily["quote"], **scores,
                **{f"ret_{h}": r for h, r in label_frames.items()}}
    frame = pd.DataFrame({name: stack_grid(matrix.reindex_like(opens))
                          for name, matrix in matrices.items()})
    frame = frame.join(stage.quality[list(QUALITY_FIELDS)].convert_dtypes())
    frame["funding_events"] = funding_cells(stage.events()).reindex(frame.index)
    columns = query["expected_columns"]
    frame = frame.reset_index().loc[:, columns]
    if len(frame) > query["max_rows"] or not frame.date.between(START, END).all():
        raise ValueError("one-shot receipt does not match registered bounds")
    dest = output_path("panel.parquet")
    frame.to_parquet(dest, index=False)
    complete = {
        **started, "state": "complete", "completed_at_utc": now(), "sha256": common.sha256_file(dest),
        "actual_rows": len(frame), "actual_date_range": [str(frame.date.min().date()), str(frame.date.max().date())],
        "columns": columns, "support_receipt": support_receipt, "profile": asdict(stage.profile),
        "non_null_coin_days": {str(h): int(frame[f"ret_{h}"].count()) for h in HORIZONS},
        "source": "data/crypto_quant.h5 + frozen Binance 5m; no 2026 rows",
        "purpose": "归因、合成装置校准及期限诊断，不参与候选裁决",
    }
    write_json("panel.json", complete)
    complete["causal_score_cutoff"] = feature_invariance(built["raw"], daily, built["eligible"],
                                                         support, scores)
    complete["label_cutoff"] = label_invariance(opens, label_frames)
    write_json("panel.json", complete)
    print(f"Panel receipt sealed: {len(frame):,} rows", flush=True)


def load_panel():
    path = output_path("panel.parquet")
    receipt = common.load(output_path("panel.json"))
    if (receipt["state"] != "complete" or receipt["sha256"] != common.sha256_file(path)
            or "causal_score_cutoff" not in receipt or "label_cutoff" not in receipt):
        raise ValueError("panel missing, incomplete, or changed")
    frame = pd.read_parquet(path).set_index(["date", "instrument"])
    profile = dict(receipt["profile"])
    profile_id = profile.pop("profile_id")
    if len(frame) != receipt["actual_rows"] or not frame.index.is_unique:
        raise ValueError("invalid frozen panel")
    wide = lambda key: frame[key].unstack("instrument").rename_axis(columns=None)
    opens = wide("open")
    if not opens.index.equals(pd.date_range(START, END, freq="D", name="date")):
        raise ValueError("calendar lost a date")
    events = pd.DataFrame.from_records(
        [record for cell in frame.funding_events.dropna() for record in json.loads(cell)],
        columns=FUNDING_FIELDS)
    events["funding_time"] = pd.to_datetime(events["funding_time"], utc=True, format="mixed")
    events = events.sort_values(["funding_time", "instrument"], kind="stable")
    scores = {name: wide(name) for name in (*diag.ARMS, "day_only", "intraday_residual")}
    return Panel(opens, scores, wide("supported").astype(bool), wide("liquidity"),
                 {h: wide(f"ret_{h}") for h in HORIZONS}, events, frame[list(QUALITY_FIELDS)],
                 resolve_profile(profile_id, profile))


def account(panel, scores, hold=3):
    profile = replace(panel.profile, rebalance_days=hold)
    end = END - pd.Timedelta(days=profile.signal_delay_days + hold)
    return run_backtest(scores.reindex_like(panel.opens), panel.opens, panel.events, panel.quality,
                        profile, signal_start=START, signal_end=end, strict_execution_prices=False)


def account_contribution(panel, scenario):
    """Fixed-quantity price contribution by coin and booking day."""
    equity = scenario["ledger"].equity
    marks = scenario["valuation_prices"]
    positions = scenario["positions"]
    opens = panel.opens.reindex_like(marks)
    prior_marks = marks.shift(1)
    prior_qty = positions.shift(1, fill_value=0.)
    cash_pnl = prior_qty.mul(opens - prior_marks).where(
        prior_qty.ne(0) & opens.gt(0) & np.isfinite(opens), 0.)
    settlements = scenario["orders"].query("reason == 'contract_settlement' and status == 'filled'")
    for order in settlements.itertuples(index=False):
        day, name = pd.Timestamp(order.date), order.instrument
        opening = opens.at[day, name]
        last = opening if np.isfinite(opening) and opening > 0 else prior_marks.at[day, name]
        cash_pnl.at[day, name] += -order.order_quantity * (order.price - last)
    np.testing.assert_allclose(cash_pnl.sum(axis=1), scenario["ledger"].price_pnl, atol=TOL, rtol=0.)
    return cash_pnl.div(equity.shift(1, fill_value=panel.profile.initial_equity), axis=0)


def reconcile(panel, account_result):
    name = flow.CANDIDATE
    sidecars = {}
    for scenario in ("gross", "all_costs"):
        archive = diag.LEDGER / f"{common.STAGE}_{name}_long_short_{scenario}.csv"
        historical = pd.read_csv(archive, index_col="date", parse_dates=["date"])
        replay = account_result["scenarios"][scenario]
        rebuilt = account_contribution(panel, replay).sum(axis=1)
        expected = historical.price_pnl / historical.equity.shift(1, fill_value=1.)
        sidecars[scenario] = {"max_abs_return_diff": reconcile_daily_gross(rebuilt, expected),
                              "booking_days": len(rebuilt)}
    aggregate = pd.read_csv(diag.LEDGER / "daily_all_costs.csv", index_col="date", parse_dates=["date"])
    net = account_result["scenarios"]["all_costs"]["ledger"]["return"]
    sidecars["all_costs"]["max_abs_net_diff"] = reconcile_daily_gross(net, aggregate[name].dropna())
    sidecars["positions_source"] = "持仓由封存规则和逐币面板还原；原逐日侧车无逐币持仓表。"
    sidecars["gross_source"] = "分臂侧车价差损益/前日权益；daily_all_costs.csv 仅有净值，单独核对。"
    return sidecars


def current_receipts(registration):
    files = registration["start_provenance"]["files"]
    fresh = {name: common.sha256_file(common.ROOT / name) for name in files}
    return fresh, sha256(json.dumps(fresh, sort_keys=True).encode()).hexdigest()


_WORKER_PANEL = None


def init_worker(panel):
    global _WORKER_PANEL
    _WORKER_PANEL = panel


def calibration_point(task):
    rho, run_number = task
    panel = _WORKER_PANEL
    labels = panel.labels[3]
    mature = labels.index <= END - pd.Timedelta(days=4)
    eligible = panel.support.copy()
    eligible.loc[~mature] = False
    scores = implant(labels, eligible, rho, run=run_number)
    if not scores.notna().equals(eligible):
        raise ValueError("implant changed the frozen common support on mature signals")
    ic = diag.rank_ic(scores, labels)
    result = account(panel, scores)
    all_cost = result["scenarios"]["all_costs"]
    days = all_cost["ledger"]["return"] * diag.BP
    return {"target_rho": rho, "run": run_number, "achieved_ic": float(ic.mean()),
            "rank_ic_days": int(ic.count()), "net": days,
            "support_missing_label_coin_days": int(
                (panel.support & labels.isna()).loc[:END - pd.Timedelta(days=4)].to_numpy().sum()),
            "account_status": all_cost["status"],
            "halt_reason": all_cost["diagnostics"].get("halt_reason"),
            "halt_date": all_cost["diagnostics"].get("halt_date")}


def calibrate(pool, registration, frozen_net):
    expected_jobs = [(rho, run_number) for rho in TARGETS for run_number in range(20)]
    anchor = frozen_net.rename(flow.CANDIDATE).to_frame()
    block = diag.Resampling(anchor, registration)
    points, groups = [], []
    group_rows = {rho: [] for rho in TARGETS}
    for i, result in enumerate(pool.map(calibration_point, expected_jobs), start=1):
        net = result.pop("net")
        group_rows[result["target_rho"]].append(net)
        stats = block.summary(net)
        points.append({**result, "synthetic": True, "candidate": False,
                       "achieved_minus_target": result["achieved_ic"] - result["target_rho"],
                       "net_bp_per_day": stats["mean"], "net_stats": stats, "ci90": stats["ci90"]})
        if i % 20 == 0:
            print(f"Calibration accounts {i}/{len(expected_jobs)}", flush=True)
    incomplete = [{"target_rho": point["target_rho"], "run": point["run"],
                   "reason": point["halt_reason"], "halt_date": point["halt_date"]}
                  for point in points if point["account_status"] != "complete"]
    for rho, rows in group_rows.items():
        group = [point for point in points if point["target_rho"] == rho]
        net = pd.concat(rows, axis=1, join="inner")
        # Empty or missing accounts cannot be silently averaged into the panel.
        stats = block.summary(net.mean(axis=1))
        achieved = float(np.mean([point["achieved_ic"] for point in group]))
        groups.append({"target_rho": rho, "achieved_ic": achieved, "synthetic": True, "candidate": False,
                       "achieved_minus_target": achieved - rho, "net_bp_per_day": stats["mean"],
                       "net_stats": stats, "ci90": stats["ci90"], "realizations": len(group)})
    body = {"synthetic": True, "candidate": False,
            "seed": SEED, "points": points, "groups": groups,
            "incomplete_accounts": incomplete,
            "signal_support_note": "保留成熟信号的完整冻结共同支持。标签缺失币位只给独立噪声，不进入实测 IC。",
            "units": {"net": "bp/day", "achieved_ic": "mean daily Spearman across matched symbols"}}
    if incomplete or any(group["ci90"][0] is None for group in groups):
        body.update(rules={key: {"available": False, "reason": "incomplete calibrated accounts"}
                           for key in ("C1", "C2", "C3", "C4")}, stop=True,
                    stop_reason="面板不足以为所有植入实现结清同一全成本账户。")
        return body
    c1 = monotonicity(groups)
    c3 = null_calibration([point["ci90"][0] for point in points if point["target_rho"] == 0.])
    closest = min(groups, key=lambda row: abs(row["achieved_ic"] - .05))
    c2 = {"available": abs(closest["achieved_ic"] - .05) <= registration["tolerances"]["c2_ic_distance"],
          "achieved_ic": closest["achieved_ic"], "ci90": closest["ci90"], "target_rho": closest["target_rho"]}
    c2["passed"] = c2["available"] and closest["ci90"][0] > 0
    stop = not c1["passed"] or c3["hard_stop"]
    ascending = sorted(groups, key=lambda row: row["achieved_ic"])
    sustainable = next((row["achieved_ic"] for index, row in enumerate(ascending)
                        if all(x["ci90"][0] > 0 for x in ascending[index:])), None) if not stop else None
    body.update(rules={"C1": c1, "C2": c2, "C3": c3,
                       "C4": {"supported_grid_min_ic": sustainable, "available": not stop,
                              "max_tested_achieved_ic": ascending[-1]["achieved_ic"],
                              "historical_candidate_rank_ic": .03453, "historical_placebo_rank_ic": .01652}},
                stop=stop, stop_reason=("C1" if not c1["passed"] else "C3" if c3["hard_stop"] else None))
    return body


def real_account_job(arm):
    return arm, account(_WORKER_PANEL, _WORKER_PANEL.scores[arm])


def audit_source_receipts():
    paths = sorted((common.ROOT / "Reinforcement_Learning").glob("eval_audit*.py"))
    paths.extend(sorted((OUTPUT / "scripts").glob("*.py")))
    hits = []
    for path in paths:
        name = str(path.relative_to(common.ROOT))
        source = path.read_text()
        compile(source, name, "exec")
        for line_number, line in enumerate(source.splitlines(), 1):
            hits.extend({"path": name, "line": line_number, "pattern": token}
                        for token, pattern in lookahead.PATTERNS if pattern.search(line))
    if hits:
        raise ValueError(f"static look-ahead scan found {hits}")
    return {str(path.relative_to(common.ROOT)): common.sha256_file(path) for path in paths}


def finalize_provenance(registration, consistency, code_start):
    payload = common.load(OUTPUT / "provenance.json")
    fresh, digest = current_receipts(registration)
    first = registration["start_provenance"]
    changed = [key for key, value in first["files"].items() if fresh.get(key) != value]
    payload["execution_receipt"] = {
        "start_sha256": first["sha256"], "end_sha256": digest, "tracked_files": len(fresh),
        "changed_during_audit": changed, "valid": digest == first["sha256"],
        "registration_sha256": common.sha256_file(OUTPUT / "registration.json"),
        "support_amendment_sha256": common.sha256_file(OUTPUT / "registration_support_amendment.json"),
    }
    payload["daily_candidate_gross_reconciliation"] = consistency
    code_end = audit_source_receipts()
    payload["audit_code"] = {"start_sha256": code_start, "end_sha256": code_end,
                             "unchanged": code_start == code_end, "compiled": True, "static_hits": [],
                             "intentional_future_use": "forward_returns and implant, evaluation-only"}
    write_json("provenance.json", payload)
    if changed or code_start != code_end:
        raise ValueError(f"audit invalidated by input or audit code drift: {changed}")


def write_gate_skips(calibration):
    for name in ("mapping.json", "residual.json", "horizon.json"):
        write_json(name, {"status": "not_run_hard_gate", "reason": calibration["stop_reason"],
                          "synthetic": True, "candidate": False})


def run(*, capture_only=False, report_only=False):
    registration = common.load(OUTPUT / "registration.json")
    check_registration(registration)
    if report_only:
        from .eval_audit_report import render
        render()
        return
    if not (OUTPUT / "variance.json").is_file():
        from .eval_audit_variance import run as variance
        write_json("variance.json", variance())
    if not output_path("panel.json").exists():
        capture(registration)
    if capture_only:
        return
    if current_receipts(registration)[1] != registration["start_provenance"]["sha256"]:
        raise ValueError("frozen inputs changed. Reject this run and preserve the single sealed query.")
    code_start = audit_source_receipts()
    amendment_path = OUTPUT / "registration_support_amendment.json"
    amendment = common.load(amendment_path)
    if (amendment["original_registration_sha256"] != common.sha256_file(OUTPUT / "registration.json")
            or amendment["panel_sha256"] != common.load(OUTPUT / "panel.json")["sha256"]):
        raise ValueError("the immutable support amendment receipt does not match")
    panel = load_panel()
    print("Reconciling candidate day-level dollar P&L from saved panel", flush=True)
    candidate = account(panel, panel.scores[flow.CANDIDATE])
    consistency = reconcile(panel, candidate)
    print("Exact historical cash reconciliation passed", consistency, flush=True)
    finalize_provenance(registration, consistency, code_start)

    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=(panel,)) as pool:
        calibration_path = OUTPUT / "calibration.json"
        if calibration_path.exists():
            calibration = common.load(calibration_path)
            if (calibration.get("panel_sha256") != common.load(OUTPUT / "panel.json")["sha256"]
                    or calibration.get("support_amendment_sha256") != common.sha256_file(amendment_path)):
                raise ValueError("calibration cache uses a different panel")
        else:
            print("Running 100 synthetic calibration accounts", flush=True)
            calibration = calibrate(pool, registration, candidate["scenarios"]["all_costs"]["ledger"]["return"])
            calibration["panel_sha256"] = common.load(OUTPUT / "panel.json")["sha256"]
            calibration["support_amendment_sha256"] = common.sha256_file(amendment_path)
            write_json("calibration.json", calibration)
        if calibration["stop"]:
            print(f"Calibration hard stop: {calibration['stop_reason']}", flush=True)
            write_gate_skips(calibration)
        else:
            from .eval_audit_mapping import results
            accounts = {flow.CANDIDATE: candidate,
                        **dict(pool.map(real_account_job, diag.ARMS[1:]))}
            print("Calibration hard gate clear; running mapping and R1–R3", flush=True)
            mapping, residual, horizon = results(panel, accounts, calibration, registration)
            svg = mapping.pop("scatter_svg")
            output_path("mapping.svg").write_text(svg, encoding="utf-8")
            write_json("mapping.json", mapping)
            write_json("residual.json", residual)
            write_json("horizon.json", horizon)
    finalize_provenance(registration, consistency, code_start)
    from .eval_audit_report import render
    render()
    print("Audit complete", flush=True)
