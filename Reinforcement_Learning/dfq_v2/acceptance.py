"""Acceptance: the four ensembles, the cost ledger and the paired inference.

Every number here is produced by ``factor_common`` (backtest, grouping, funding,
metrics) on one shared stage, one shared rebalance calendar and one shared
eligible pool, so the four ensembles differ only in their signal.

Ensembles
    ``initial``   the five declared formulas at their 2024-fitted weights
    ``random``    same grammar, mask, initial pool and token budget; uniform actions
    ``dfq``       the search arm at the pre-registered checkpoint
    ``new_only``  the DFQ pool with the five declared formulas removed, so the
                  added members are scored on their own
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.backtest import run_backtest
from factor_common.grouping import target_weights
from factor_common.metrics import _daily_ic, _ic_summary

from ..market import Stage, _account_metrics, audit_ic, target_account
from ..mining import marginal as M
from ..mining.inference import interval, white_reality_check
from ..runner import dump
from . import grammar2, replay, selection

BASE_NAMES = ("lnamihud_20d", "lnto_20d", "vol_20d", "ret_20d", "ppreversal")
LONG_SHORT = "long_short"


def _members(run: Path, strategy: str, step: int) -> list[dict]:
    pools = selection.members_at(run, strategy, step)
    if not pools:
        raise RuntimeError(f"no {strategy} checkpoint at step {step} under {run}")
    return [pools[seed] for seed in sorted(pools)]


def ensembles(run: Path) -> dict:
    """The four registered ensembles, each as a list of per-seed member lists."""
    frozen = json.loads((run / "selection.json").read_text())["decision"]
    step = frozen["step"]
    dfq = _members(run, "dfq", step)
    random = _members(run, "random", step)
    initial = _members(run, "dfq", 0)
    new_only = []
    for pool in dfq:
        kept = [m for m in pool if m["name"] not in BASE_NAMES]
        new_only.append(kept)
    return {"initial": [initial[0]], "random": random, "dfq": dfq, "new_only": new_only,
            "meta": {"step": step, "sizes": {k: [len(p) for p in v] for k, v in
                                             {"initial": [initial[0]], "random": random,
                                              "dfq": dfq, "new_only": new_only}.items()}}}


def _sha256(path: Path) -> str:
    """Digest of a frozen artefact, not its size.

    The v2 delivery recorded ``gate.json``'s byte length here, so two different
    gate payloads of the same length looked identical. Fixed in place; the value
    v2 wrote for a given run is preserved in the v3 ``access.json`` under
    ``gap_recorded_by_v2``.
    """
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _series_from_ledger(path: Path) -> pd.Series:
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date")["return"].astype(float)


def _hac_interval(series: pd.Series, lag: int = 3) -> tuple[float, float, float]:
    values = series.dropna().to_numpy()
    n = len(values)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    centered = values - mean
    gamma0 = float(centered @ centered) / n
    variance = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        gamma = float(centered[k:] @ centered[:-k]) / n
        variance += 2 * (1 - k / (lag + 1)) * gamma
    se = float(np.sqrt(max(variance, 0.0) / n))
    return mean, mean - 1.96 * se, mean + 1.96 * se


def evaluate(run: Path, data: Path, stage_name: str, out: Path, *, sealed: bool = True) -> dict:
    run, out = Path(run), Path(out)
    if not (run / "gate.json").is_file():
        raise RuntimeError("the 2025 gate must be frozen before any confirmation window is opened")
    selection_payload = json.loads((run / "selection.json").read_text())
    if out.exists() and not (out / "done.json").exists():
        import time as _time
        out.rename(out.with_name(f"{out.name}.aborted-{int(_time.time())}"))
    out.mkdir(parents=True, exist_ok=False)
    variant = json.loads((run / "variant.json").read_text())
    grammar = grammar2.make_grammar(variant)
    stage = Stage(data, variant, stage_name)

    dump(out / "access.json", {"stage": stage_name, "window": variant["stages"][stage_name],
                               "sealed": sealed, "gate_sha256": _sha256(run / "gate.json"),
                               "gate": selection_payload["gate"],
                               "read_utc": pd.Timestamp.utcnow().isoformat()})

    bundle = ensembles(run)
    ledger = out / "ledgers"
    ledger.mkdir()
    results = {"stage": stage_name, "window": variant["stages"][stage_name],
               "data": stage.data_summary(), "selection": selection_payload["decision"],
               "ensembles": bundle["meta"], "arms": {},
               "execution_policy": EXECUTION_NOTE}
    daily = {}
    for name in ("initial", "random", "dfq", "new_only"):
        values = stage.values(bundle[name], grammar)
        values.loc[stage.start:stage.maturity].to_parquet(out / f"{stage_name}_{name}_values.parquet")
        reports = _accounts(values, stage, ledger, name)
        daily[name] = _series_from_ledger(ledger / f"{stage_name}_{name}_{LONG_SHORT}_all_costs.csv")
        reports["coverage"] = _coverage(values, stage)
        results["arms"][name] = reports

    paired = pd.DataFrame(daily)
    paired.index.name = "date"
    paired.to_csv(out / "paired_daily.csv")
    results["paired"] = _paired_summary(paired)
    results["candidates"] = _candidate_quality(stage, grammar, bundle)
    dump(out / "metrics.json", _finite(results))
    pool = _member_pool(stage, grammar, bundle)
    pool.to_csv(out / "member_marginal.csv", index=False)
    results["headline"] = _headline(results)
    dump(out / "headline.json", _finite(results["headline"]))
    dump(out / "done.json", {"stage": stage_name, "completed_utc": pd.Timestamp.utcnow().isoformat()})
    return results


def _finite(obj):
    """Strict-JSON sanitiser: NaN/inf become null instead of aborting the write."""
    if isinstance(obj, dict):
        return {str(key): _finite(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(value) for value in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    return obj


EXECUTION_NOTE = {
    "strict_execution_prices": False,
    "why": ("The working tree carries an uncommitted factor_common/backtest.py that quarantines "
            "placeholder-kline dates before the loop, so any position held into such a date halts "
            "the account (2025-01-07 FTMUSDT). The delivered v1 metrics were produced without that "
            "quarantine. Both are reported: the strict halt as a reproduction finding, and the "
            "delivered semantics (delisting settled at the last valid open, every forced exit listed) "
            "for the paired comparison, because all four ensembles must share one execution rule."),
    "unchanged": ["next-open execution", "3-day holding", "5 groups", "5 bp fee", "10 bp slippage",
                  "real funding events", "explicit final liquidation row"],
}


def _accounts(values, stage: Stage, ledger_dir: Path, name: str) -> dict:
    """``market.evaluate_stage`` with the delivered delisting semantics."""
    score_values = values.iloc[stage.sample]
    score_labels = stage.labels.iloc[stage.sample]
    common_daily = _daily_ic(score_values, score_labels)
    common_daily.to_csv(ledger_dir / f"{stage.name}_{name}_ic.csv", index=False)
    reports = {"ic": _ic_summary(common_daily, periods_per_year=365),
               "reconciliation": audit_ic(score_values, score_labels)}
    end = stage.maturity - pd.Timedelta(days=1 + stage.profile.rebalance_days)
    opens = stage.open.loc[stage.start:stage.maturity]
    values = values.loc[opens.index]
    events = stage.events()
    common = {"signal_start": stage.start, "signal_end": end, "strict_execution_prices": False}
    spread = run_backtest(values, opens, events, stage.quality, stage.profile, **common)
    long_targets = target_weights(values, stage.profile)["directional_long"]
    long_only = target_account(long_targets, opens, events, stage.quality, stage.profile, **common)
    reports["last_backtest_signal"] = end.date().isoformat()
    for book, account in (("long_short", spread), ("long_only", long_only)):
        reports[book] = _account_metrics(account, stage)
        for scenario, payload in account["scenarios"].items():
            payload["ledger"].to_csv(ledger_dir / f"{stage.name}_{name}_{book}_{scenario}.csv")
    return reports


def _coverage(values: pd.DataFrame, stage: Stage) -> dict:
    sample = values.iloc[stage.sample]
    eligible = stage.eligible.iloc[stage.sample]
    finite = np.isfinite(sample.to_numpy())
    per_day = (finite & eligible.to_numpy()).sum(axis=1)
    return {"share_days_ge5": float((per_day >= 5).mean()),
            "mean_finite_coins": float(per_day.mean()),
            "raw_share_coin_days": float((finite & eligible.to_numpy()).sum() / max(eligible.to_numpy().sum(), 1))}


def _paired_summary(paired: pd.DataFrame) -> dict:
    out = {}
    for left, right in (("dfq", "initial"), ("dfq", "random"), ("new_only", "initial"),
                        ("random", "initial"), ("new_only", "random")):
        diff = (paired[left] - paired[right]).dropna()
        mean, hac_low, hac_high = _hac_interval(diff, lag=3)
        low, high = interval(diff, block=5, draws=10000, seed=20261208)
        out[f"{left}-{right}"] = {
            "days": int(len(diff)), "mean_daily": mean, "hac_low": hac_low, "hac_high": hac_high,
            "block_low": low, "block_high": high,
            "cumulative": float((1 + diff).prod() - 1) if len(diff) else None,
            "positive_share": float((diff > 0).mean()) if len(diff) else None,
        }
    return out


def _candidate_quality(stage: Stage, grammar, bundle: dict) -> dict:
    """Marginal, residual, redundancy and coverage for each mined member.

    ``base`` is the initial five-formula panel on the same stage; the label is the
    frozen 3-day forward return, so every statistic is a paired, same-day read.
    """
    base_members = bundle["initial"][0]
    base_values = stage.values([base_members], grammar)
    base_signals = {m["name"]: stage.values([[m]], grammar) for m in base_members}
    eligible = stage.eligible
    labels = stage.labels
    rows = {}
    for name in ("dfq", "random"):
        seen = {}
        for pool in bundle[name]:
            for member in pool:
                if member["name"] in BASE_NAMES or member["formula"] in seen:
                    continue
                seen[member["formula"]] = member
        rows[name] = seen
    out = {"dfq": {"unique": len(rows["dfq"])}, "random": {"unique": len(rows["random"])}}
    for name in ("dfq", "random"):
        stats = [_member_stats(m, stage, grammar, base_values, base_signals, eligible, labels)
                 for m in rows[name].values()]
        if stats:
            frame = pd.DataFrame(stats)
            out[name].update({
                "marginal_mean": float(frame["marginal_ic"].mean()),
                "marginal_positive_share": float((frame["marginal_ic"] > 0).mean()),
                "residual_mean": float(frame["residual_ic"].mean()),
                "residual_positive_share": float((frame["residual_ic"] > 0).mean()),
                "corr_median": float(frame["redundancy"].median()),
                "coverage_median": float(frame["coverage"].median()),
                "single_ic_mean": float(frame["single_ic"].mean()),
            })
            out[name]["members"] = frame.to_dict("records")[:400]
    return out


def _member_stats(member, stage, grammar, base_values, base_signals, eligible, labels) -> dict:
    node = grammar.parse_rpn(("BEG", *member["rpn"], "SEP"))
    panel = stage.evaluator(node)
    mar = M.marginal_series(panel, base_values, labels, eligible=eligible)
    res = M.residual_series(panel, base_signals, labels, eligible=eligible)
    single = M.blend_ic(panel, base_values, labels, w=1.0, eligible=eligible)
    return {"name": member["name"], "formula": member["formula"],
            "marginal_ic": float(mar.mean()) if mar.notna().any() else float("nan"),
            "residual_ic": float(res.mean()) if res.notna().any() else float("nan"),
            "single_ic": float(single.mean()) if single.notna().any() else float("nan"),
            "redundancy": M.redundancy(panel, list(base_signals.values()), eligible=eligible),
            "coverage": M.coverage(panel, eligible),
            "quarters": M.quarter_stability(mar)}


def _member_pool(stage, grammar, bundle) -> pd.DataFrame:
    base_members = bundle["initial"][0]
    base_values = stage.values([base_members], grammar)
    base_signals = {m["name"]: stage.values([[m]], grammar) for m in base_members}
    rows = []
    for name in ("dfq", "random"):
        seen = {}
        for pool in bundle[name]:
            for member in pool:
                if member["name"] in BASE_NAMES:
                    continue
                seen.setdefault(member["formula"], member)
        for member in seen.values():
            rows.append({"arm": name, **_member_stats(member, stage, grammar, base_values,
                                                      base_signals, stage.eligible, stage.labels),
                         "weight": member["weight"]})
    return pd.DataFrame(rows)


def _headline(results: dict) -> dict:
    paired = results["paired"]
    return {
        "stage": results["stage"],
        "dfq_minus_initial": paired["dfq-initial"],
        "dfq_minus_random": paired["dfq-random"],
        "new_only_minus_initial": paired["new_only-initial"],
        "reality_check": results.get("reality_check"),
    }
