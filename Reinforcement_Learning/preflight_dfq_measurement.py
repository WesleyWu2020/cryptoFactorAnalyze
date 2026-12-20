"""DFQ preflight on synthetic panels and archived evidence. No live data entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.grouping import target_weights
from factor_common.profiles import resolve_profile

from .dfq_v6 import common
from .pool import normalize

DEVELOPMENT_END = pd.Timestamp("2025-12-31")
EXCLUSION_KEYS = ("outside_pit", "quality", "base_nonfinite", "candidate_nonfinite", "risk_unavailable")
EXECUTION = {**common.EXECUTION, "rebalance_days": 3, "factor_direction": 1}
RISK_LOW, RISK_HIGH = 0.80, 1.25
RISK_SHARE = 0.80
RISK_DAYS = 60
OVERLAY_WEIGHT = 0.10


def _utc_dates(index) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.to_datetime(index, utc=True)).normalize().tz_localize(None)
    if dates.has_duplicates or dates.hasnans:
        raise ValueError("duplicate or invalid UTC date")
    if len(dates) and dates.max() > DEVELOPMENT_END:
        raise ValueError("development dates only")
    return dates


def _daily(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.columns.has_duplicates:
        raise ValueError("duplicate symbol")
    return frame.set_axis(_utc_dates(frame.index)).sort_index().sort_index(axis=1)


def common_scores(base, candidate, pit, quality, risk_available) -> dict:
    """Build diagnostic score arms on the PIT axes for the expected signal days.

    The caller supplies the fixed rebalance-day panel for the risk gate. A failed
    flag leaves diagnostic scores intact without certifying the day.
    """
    pit = _daily(pit)
    if pit.empty:
        raise ValueError("the expected PIT coin-date axes are empty")
    axes = dict(index=pit.index, columns=pit.columns)
    pit = pit.eq(True).fillna(False).astype(bool)
    quality = _daily(quality).reindex(**axes).eq(True).fillna(False).astype(bool)
    risk_available = _daily(risk_available).reindex(**axes).eq(True).fillna(False).astype(bool)
    base = _daily(base).reindex(**axes)
    candidate = _daily(candidate).reindex(**axes)

    # First failed condition is the recorded reason. This partitions the canonical axes.
    excluded = {}
    support = pd.DataFrame(True, **axes)
    conditions = (pit, quality, np.isfinite(base), np.isfinite(candidate), risk_available)
    for key, condition in zip(EXCLUSION_KEYS, conditions, strict=True):
        excluded[key] = support & ~condition
        support = support & condition

    day_counts = pd.DataFrame({"pit": pit.sum(axis=1), "common": support.sum(axis=1)})
    day_counts["fraction"] = day_counts["common"] / day_counts["pit"].replace(0, np.nan)
    variable = pd.DataFrame({name: frame.where(support).nunique(axis=1).gt(1)
                             for name, frame in (("base", base), ("candidate", candidate))})
    day_counts["signals_variable"] = variable.all(axis=1)
    day_counts["pass"] = ((day_counts["common"] >= 10) & day_counts["fraction"].ge(.80)
                          & day_counts["signals_variable"])

    def standardize(frame):
        z = normalize(frame.to_numpy(dtype=float), support.to_numpy(), fill=False)
        return pd.DataFrame(z, **axes)

    zb, zc = standardize(base), standardize(candidate)
    scores = {"base": zb, "replacement": zc,
              "overlay": (1 - OVERLAY_WEIGHT) * zb + OVERLAY_WEIGHT * zc,
              "zero": zb.copy()}
    profile = resolve_profile("perp_1d", EXECUTION)
    targets = {arm: target_weights(score, profile)["long_short"] for arm, score in scores.items()}
    return {"support": support, "excluded": excluded, "days": day_counts,
            "scores": scores, "targets": targets}


def _risk_dates(day) -> pd.DatetimeIndex:
    day = _utc_dates([day])[0]
    return pd.date_range(end=day - pd.Timedelta(days=1), periods=RISK_DAYS, freq="D")


def _risk_covariance(daily: pd.DataFrame, day, symbols) -> np.ndarray | None:
    prior = daily.reindex(index=_risk_dates(day), columns=symbols)
    if prior.empty or not np.isfinite(prior.to_numpy(dtype=float)).all():
        return None
    sample = prior.cov().to_numpy()
    return .5 * sample + .5 * np.diag(np.diag(sample))


def risk_covariance(history: pd.DataFrame, day, symbols) -> np.ndarray | None:
    return _risk_covariance(_daily(history), day, symbols)


def active_risk(result: dict, history: pd.DataFrame) -> pd.DataFrame:
    """Use the same lagged covariance for both differences from the common base."""
    daily = _daily(history)
    targets = result["targets"]
    support = result["support"]
    rows = []
    for day, row in support.iterrows():
        values = {}
        symbols = row.index[row]
        cov = _risk_covariance(daily, day, symbols) if result["days"].loc[day, "pass"] else None
        for arm in ("replacement", "overlay"):
            if cov is None:
                values[arm] = np.nan
                continue
            delta = (targets[arm].loc[day, symbols] - targets["base"].loc[day, symbols]).to_numpy()
            values[arm] = float(np.sqrt(max(float(delta @ cov @ delta), 0)))
            values[f"{arm}_active_l1"] = float(np.abs(delta).sum())
            values[f"{arm}_max_abs_active_weight"] = float(np.abs(delta).max())
            weights = targets[arm].loc[day, symbols]
            values[f"{arm}_long_gross"] = float(weights.clip(lower=0).sum())
            values[f"{arm}_short_gross"] = float(-weights.clip(upper=0).sum())
            values[f"{arm}_net"] = float(weights.sum())
        rows.append(values)
    return pd.DataFrame(rows, index=support.index)


def risk_gate(risk: pd.DataFrame) -> dict:
    pairs = risk[["replacement", "overlay"]].to_numpy(dtype=float)
    n = len(pairs)
    valid = n > 0 and bool((np.isfinite(pairs) & (pairs >= 0)).all())
    ratios = np.divide(pairs[:, 1], pairs[:, 0], out=np.full(n, np.nan),
                       where=(pairs > 0).all(axis=1))
    aligned = int(((ratios >= RISK_LOW) & (ratios <= RISK_HIGH)).sum())
    rms = np.sqrt(np.mean(pairs**2, axis=0)) if valid else None
    rms_ratio = float(rms[1] / rms[0]) if rms is not None and rms[0] > 0 else None
    share = aligned / n if n else 0.0
    return {"days": n, "aligned_days": aligned, "aligned_share": share,
            "rms_ratio": rms_ratio, "all_available": valid,
            "passed": bool(rms_ratio is not None and RISK_LOW <= rms_ratio <= RISK_HIGH
                           and share >= RISK_SHARE)}


def archive_evidence(runs: Path) -> dict:
    """Inspect only named archived summaries and base/zero-weight account files."""
    candspace = runs / "candspace_sample_2026-12-10"
    v6 = runs / "dfq_v6_fix_2026-12-10"
    summary_path = candspace / "ledger/window.json"
    gate_path = runs.parent / "audits/candspace_sample_2026-12-10/gates.json"
    v6_path = v6 / "improve2/label_free.json"
    registration = candspace / "prereg.json"
    summary, gates, v6_label_free = map(common.load, (summary_path, gate_path, v6_path))
    source_refs = [common.file_receipt(path)
                   for path in (summary_path, gate_path, v6_path, registration)]
    identity = {}
    for book in ("long_short", "long_only"):
        for scenario in ("gross", "trading_net", "all_costs"):
            left, right = (candspace / "ledger" / f"pooled_is_{arm}_{book}_{scenario}.csv"
                           for arm in ("base", "zeroweight"))
            pair = [common.file_receipt(path) for path in (left, right)]
            source_refs.extend(pair)
            # Byte equality covers every date and cash-flow column without evaluating returns.
            dates = _utc_dates(pd.read_csv(left, usecols=["date"])["date"])
            archive_check = summary["zero_weight_identity"][f"{book}:{scenario}"]
            identity[f"{book}:{scenario}"] = {
                "days": len(dates), "first_date": dates.min().date().isoformat(),
                "last_date": dates.max().date().isoformat(),
                "bytes_equal": pair[0]["sha256"] == pair[1]["sha256"],
                "archived_return_identity": archive_check,
            }
    return {
        "sources": source_refs,
        "candspace": {"eligibility_coverage": gates["coverage"],
                      "label_free_gate_passed": gates["passed"],
                      "score_dates": summary["score_dates"],
                      "eligible_coin_days": summary["eligible_coin_days"],
                      "first_signal": summary["first_signal"], "last_signal": summary["last_signal"]},
        "v6_common_support": v6_label_free["common_support"],
        "historical_zero_weight_passed": all(
            row["bytes_equal"] and row["days"] > 0
            and row["days"] == row["archived_return_identity"]["days"]
            and row["archived_return_identity"]["dates_equal"]
            and row["archived_return_identity"]["max_abs_diff"] == 0.0
            for row in identity.values()
        ),
        "zero_weight_account_identity": identity,
        "next_design": {
            "common_coin_day_keys": "unavailable", "active_risk_alignment": "unavailable",
            "required_missing_evidence": [
                "a registered candidate and its directed coin-day scores",
                "canonical PIT, quality, joint support and exclusion masks keyed by UTC date and symbol",
                "three arms' target weights and deltas, with as-of 60-day covariance inputs",
                "archived per-symbol position quantities, executions and funding detail for identity",
            ],
        },
        "budget": {"new_return_label_queries": 0, "new_return_ledgers": 0,
                   "new_ppo_training": 0, "opened_2026": False},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    evidence = archive_evidence(common.FIX_RUNS.parent)
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "archive_check.json"
    common.dump(output, evidence)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
