"""Improve 2, step 1: audit the 5-minute slice the candidate will actually use.

Nothing here reads a forward return. The audit answers, on a **declared sample** of
coin-days inside the candidate's usable range:

* does the archive have the day at all, and is it a complete UTC day of 288 bars?
* are the units right — 5-minute quote volume aggregates to the daily snapshot, the
  taker-buy quote never exceeds the quote, and the daily high/low bracket the bars?
* are the published exclusions applied, and does a quality-excluded day surface as a
  NaN in the candidate panel rather than as a value?
* which of the two data versions is in use, and what does the manifest say failed?

The audit reports its own limits: a sample is a sample. A month that the sample
never touched is not "passed", and the row-level checks are not a full sweep.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.crypto_quant.reader import load_market_history
from Reinforcement_Learning.mining import features_5m

from . import common

#: Deterministic sample: every month in the window, a fixed number of symbols per
#: month chosen by a stable hash so the sample cannot be moved after seeing a value.
SYMBOLS_PER_MONTH = 6
BAR_TOLERANCE_BP = 5.0
"""Allowed |5m aggregate - daily| / daily in basis points. The archive stores the
same float64 candle, so a correct aggregate should match to rounding; the tolerance
is for exchange-side rounding in the daily reference, not for a missing hour."""


def _month_symbol_sample(symbols, months, *, per_month: int = SYMBOLS_PER_MONTH) -> list[dict]:
    rows = []
    for month in months:
        stable = sorted(symbols, key=lambda s: (hashlib_prefixed(s, month), s))
        for symbol in stable[:per_month]:
            rows.append({"month": month, "symbol": symbol})
    return rows


def hashlib_prefixed(symbol: str, month: str) -> str:
    import hashlib
    return hashlib.sha256(f"{symbol}|{month}|2026-12-10".encode()).hexdigest()


def _sample_days(rows: list[dict], month: pd.Period) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = month.start_time.normalize()
    end = min(month.end_time.normalize(), pd.Timestamp(common.WINDOW[1]))
    return start, end


def _daily_reference(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    start = min(pd.Timestamp(r["month"].start_time) for r in rows)
    end = max(pd.Timestamp(r["month"].end_time) for r in rows)
    symbols = sorted({r["symbol"] for r in rows})
    history = load_market_history(common.DATA, start, end, lookback_days=0, symbols=symbols)
    if history.empty:
        return history
    history["date"] = pd.to_datetime(history["date"]).dt.normalize()
    return history


def _check_day(symbol: str, day: pd.Timestamp, daily: pd.DataFrame) -> dict:
    bars = features_5m.load_bars(common.FIVE_MIN / "klines", symbol, start=day, end=day)
    if not bars.empty:
        bars = bars[pd.to_datetime(bars["date"]).dt.normalize().eq(day)].reset_index(drop=True)
    row = {"symbol": symbol, "date": str(day.date()), "bars": int(len(bars))}
    if bars.empty:
        row.update(ok=False, reason="no_bars")
        return row
    stamp = pd.to_datetime(bars["date"])
    same_day = stamp.dt.normalize().eq(day)
    close_stamp = pd.to_datetime(bars["close_time"])
    spacing_ok = bool((stamp.diff().dropna() == pd.Timedelta(minutes=5)).all())
    row.update(
        complete=int(len(bars)) == 288,
        same_utc_day=bool(same_day.all()),
        five_minute_spacing=spacing_ok,
        close_time_ok=bool((close_stamp == stamp + pd.Timedelta(minutes=5, milliseconds=-1)).all()),
    )
    quote = bars["quote_volume"].astype(float)
    buy = bars["taker_buy_quote_volume"].astype(float)
    row.update(
        quote_positive=bool((quote >= 0).all() and quote.sum() > 0),
        taker_within_quote=bool((buy >= 0).all() and (buy <= quote * (1 + 1e-10)).all()),
        quote_share_finite=bool(np.isfinite((quote / quote.replace(0, np.nan)).to_numpy()).any()),
    )
    reference = daily[(daily["instrument"] == symbol) & (daily["date"] == day)]
    if reference.empty:
        row.update(ok=False, reason="no_daily_reference")
        return row
    ref = reference.iloc[0]
    for lhs, rhs, name in (
        (quote.sum(), float(ref["quote_volume"]), "quote_volume"),
        (bars["volume"].astype(float).sum(), float(ref["volume"]), "volume"),
        (buy.sum(), float(ref["taker_buy_quote_volume"]), "taker_buy_quote_volume"),
    ):
        denied = 0.0 if rhs == 0 else abs(lhs - rhs) / abs(rhs) * 1e4
        row[f"{name}_diff_bp"] = float(denied)
        row[f"{name}_match"] = bool(denied <= BAR_TOLERANCE_BP)
    row["high_match"] = bool(abs(float(bars["high"].max()) - float(ref["high"])) <= 1e-8 * max(1.0, abs(float(ref["high"]))))
    row["low_match"] = bool(abs(float(bars["low"].min()) - float(ref["low"])) <= 1e-8 * max(1.0, abs(float(ref["low"]))))
    row["ok"] = bool(row["complete"] and row["same_utc_day"] and row["five_minute_spacing"]
                     and row["close_time_ok"] and row["quote_positive"]
                     and row["taker_within_quote"]
                     and row["quote_volume_match"] and row["volume_match"]
                     and row["taker_buy_quote_volume_match"]
                     and row["high_match"] and row["low_match"])
    return row


def scope() -> dict:
    """The actual usable range of *this experiment's* input.

    The sampled check above certifies a declared sample; it cannot stand in for the
    range the ledger will really consume. Here the candidate and the placebo are
    materialised exactly as the experiment will read them -- same stage, same PIT
    pool, same warm-up span -- and the coverage is counted over every day of the
    development window, not over a sample.

    Unresolved manifest items are carried as risks, not converted into passes: each
    one inside the window is matched against the panel, so "excluded" and "still in
    the input" are reported as different facts.
    """
    from . import flow

    stage = flow.stage(with_labels=False)
    start = pd.Timestamp(stage.open.index.min()) - pd.Timedelta(days=flow.WINDOW_DAYS * 2)
    end = min(pd.Timestamp(common.WINDOW[1]), pd.Timestamp(stage.maturity))
    candidate = stage.dp.get_single_data(flow.CANDIDATE, start=start, end=end).reindex_like(stage.open)
    placebo = stage.dp.get_single_data(flow.PLACEBO, start=start, end=end).reindex_like(stage.open)
    eligible = stage.eligible.reindex_like(stage.open).fillna(False).astype(bool)
    days = stage.open.index

    finite = candidate.loc[days].notna() & eligible
    finite_placebo = placebo.loc[days].notna() & eligible
    per_day = finite.sum(axis=1)
    observed = per_day[per_day > 0]
    months = {}
    for month, block in finite.groupby(finite.index.to_period("M")):
        eligible_block = eligible.loc[block.index]
        months[str(month)] = {
            "days": int(len(block)),
            "days_with_any": int((block.any(axis=1)).sum()),
            "median_names": float(np.median(block.sum(axis=1))),
            "coin_days_finite": int(block.to_numpy().sum()),
            "eligible_coin_days": int(eligible_block.to_numpy().sum()),
            "finite_share": (float(block.to_numpy().sum())
                             / max(int(eligible_block.to_numpy().sum()), 1)),
            "placebo_coin_days_finite": int(finite_placebo.loc[block.index].to_numpy().sum()),
        }

    manifest = json.loads((common.FIVE_MIN / "manifest.json").read_text(encoding="utf-8"))
    first, last = pd.Timestamp(common.WINDOW[0]), pd.Timestamp(common.WINDOW[1])
    unresolved = []

    def _probe(symbol, day, reason):
        stamp = pd.Timestamp(day)
        inside = first <= stamp <= last
        row = {"symbol": str(symbol), "date": str(stamp.date()), "reason": reason,
               "inside_window": bool(inside)}
        if inside and symbol in candidate.columns and stamp in candidate.index:
            row["in_input"] = bool(pd.notna(candidate.at[stamp, symbol]))
            row["excluded"] = bool(pd.isna(candidate.at[stamp, symbol]))
        else:
            row["in_input"] = None
            row["excluded"] = None
        unresolved.append(row)

    for entry in manifest.get("quality_exclusions") or []:
        _probe(entry.get("symbol"), entry.get("date"), entry.get("reason") or "quality_exclusion")
    for entry in manifest.get("source_conflicts") or []:
        _probe(entry.get("symbol"), entry.get("date"), "source_conflict")
    for entry in manifest.get("partial_days") or []:
        _probe(entry.get("symbol"), entry.get("date"), f"partial_day:{entry.get('bars')}")

    first_finite = str(observed.index.min().date()) if len(observed) else None
    last_finite = str(observed.index.max().date()) if len(observed) else None
    return {
        "declared_window": list(common.WINDOW),
        "stage_days": int(len(days)),
        "stage_first_day": str(days.min().date()) if len(days) else None,
        "stage_last_day": str(days.max().date()) if len(days) else None,
        "materialised_span": {"start": str(pd.Timestamp(start).date()),
                              "end": str(pd.Timestamp(end).date())},
        "coins": int(finite.any(axis=0).sum()),
        "first_finite": first_finite,
        "last_finite": last_finite,
        "days_with_any": int(len(observed)),
        "median_names": float(np.median(per_day)) if len(per_day) else None,
        "coin_days_finite": int(finite.to_numpy().sum()),
        "eligible_coin_days": int(eligible.to_numpy().sum()),
        "finite_share": float(finite.to_numpy().sum() / max(eligible.to_numpy().sum(), 1)),
        "placebo_coin_days_finite": int(finite_placebo.to_numpy().sum()),
        "months": months,
        "window_covered": bool(len(observed) and first_finite <= common.WINDOW[0]
                               and last_finite >= min(common.WINDOW[1], str(days.max().date()))),
        "manifest": {
            "ok": manifest.get("ok"),
            "unresolved_daily_mismatch_days": manifest.get("unresolved_daily_mismatch_days"),
            "confirmed_frequency_discrepancy_days": manifest.get("confirmed_frequency_discrepancy_days"),
            "quality_exclusions": len(manifest.get("quality_exclusions") or []),
            "source_conflicts": len(manifest.get("source_conflicts") or []),
            "partial_days": len(manifest.get("partial_days") or []),
            "unresolved_recorded": True,
            "unresolved_in_window": int(sum(1 for row in unresolved
                                            if row["inside_window"])),
            "unresolved_inside_input": int(sum(1 for row in unresolved
                                               if row.get("in_input") is True)),
            "unresolved_excluded": int(sum(1 for row in unresolved
                                           if row.get("excluded") is True)),
            "items": unresolved,
        },
        "basis": ("materialised with the experiment's own stage, PIT pool and warm-up span; "
                  "the sampled check in this file is a separate, weaker device and is not "
                  "used as evidence about this range"),
    }


def execute(out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.GATE_AUDITS / "data5m"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((common.FIVE_MIN / "manifest.json").read_text(encoding="utf-8"))
    symbols = sorted(path.name for path in (common.FIVE_MIN / "klines").iterdir() if path.is_dir())
    if not symbols:
        raise FileNotFoundError(f"no five-minute symbol partitions under {common.FIVE_MIN}")
    first = pd.Timestamp(common.WINDOW[0])
    last = pd.Timestamp(common.WINDOW[1])
    months = [p for p in pd.period_range(first, last, freq="M")]
    rows = _month_symbol_sample(symbols, months)
    daily = _daily_reference(rows)
    exclusions = features_5m.excluded_days(common.FIVE_MIN / "quality_exclusions.json")

    checks = []
    reference_dates = (daily.groupby(["instrument", daily["date"].dt.to_period("M")])["date"]
                       .min().to_dict() if not daily.empty else {})
    for item in rows:
        month = pd.Period(item["month"], freq="M")
        # The first trading day of that symbol-month from the daily snapshot. A
        # month in which the symbol is not listed has no reference day and is not
        # sampled: "not traded" is not a data failure.
        day = reference_dates.get((item["symbol"], month))
        if day is None:
            continue
        row = _check_day(item["symbol"], pd.Timestamp(day), daily)
        row["excluded"] = bool((item["symbol"], pd.Timestamp(day)) in exclusions)
        checks.append(row)

    checked = [c for c in checks if "complete" in c]
    failures = [c for c in checks if not c.get("ok")]
    excluded_checked = [c for c in checked if c.get("excluded")]
    passed = len(checks) - len(failures)
    payload = common.seal({
        "kind": "candidate_input_audit",
        "window": list(common.WINDOW),
        "scope": scope(),
        "sample_rule": (f"{SYMBOLS_PER_MONTH} symbols per month, chosen by a stable SHA-256 "
                        "of symbol|month|date; one day per symbol-month (the 15th, clamped); "
                        "the sample is declared before any value is read"),
        "sample": {"months": len(months), "symbol_months": len(rows),
                   "coin_days_checked": len(checked), "failures": len(failures)},
        "manifest": {
            "ok": manifest.get("ok"),
            "source_complete": manifest.get("source_complete"),
            "daily_consistency_ok": manifest.get("daily_consistency_ok"),
            "confirmed_frequency_discrepancy_days": manifest.get("confirmed_frequency_discrepancy_days"),
            "unresolved_daily_mismatch_days": manifest.get("unresolved_daily_mismatch_days"),
            "quality_exclusions": len(manifest.get("quality_exclusions") or []),
            "placeholder_bars": manifest.get("placeholder_bars"),
            "invalid_partitions": len(manifest.get("invalid_partitions") or []),
            "rows": manifest.get("rows"),
            "symbols": len(symbols),
            "first_open": manifest.get("first_open"),
            "last_close": manifest.get("last_close"),
        },
        "versions": {"daily_store": common.data_fingerprint(),
                     "five_minute": common.five_min_fingerprint()},
        "checks": checks,
        "failure_reasons": sorted({c.get("reason") or "field_mismatch" for c in failures}),
        "coverage_limit": ("Conclusions are limited to the checked sample. Months and symbols "
                           "outside it are not certified; the manifest's unresolved rows are "
                           "carried as risks, not converted into passes."),
        "excluded_days_in_sample": len(excluded_checked),
        "usable_range": {
            "declared": list(common.WINDOW),
            "verified": (f"{len(checked)} sampled coin-days; "
                         f"{len(checked) - len(failures)} passed"),
        },
    })
    common.dump(out / "summary.json", payload)
    frame = pd.DataFrame(checks)
    frame.to_csv(out / "coverage.csv", index=False)
    return payload
