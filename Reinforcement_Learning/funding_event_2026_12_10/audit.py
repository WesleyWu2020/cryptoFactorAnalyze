"""Unlabeled audit of the local ``funding_events`` store and of the PIT Top50 pool.

Nothing in this module reads a return, a label or a candidate score. It answers
five questions the registration is allowed to depend on:

1. Is the raw settlement stream observed, interpolated, duplicated or missing?
2. Where does the cadence change, and how is that told apart from a dropped event?
3. Does every PIT Top50 coin-day resolve a usable 24h window before the cutoff?
4. Does the cutoff-aligned daily mean differ from the legacy daily mean?
5. Is the event-level construction distinct from what the research ledger holds?

The answer to (5) is a documentation read, not a computation; it is summarised
here from ``outputs/factor_mine_semantic_log.jsonl`` and the factor scripts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, signal


def _table(path=common.DATA) -> dict[str, pd.DataFrame]:
    return {
        "funding": pd.read_hdf(path, "funding_events"),
        "panel": pd.read_hdf(path, "research_panel_daily"),
        "contracts": pd.read_hdf(path, "futures_contracts"),
    }


def _utc_naive(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert("UTC").dt.tz_localize(None)


def by_interval(prepared: pd.DataFrame) -> pd.DataFrame:
    """Coverage by the actual settlement interval, 2024 only."""
    block = prepared[(prepared["funding_time"].dt.year == 2024) & prepared["gap_hours"].notna()].copy()
    block["interval_hours"] = block["gap_hours"].round(3)
    out = block.groupby("interval_hours").agg(
        events=("funding_rate", "size"),
        instruments=("instrument", "nunique"),
        nonfinite_rate=("funding_rate", lambda s: int((~np.isfinite(s)).sum())),
        nonfinite_mark=("mark_price", lambda s: int((~np.isfinite(s)).sum())),
    ).reset_index()
    return out


def by_symbol(prepared: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Per instrument: lifetime, cadence mixture, and PIT Top50 presence in 2024."""
    top = panel[panel["date"].dt.year == 2024]
    rows = []
    for instrument, block in prepared.groupby("instrument", sort=True):
        gaps = block["gap_hours"].dropna()
        days = block["funding_time"].dt.normalize()
        per_day = block.groupby(days).size()
        rows.append({
            "instrument": instrument,
            "first_event": block["funding_time"].min().isoformat(),
            "last_event": block["funding_time"].max().isoformat(),
            "events_2024": int((block["funding_time"].dt.year == 2024).sum()),
            "modal_events_per_day": int(per_day.mode().iloc[0]) if len(per_day) else None,
            "modal_interval_hours": float(gaps.mode().iloc[0]) if len(gaps) else None,
            "max_gap_hours": float(gaps.max()) if len(gaps) else None,
            "untrusted_gaps": int((~block["interval_ok"]).sum()),
            "pit_days_2024": int((top["binance_symbol"] == instrument).sum()),
        })
    return pd.DataFrame(rows).sort_values("instrument").reset_index(drop=True)


def by_month(prepared: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Per month: event volume, cadence mixture and how many Top50 coin-days exist."""
    block = prepared[prepared["funding_time"].dt.year == 2024].copy()
    block["month"] = block["funding_time"].dt.strftime("%Y-%m")
    per_day = block.groupby([block["instrument"], block["funding_time"].dt.normalize()]).size()
    per_day = per_day.rename("n").reset_index().rename(columns={"funding_time": "day"})
    per_day["month"] = per_day["day"].dt.strftime("%Y-%m")
    stats = per_day.groupby("month")["n"].agg(
        coin_days="size", mean_events="mean", min_events="min", max_events="max",
        share_3=lambda s: float((s == 3).mean()),
        share_6=lambda s: float((s == 6).mean()),
        share_hourly=lambda s: float((s >= 20).mean()),
    ).reset_index()
    top = panel[panel["date"].dt.year == 2024].copy()
    top["month"] = top["date"].dt.strftime("%Y-%m")
    counts = top.groupby("month").size().rename("pit_coin_days").reset_index()
    return stats.merge(counts, on="month", how="outer").sort_values("month").reset_index(drop=True)


def cadence_changes(prepared: pd.DataFrame) -> dict:
    """Separate a real cadence change from a dropped settlement.

    A cadence change keeps every gap at a trusted duration and only changes how
    many of them fall inside one UTC day. A dropped settlement instead leaves a
    gap of twice (or more) the surrounding interval. The two are counted
    separately, and a single gap above the trusted set is reported as a missing
    event rather than as a schedule change.
    """
    block = prepared[prepared["funding_time"].dt.year == 2024].copy()
    per_day = block.groupby([block["instrument"], block["funding_time"].dt.normalize()]).size()
    per_day = per_day.rename("n").reset_index()
    per_day = per_day.sort_values(["instrument", "funding_time"])
    per_day["previous"] = per_day.groupby("instrument")["n"].shift(1)
    changed = per_day[per_day["previous"].notna() & (per_day["n"] != per_day["previous"])]
    untrusted = block[~block["interval_ok"]]
    above = block[block["gap_hours"] > max(common.TRUSTED_INTERVALS_HOURS) + 1e-3]
    return {
        "days_with_changed_event_count": int(len(changed)),
        "instruments_with_changed_count": int(changed["instrument"].nunique()),
        "untrusted_interval_events": int(len(untrusted)),
        "untrusted_examples": [
            {"instrument": row.instrument, "funding_time": row.funding_time.isoformat(),
             "gap_hours": None if pd.isna(row.gap_hours) else float(row.gap_hours)}
            for row in untrusted.head(10).itertuples()
        ],
        "gaps_above_trusted_max": int(len(above)),
        "max_gap_hours_2024": float(block["gap_hours"].max()),
        "note": (
            "a dropped settlement would appear as a gap of 2x the surrounding interval; "
            "no 2024 gap exceeds the trusted maximum, so the window gate is never "
            "triggered by an interval in this sample"
        ),
    }


def pit_coverage(prepared: pd.DataFrame, panel: pd.DataFrame, folds) -> dict:
    """Share of PIT Top50 coin-days that resolve a usable window before the cutoff."""
    top = panel[panel["date"].dt.year == 2024].copy()
    top["date"] = pd.to_datetime(top["date"]).dt.normalize()
    dates = pd.DatetimeIndex(sorted(top["date"].unique()))
    symbols = sorted(top["binance_symbol"].unique())
    matrices = signal.window_matrices(prepared, dates, symbols)
    gate = matrices["gate"].reindex(index=dates, columns=symbols)
    count = matrices["count"].reindex(index=dates, columns=symbols)

    membership = top.pivot_table(index="date", columns="binance_symbol", values="funding_event_count",
                                 aggfunc="size", fill_value=0).astype(bool)
    membership = membership.reindex(index=dates, columns=symbols, fill_value=False)

    inside = gate.to_numpy() & membership.to_numpy()
    eligible = membership.to_numpy()
    counts = count.to_numpy()

    rows = {}
    for index, (start, end) in enumerate(folds):
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        rows[f"fold{index}"] = {
            "start": start, "end": end,
            "pit_coin_days": int(eligible[mask].sum()),
            "usable_coin_days": int(inside[mask].sum()),
            "coverage": float(inside[mask].sum() / max(eligible[mask].sum(), 1)),
            "zero_events": int((eligible & (counts == 0))[mask].sum()),
            "one_or_two_events": int((eligible & (counts > 0) & (counts < common.MIN_EVENTS))[mask].sum()),
            "days": int(mask.sum()),
        }
    overall = {
        "pit_coin_days": int(eligible.sum()),
        "usable_coin_days": int(inside.sum()),
        "coverage": float(inside.sum() / max(eligible.sum(), 1)),
    }
    return {"folds": rows, "overall": overall,
            "min_fold_coverage": min(r["coverage"] for r in rows.values())}


def daily_reconciliation(prepared: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """Cutoff-aligned daily mean versus the legacy ``funding_rate_mean``.

    Both are means of the same UTC day's raw rates. The cutoff can only remove an
    event after 23:50, and this grid settles on the hour with the latest at 23:00,
    so the two should agree exactly; the check is what proves it.
    """
    top = panel[panel["date"].dt.year == 2024].copy()
    top["date"] = pd.to_datetime(top["date"]).dt.normalize()
    dates = pd.DatetimeIndex(sorted(top["date"].unique()))
    symbols = sorted(top["binance_symbol"].unique())
    matrices = signal.window_matrices(prepared, dates, symbols)
    rebuilt = matrices["daily_mean"].reindex(index=dates, columns=symbols)

    legacy = panel.pivot(index="date", columns="binance_symbol", values="funding_rate_mean")
    legacy = legacy.reindex(index=dates, columns=symbols).astype(float)
    legacy = legacy.where(rebuilt.notna())

    difference = (rebuilt - legacy).abs()
    compared = int(legacy.notna().sum().sum())
    maximum = float(np.nanmax(difference.to_numpy())) if compared else None
    return {
        "coin_days_compared": compared,
        "max_abs_difference": maximum,
        "cells_differing": int((difference > 1e-12).sum().sum()),
        "events_after_cutoff_2024": int(
            (prepared["funding_time"].dt.year == 2024).mul(
                prepared["funding_time"].dt.hour * 60 + prepared["funding_time"].dt.minute
                > 23 * 60 + 50).sum()),
        "note": (
            "identical by construction when every settlement is on the hour and no "
            "settlement falls after the cutoff; the daily control is therefore the "
            "legacy daily mean, not a cutoff-adjusted variant"
        ),
    }


def duplication() -> dict:
    """What the project already holds on funding, read from its own ledger."""
    return {
        "existing_funding_factors": [
            {"file": "factor_analyse/factor_mining/funding_settlement_squeeze_factor.py",
             "construction": "rank_cs(daily mean funding) x pre-settlement 5m sell-pressure absorption",
             "verdict": "STATISTICAL_REJECT 2026-10-07, rb=3 IS RankIC -0.0116",
             "overlap": "shares the daily-mean funding level; does not use the "
                        "last-versus-earlier settlement change or the settlement interval"},
            {"file": "factor_analyse/factor_mining/funding_price_conflict_factor.py",
             "construction": "funding sign x relative-price sign disagreement over an event window",
             "verdict": "registered state/control family, no independent alpha claimed",
             "overlap": "uses sign agreement, not the within-window spread of settlements"},
        ],
        "research_ledger": [
            {"entry": "funding level / carry", "verdict": "STATISTICAL_REJECT, RankIC -0.0017"},
            {"entry": "funding deviation revert", "verdict": "STATISTICAL_REJECT, RankIC -0.007"},
            {"entry": "Funding_Volatility_Premium_20d", "verdict": "STATISTICAL_REJECT, RankIC +0.0055"},
            {"entry": "funding crowding as conditioning state",
             "verdict": "REDUNDANCY_REJECT, cross-sectional rank correlation 0.9726"},
        ],
        "distinctness": (
            "the registered construction is an intra-window ordering statistic: the "
            "last settlement against the coin's own earlier settlements inside one "
            "24h window, each rescaled by its own settlement interval. None of the "
            "listed factors uses event order or the settlement interval; the "
            "level, deviation, volatility and sign-agreement roles are all separate."
        ),
        "prior_dimension_note": (
            "the semantic log closes the funding dimension after three rejected roles "
            "plus one redundant conditioning role. This round is the fourth role "
            "(event ordering) and is registered as an independent test, not a "
            "re-opening of the rejected ones."
        ),
    }


def execute(out_dir: Path | None = None) -> dict:
    out = Path(out_dir) if out_dir is not None else common.AUDITS / "data"
    out.mkdir(parents=True, exist_ok=True)
    tables = _table()
    funding = tables["funding"].copy()
    funding["funding_time"] = pd.to_datetime(funding["funding_time"], utc=True)
    funding["symbol"] = funding["symbol"].astype(str)
    panel = tables["panel"].copy()
    panel["date"] = _utc_naive(panel["date"]).dt.normalize()
    panel["binance_symbol"] = panel["binance_symbol"].astype(str)
    contracts = tables["contracts"].copy()

    prepared = signal.prepare(funding.rename(columns={"symbol": "instrument"}))

    intervals = by_interval(prepared)
    symbols = by_symbol(prepared, panel)
    months = by_month(prepared, panel)
    intervals.to_csv(out / "by_interval.csv", index=False)
    symbols.to_csv(out / "by_symbol.csv", index=False)
    months.to_csv(out / "by_month.csv", index=False)

    year = prepared["funding_time"].dt.year
    summary = {
        "store": {
            "rows": int(len(funding)),
            "instruments": int(funding["symbol"].nunique()),
            "first": funding["funding_time"].min().isoformat(),
            "last": funding["funding_time"].max().isoformat(),
            "duplicate_keys": int(funding.duplicated(["funding_time", "symbol", "rate_type"]).sum()),
            "duplicate_time_symbol": int(funding.duplicated(["funding_time", "symbol"]).sum()),
            "rate_type": {str(k): int(v) for k, v in funding["rate_type"].value_counts().items()},
            "interpolated_events": [
                {"funding_time": row.funding_time.isoformat(), "symbol": row.symbol,
                 "funding_rate": float(row.funding_rate)}
                for row in funding[funding["rate_type"] != "Regular"].itertuples()
            ],
            "nonfinite_rate": int((~np.isfinite(funding["funding_rate"])).sum()),
            "nonpositive_mark_price": int((~np.isfinite(funding["mark_price"])
                                           | (funding["mark_price"] <= 0)).sum()),
            "mark_price_missing_by_year": {
                str(int(y)): int((~np.isfinite(g["mark_price"])).sum())
                for y, g in funding.assign(year=funding["funding_time"].dt.year).groupby("year")},
        },
        "grid": {
            "minute_values": sorted(int(v) for v in funding["funding_time"].dt.minute.unique()),
            "second_values": sorted(int(v) for v in funding["funding_time"].dt.second.unique()),
            "hour_histogram": {str(int(k)): int(v)
                               for k, v in funding["funding_time"].dt.hour.value_counts().sort_index().items()},
            "note": ("every timestamp lands on an exact UTC hour; the raw store therefore "
                     "records settlement instants on the exchange grid, not publication times"),
        },
        "cadence": cadence_changes(prepared),
        "coverage_2024": pit_coverage(prepared, panel, common.SEGMENTS),
        "daily_reconciliation": daily_reconciliation(prepared, panel),
        "contracts": {
            "rows": int(len(contracts)),
            "contract_type": {str(k): int(v) for k, v in contracts["contract_type"].value_counts().items()},
            "status": {str(k): int(v) for k, v in contracts["status"].value_counts().items()},
            "funding_symbols_without_contract": sorted(
                set(funding["symbol"].unique()) - set(contracts["binance_symbol"].astype(str).unique())),
            "pit_symbols_without_contract": sorted(
                set(panel["binance_symbol"].unique()) - set(contracts["binance_symbol"].astype(str).unique())),
        },
        "duplication": duplication(),
        "fingerprints": {
            "data": common.data_fingerprint(),
            "registration": common.registration_digest(),
        },
        "per_year_events": {str(int(y)): int(n) for y, n in year.value_counts().sort_index().items()},
    }
    common.dump(out / "summary.json", summary)
    return summary
