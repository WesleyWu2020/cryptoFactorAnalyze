"""Rebuild the daily research panel after the funding cadence-transition fix.

The funding schedule in ``data/crypto_quant/panel.py`` now accepts a mid-day
settlement-cadence switch (for example hourly -> 4h) when the day's observed
events are the exact join of the previous and next day grids.  This script
recomputes ``research_panel_daily`` from the stored ``universe_monthly``,
``klines_daily`` and ``funding_events`` tables (no network access, no raw
event changes) and reports every row whose coverage fields changed.

Usage:
    PYTHONPATH=. ./.venv/bin/python scripts/repair_funding_schedule_cadence_transitions.py \
        --store data/crypto_quant_cmc100_research.h5 [--apply]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data.crypto_quant.panel import build_funding_schedule, build_research_panel
from data.crypto_quant.schemas import TABLE_SPECS
from data.crypto_quant.store import CryptoQuantStore


def build_panel(store_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    store = CryptoQuantStore(store_path)
    old_panel = store.read("research_panel_daily")
    universe = store.read("universe_monthly")
    klines = store.read("klines_daily")
    funding = store.read("funding_events")
    panel_end = pd.to_datetime(old_panel["date"]).max().date()
    schedule = build_funding_schedule(universe, funding, panel_end)
    panel = build_research_panel(universe, klines, funding, panel_end, funding_schedule=schedule)
    panel = panel.merge(
        universe[["effective_date", "binance_symbol", "decision_date", "market_cap_rank"]],
        left_on=["universe_effective_date", "binance_symbol"],
        right_on=["effective_date", "binance_symbol"],
        how="left",
    ).drop(columns=["effective_date"])
    for column in ("funding_rate_sum", "funding_rate_mean", "funding_rate_last"):
        panel[column] = pd.to_numeric(panel[column], errors="coerce").astype("float64")
    panel = panel.reindex(columns=TABLE_SPECS["research_panel_daily"].columns)
    return old_panel, panel.sort_values(["date", "binance_symbol"], kind="stable").reset_index(drop=True)


def diff_panels(old: pd.DataFrame, new: pd.DataFrame) -> list[dict]:
    old = old.sort_values(["date", "binance_symbol"], kind="stable").reset_index(drop=True)
    if len(old) != len(new) or not old[["date", "binance_symbol"]].equals(new[["date", "binance_symbol"]]):
        raise SystemExit("panel key set changed; refusing to apply")
    changes: list[dict] = []
    for column in old.columns:
        left, right = old[column], new[column]
        if left.dtype.kind in "fc" and right.dtype.kind in "fc":
            different = ~((left == right) | (left.isna() & right.isna()))
        else:
            different = ~((left == right) | (left.isna() & right.isna()))
        for index in old.index[different]:
            changes.append({
                "date": str(old.at[index, "date"].date() if hasattr(old.at[index, "date"], "date") else old.at[index, "date"]),
                "binance_symbol": old.at[index, "binance_symbol"],
                "column": column,
                "old": None if pd.isna(old.at[index, column]) else str(old.at[index, column]),
                "new": None if pd.isna(new.at[index, column]) else str(new.at[index, column]),
            })
    return changes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    old_panel, new_panel = build_panel(args.store)
    changes = diff_panels(old_panel, new_panel)
    rows = sorted({(item["date"], item["binance_symbol"]) for item in changes})
    report = {"store": str(args.store), "rows_changed": len(rows), "cell_changes": len(changes), "changes": changes}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.apply and changes:
        store = CryptoQuantStore(args.store)
        store.replace("research_panel_daily", new_panel)
        store.write_metadata({
            "funding_schedule_repair": {
                "date": "2026-12-19",
                "reason": "accept exact mid-day funding cadence switches (hourly -> 4h) joining neighbouring grids",
                "rows_changed": rows,
                "cell_changes": len(changes),
            }
        })
        print(f"applied: replaced research_panel_daily ({len(new_panel)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
