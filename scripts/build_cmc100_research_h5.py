"""Build a CMC100 research HDF5 store without touching the frozen CMC50 store.

Inputs (read only):
  data/crypto_quant.h5                       main store (klines/funding/cmc tables)
  outputs/cmc100_expansion/universe_monthly_cmc100.csv  verified CMC100 universe

Output:
  data/crypto_quant_cmc100_research.h5       main tables + CMC100 universe/panel

The new store shares the same schema as the main store so that the existing
DataProvider and Genetic_Algorithm stage loaders can read it directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.crypto_quant.panel import (  # noqa: E402
    build_funding_schedule,
    build_research_panel,
    last_complete_panel_date,
)
from data.crypto_quant.schemas import TABLE_SPECS, normalize_table  # noqa: E402
from data.crypto_quant.store import CryptoQuantStore  # noqa: E402

MAIN_H5 = ROOT / "data" / "crypto_quant.h5"
UNIVERSE_CSV = ROOT / "outputs" / "cmc100_expansion" / "universe_monthly_cmc100.csv"
DEFAULT_OUTPUT = ROOT / "data" / "crypto_quant_cmc100_research.h5"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_universe() -> pd.DataFrame:
    universe = pd.read_csv(
        UNIVERSE_CSV,
        parse_dates=["decision_date", "effective_date", "effective_end_date"],
    )
    expected = list(TABLE_SPECS["universe_monthly"].columns)
    missing = set(expected) - set(universe.columns)
    if missing:
        raise ValueError(f"cmc100 universe missing columns: {sorted(missing)}")
    universe = universe[expected].copy()
    if universe.duplicated(["effective_date", "binance_symbol"]).any():
        raise ValueError("duplicate effective_date/binance_symbol in cmc100 universe")
    per_month = universe.groupby("effective_date")["binance_symbol"].nunique()
    if per_month.min() < 50 or per_month.max() > 100:
        raise ValueError("cmc100 universe monthly size out of range")
    return normalize_table("universe_monthly", universe)


def build_panel(universe: pd.DataFrame, klines: pd.DataFrame, funding: pd.DataFrame, panel_end: date) -> pd.DataFrame:
    schedule = build_funding_schedule(universe, funding, panel_end)
    panel = build_research_panel(
        universe, klines, funding, panel_end, funding_schedule=schedule
    )
    panel = panel.merge(
        universe[["effective_date", "binance_symbol", "decision_date", "market_cap_rank"]],
        left_on=["universe_effective_date", "binance_symbol"],
        right_on=["effective_date", "binance_symbol"],
        how="left",
    ).drop(columns=["effective_date"])
    for column in ("funding_rate_sum", "funding_rate_mean", "funding_rate_last"):
        panel[column] = pd.to_numeric(panel[column], errors="coerce").astype("float64")
    panel = normalize_table("research_panel_daily", panel)
    return panel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-h5", type=Path, default=MAIN_H5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing output store")
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output == args.main_h5.expanduser().resolve():
        raise SystemExit("refusing to overwrite the frozen main store")
    if output.exists() and not args.force:
        raise SystemExit(f"output exists (use --force to rebuild): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    source = CryptoQuantStore(args.main_h5)
    klines = source.read("klines_daily")
    funding = source.read("funding_events")
    panel_end = pd.to_datetime(klines["date"]).max().date()
    universe = load_universe()
    print(f"cmc100 universe: {len(universe)} rows, {universe['binance_symbol'].nunique()} symbols, "
          f"{universe['decision_date'].nunique()} months, per-month "
          f"{universe.groupby('effective_date')['binance_symbol'].nunique().min()}-"
          f"{universe.groupby('effective_date')['binance_symbol'].nunique().max()}", flush=True)

    panel = build_panel(universe, klines, funding, panel_end)
    print(f"research panel: {len(panel)} rows, {panel['binance_symbol'].nunique()} symbols, "
          f"dates {panel['date'].min().date()}..{panel['date'].max().date()}, "
          f"eligible/day {panel.groupby('date')['binance_symbol'].nunique().mean():.2f}", flush=True)

    # Copy the main store so all unchanged tables (klines, funding, cmc) stay byte-identical.
    temporary = output.with_name(f".{output.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    shutil.copy2(args.main_h5, temporary)

    target = CryptoQuantStore(temporary)
    target.replace("universe_monthly", universe)
    target.replace("research_panel_daily", panel)

    metadata = target.read_metadata()
    counts = {name: len(target.read(name)) for name in TABLE_SPECS}
    ranges = {}
    for name, spec in TABLE_SPECS.items():
        frame = target.read(name)
        date_columns = [c for c in spec.columns if c in {"date", "decision_date", "effective_date", "funding_time"}]
        if frame.empty or not date_columns:
            ranges[name] = None
        else:
            column = date_columns[0]
            ranges[name] = {"min": str(frame[column].min()), "max": str(frame[column].max())}
    complete = last_complete_panel_date(target.read("research_panel_daily"))
    metadata.update({
        "universe_top_n": 100,
        "universe_source": str(UNIVERSE_CSV.relative_to(ROOT)),
        "derived_from_main_h5_sha256": _sha256(args.main_h5),
        "table_row_counts": counts,
        "table_date_ranges": ranges,
        "last_complete_panel_date": complete.date().isoformat() if complete is not None else None,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    target.write_metadata(metadata)

    if output.exists():
        output.unlink()
    temporary.rename(output)
    print(json.dumps({
        "output": str(output),
        "rows": len(panel),
        "symbols": int(panel["binance_symbol"].nunique()),
        "last_complete_panel_date": metadata["last_complete_panel_date"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
