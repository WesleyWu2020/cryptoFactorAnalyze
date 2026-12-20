"""Build the nine intraday panels once, with the truncation comparison in the same pass.

Reading 5m partitions is the only expensive step (about two thousand parquet
files), so each symbol is read exactly once and ``day_features`` is evaluated on
the full frame and on each cutoff frame from that same in-memory copy. That makes
the causality check a pure arithmetic comparison instead of a second I/O pass,
and it removes any chance that the two sides saw different bytes.

The output file uses the ``/ext_features/<name>`` layout that
``Reinforcement_Learning/mining/snapshot_ext.read_feature_panels`` expects, so a
later round can promote these panels into a full ``market_snapshot_ext.h5``
without recomputation. This round does **not** write that 490 MB file: promoting
the panels is a separate, separately-authorized step.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.mining.features_5m import FEATURE_NAMES, day_features, excluded_days, load_bars

from . import common

BAR_START = "2024-01-28"          # one day of lead-in so overnight_gap is defined at the window start
BAR_END = "2025-12-31"


def _eligible_universe() -> list:
    """Symbols that appear anywhere in the daily stage axis; the panel is reindexed onto it anyway."""
    stage = common.stage_for(cache=4)
    return list(stage.open.columns)


def _one(symbol: str, cutoffs: tuple):
    bars = load_bars(common.BARS, symbol, start=BAR_START, end=BAR_END)
    if bars.empty:
        return symbol, None, None
    full = day_features(bars)
    truncated = {cutoff: day_features(bars, cutoff=cutoff) for cutoff in cutoffs}
    return symbol, full, truncated


def build(*, workers: int = 2, cutoffs: tuple = common.CUTOFFS) -> dict:
    symbols = _eligible_universe()
    raw_exclusions = excluded_days(common.ROOT / "data" / "crypto_quant_5m" / "quality_exclusions.json")
    by_symbol: dict[str, set] = {}
    for name, date in raw_exclusions:
        by_symbol.setdefault(name, set()).add(date)

    frames: dict[str, dict[str, pd.Series]] = {name: {} for name in FEATURE_NAMES}
    cut_frames: dict[str, dict[str, dict[str, pd.Series]]] = {
        cutoff: {name: {} for name in FEATURE_NAMES} for cutoff in cutoffs}
    missing = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(lambda symbol: _one(symbol, cutoffs), symbols):
            symbol, full, truncated = result
            if full is None:
                missing.append(symbol)
                continue
            if symbol in by_symbol:
                dropped = by_symbol[symbol]
                full = full.copy()
                full.loc[full.index.isin(dropped)] = np.nan
                truncated = {cutoff: frame.copy() for cutoff, frame in truncated.items()}
                for frame in truncated.values():
                    frame.loc[frame.index.isin(dropped)] = np.nan
            for name in FEATURE_NAMES:
                frames[name][symbol] = full[name]
                for cutoff in cutoffs:
                    cut_frames[cutoff][name][symbol] = truncated[cutoff][name]

    dates = sorted({date for name in FEATURE_NAMES for series in frames[name].values() for date in series.index})
    index = pd.DatetimeIndex(dates)
    names = sorted({symbol for name in FEATURE_NAMES for symbol in frames[name]})
    panels = {name: pd.DataFrame(np.nan, index=index, columns=names, dtype=float) for name in FEATURE_NAMES}
    for name in FEATURE_NAMES:
        for symbol, series in frames[name].items():
            panels[name].loc[series.index, symbol] = series.to_numpy(dtype=float)

    cut_panels = {cutoff: {name: pd.DataFrame(np.nan, index=index, columns=names, dtype=float)
                           for name in FEATURE_NAMES} for cutoff in cutoffs}
    for cutoff in cutoffs:
        for name in FEATURE_NAMES:
            for symbol, series in cut_frames[cutoff][name].items():
                cut_panels[cutoff][name].loc[series.index, symbol] = series.to_numpy(dtype=float)

    return {"panels": panels, "truncated": cut_panels, "symbols": names,
            "missing_symbols": missing, "excluded_days": len(raw_exclusions)}


def save(payload: dict, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists; the panels are frozen once")
    with pd.HDFStore(path, "w") as store:
        for name, panel in payload["panels"].items():
            store.put(f"/ext_features/{name}", panel.astype(float), format="fixed")
    return {"path": str(path.relative_to(common.ROOT)), "bytes": path.stat().st_size,
            "sha256": common.sha256_file(path),
            "shapes": {name: list(panel.shape) for name, panel in payload["panels"].items()},
            "dates": [payload["panels"][FEATURE_NAMES[0]].index[0].date().isoformat(),
                      payload["panels"][FEATURE_NAMES[0]].index[-1].date().isoformat()],
            "symbols": len(payload["panels"][FEATURE_NAMES[0]].columns),
            "missing_symbols": payload["missing_symbols"],
            "excluded_days": payload["excluded_days"]}


def load(path: Path) -> dict:
    with pd.HDFStore(path, "r") as store:
        return {name: store[f"/ext_features/{name}"] for name in FEATURE_NAMES}


def cutoff_report(full: dict, truncated: dict) -> dict:
    """Full versus truncated feature panels on the shared dates and columns."""
    entries = []
    for cutoff, per in truncated.items():
        boundary = pd.Timestamp(cutoff)
        rows = {}
        for name, panel in full.items():
            left = panel.loc[panel.index <= boundary]
            right = per[name].reindex(index=left.index, columns=left.columns)
            difference = np.abs(left.to_numpy(dtype=float) - right.to_numpy(dtype=float))
            finite = np.isfinite(difference)
            rows[name] = {"max_abs_difference": float(np.nanmax(difference)) if finite.any() else 0.0,
                          "mask_mismatch": int((np.isfinite(left.to_numpy(dtype=float))
                                                != np.isfinite(right.to_numpy(dtype=float))).sum())}
        entries.append({"cutoff": cutoff, "dates_compared": int((full[FEATURE_NAMES[0]].index
                                                                 <= boundary).sum()),
                        "features": rows})
    clean = all(row["max_abs_difference"] <= common.TOLERANCE and row["mask_mismatch"] == 0
                for entry in entries for row in entry["features"].values())
    return {"cutoffs": entries, "clean": bool(clean), "tolerance": common.TOLERANCE}
