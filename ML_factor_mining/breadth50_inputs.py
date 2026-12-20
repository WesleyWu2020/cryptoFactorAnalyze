"""Recompute the 43 non-baseline pool factors through the experiment end.

The frozen BRD panel only carries the seven production factors.  Every
addition is recomputed here from the local ``crypto_quant.h5`` daily inputs,
then cross-checked against whatever historical cache exists.  The seven
baseline factors stay frozen and are never recomputed or replaced.

Only research artifacts are written.  Nothing here writes to factor caches,
the frozen panel, or production configs.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from factor_common.data_provider import DataProvider
from factor_common.loader import load_factor
from factor_common.value_engine import compute_factor
from portfolio.improvement import common_universe
from portfolio.main_improvement import file_hash
from portfolio.main_walkforward import read_panel
from daily_pipeline.config import load_strategy_config

from .artifacts import _json_safe, write_json
from .breadth50_pool import load_pool
from .comparison import feature_panel
from .dataset import rank_panel, stack_matrix

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "reports/portfolio/quarterly_sharpe_oos_20260701_20261002/inputs/panel"
H5 = ROOT / "data/crypto_quant.h5"
CACHE = ROOT / "data/factor_results"
EXPERIMENT_END = pd.Timestamp("2026-10-02")
START = pd.Timestamp("2024-01-01")


def load_frozen_panel():
    strategy = load_strategy_config("daily_pipeline/configs/portfolio_composite_daily1.json")
    return read_panel(strategy, PANEL)


def _cache_matrix(factor_id: str) -> pd.DataFrame | None:
    path = CACHE / f"{factor_id.lower()}.parquet"
    if not path.is_file():
        return None
    frame = pd.read_parquet(path)
    if not {"date", "instrument", "factor"}.issubset(frame.columns):
        return None
    wide = frame.pivot(index="date", columns="instrument", values="factor")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def _overlap_report(matrix: pd.DataFrame, cache: pd.DataFrame) -> dict:
    dates = matrix.index.intersection(cache.index)
    columns = matrix.columns.intersection(cache.columns)
    if len(dates) == 0 or len(columns) == 0:
        return {"overlap_dates": 0}
    left = matrix.loc[dates, columns]
    right = cache.loc[dates, columns]
    both = left.notna() & right.notna()
    if int(both.to_numpy().sum()) == 0:
        return {"overlap_dates": int(len(dates)), "overlap_cells": 0}
    difference = (left - right).abs().where(both)
    return {
        "overlap_dates": int(len(dates)),
        "overlap_cells": int(both.to_numpy().sum()),
        "max_abs_diff": float(np.nanmax(difference.to_numpy())),
        "mean_abs_diff": float(np.nanmean(difference.to_numpy())),
    }


def compute_pool(dest: Path, *, end: pd.Timestamp = EXPERIMENT_END,
                 only: tuple[str, ...] | None = None) -> tuple[pd.DataFrame, dict, list[dict]]:
    """Return (feature frame, values, receipts) over the frozen panel shape."""
    dest = Path(dest)
    values_dir = dest / "values"
    values_dir.mkdir(parents=True, exist_ok=True)
    panel = load_frozen_panel()
    members = load_pool()
    selected = [member for member in members if only is None or member.factor_id in only]
    provider = DataProvider(H5)
    values: dict[str, pd.DataFrame] = {}
    receipts: list[dict] = []
    for member in selected:
        started = time.monotonic()
        if member.is_baseline:
            matrix = panel.values[member.factor_id].reindex_like(panel.opens)
            receipt = {"factor": member.factor_id, "method": "frozen_baseline",
                       "source_sha256": member.source_sha256(), "direction": member.direction}
        else:
            spec = load_factor(member.path)
            matrix, diagnostics = compute_factor(spec, provider, start=START, end=end)
            matrix = matrix.reindex(index=panel.opens.index, columns=panel.opens.columns)
            receipt = {"factor": member.factor_id, "method": "h5_recomputed",
                       "source_sha256": spec.source_sha256, "setting": _json_safe(dict(spec.setting)),
                       "direction": member.direction, "diagnostics": diagnostics,
                       "first": str(matrix.index[matrix.notna().any(axis=1)].min().date()),
                       "last": str(matrix.index[matrix.notna().any(axis=1)].max().date()),
                       "valid_cells": int(matrix.notna().to_numpy().sum())}
            cached = _cache_matrix(member.factor_id)
            if cached is not None:
                receipt["cache_overlap"] = _overlap_report(matrix, cached)
                receipt["cache_sha256"] = file_hash(CACHE / f"{member.factor_id.lower()}.parquet")
        matrix.to_parquet(values_dir / f"{member.factor_id}.parquet")
        values[member.factor_id] = matrix
        receipt["seconds"] = round(time.monotonic() - started, 2)
        receipts.append(receipt)
        print(f"FEATURE {member.factor_id}: {int(matrix.notna().to_numpy().sum())} "
              f"({receipt['method']})", flush=True)

    features = build_features(panel, values)
    features.to_parquet(dest / "features.parquet")
    write_json(dest / "feature_receipts.json", _json_safe(receipts))
    return features, values, receipts


def build_features(panel, values: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Extend the seven-factor rank panel without shrinking the tradable pool."""
    base, common = feature_panel(panel)
    extended = base.copy()
    for name in sorted(values):
        if name in extended.columns:
            continue
        matrix = values[name].reindex_like(panel.opens).where(common)
        extended[name] = rank_panel(stack_matrix(matrix)).reindex(base.index)
    return extended.sort_index()


def availability(panel, values: dict[str, pd.DataFrame], fold_dates) -> pd.DataFrame:
    """Fit-window coverage of each factor, measured only on the supplied dates."""
    common = common_universe(panel)
    rows = []
    for name, matrix in values.items():
        masked = matrix.reindex_like(common).where(common)
        for label, dates in fold_dates.items():
            part = masked.loc[dates]
            denominator = int(common.loc[dates].to_numpy().sum())
            rows.append({"factor": name, "window": label, "coverage": float(part.notna().to_numpy().sum() / max(1, denominator))})
    return pd.DataFrame(rows)


__all__ = ["compute_pool", "build_features", "availability", "load_frozen_panel", "PANEL", "H5"]
