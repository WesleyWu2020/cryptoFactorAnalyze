"""Read/write the extended market snapshot that carries the 5m features.

The extended file is an *append-only derivative* of the frozen snapshot:

* the four frozen tables are copied **filtered to <= the sealed end**
  (2025-12-31), so no 2026 row is ever cached by this task;
* each of the nine intraday features is stored as a wide
  ``date x instrument`` panel under ``/ext_features/<name>``.

``Stage(..., feature_set="ext_v1")`` reads only the ``/ext_features`` group and
keeps using the frozen snapshot for the base tables, so the legacy panels stay
bit-identical regardless of the extended file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

BASE_TABLES = {
    "klines_daily": "date",
    "research_panel_daily": "date",
    "funding_events": "funding_time",
    "universe_monthly": "decision_date",
}
SEALED_END = pd.Timestamp("2025-12-31")


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_feature_panels(path: Path, names) -> dict:
    """Load the requested wide feature panels from ``/ext_features``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"extended snapshot not found: {path}")
    panels = {}
    with pd.HDFStore(path, "r") as store:
        for name in names:
            key = f"/ext_features/{name}"
            if key not in store.keys():
                raise KeyError(f"{name} missing from {path}")
            panels[name] = store[key]
    return panels


def frozen_feature_context(context, grammar, path, expected_sha256):
    """Read the same immutable extended panels used to fit the frozen ensemble."""
    from ..grammar import ALL_EXT_FEATURES

    if sha256(path) != expected_sha256:
        raise ValueError("extended feature snapshot fingerprint differs from the fitted ensemble")
    needed = tuple(name for name in ALL_EXT_FEATURES if name in grammar.feature_names)
    return {**context, **read_feature_panels(path, needed)}


def _truncate(frame: pd.DataFrame, column: str, sealed_end=SEALED_END) -> pd.DataFrame:
    if column not in frame.columns:
        return frame
    values = frame[column]
    sealed_end = pd.Timestamp(sealed_end)
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        limit = sealed_end.tz_localize("UTC") + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    else:
        limit = sealed_end
    return frame.loc[values <= limit]


def write_snapshot_ext(base: Path, out: Path, panels: dict, *, overwrite=False,
                       sealed_end=SEALED_END) -> dict:
    """Copy the sealed slice of ``base`` (rows <= ``sealed_end``) and append the panels."""
    base, out = Path(base), Path(out)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite=True to rebuild")
        out.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    with pd.HDFStore(base, "r") as source, pd.HDFStore(out, "w") as target:
        for table, column in BASE_TABLES.items():
            frame = _truncate(source[table], column, sealed_end=sealed_end)
            target.put(table, frame, format="fixed")
            rows[table] = len(frame)
        for name, panel in panels.items():
            target.put(f"/ext_features/{name}", panel, format="fixed")
    return {"path": str(out), "rows": rows, "features": sorted(panels),
            "bytes": out.stat().st_size, "sha256": sha256(out)}
