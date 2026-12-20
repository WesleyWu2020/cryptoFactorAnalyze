"""Bounded, label-free daily data bundles for the GP stages."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from data.crypto_quant.schemas import TABLE_SPECS
from factor_common.data_provider import (DataProvider, INTRADAY_PATH_FIELDS, INTRADAY_PATH_VERSION,
    INTRADAY_PATH_FIELDS_V3, INTRADAY_PATH_VERSION_V3, ALL_INTRADAY_PATH_FIELDS,
    INTRADAY_EVENT_FIELDS, INTRADAY_EVENT_VERSION, INTRADAY_MOMENT_FIELDS, INTRADAY_MOMENT_VERSION)
from factor_common.value_engine import _quality_mask_from_frame
from .config import STAGES, Stage


_FINGERPRINT_VERSION = 3
_OPERATOR_VERSION = "task2-stage-data-v1"
CLOSED_BAR_SIGNAL_ELIGIBILITY = "closed_bar_quality_v1"
_CODE_FINGERPRINT_SOURCES = (
    "Genetic_Algorithm/data.py",
    "Genetic_Algorithm/config.py",
    "factor_common/data_provider.py",
    "factor_common/value_engine.py",
    "data/crypto_quant/reader.py",
    "data/crypto_quant/store.py",
    "data/crypto_quant/panel.py",
    "data/crypto_quant/schemas.py",
)


@dataclass(frozen=True)
class StageData:
    stage: Stage
    features: dict[str, pd.DataFrame]
    eligible: pd.DataFrame
    quality_eligible: pd.DataFrame
    opens: pd.DataFrame
    fingerprint: str
    audit: dict[str, Any]
    funding_events: pd.DataFrame | None = None
    accounting_quality: pd.DataFrame | None = None
    fitness_diagnostics: dict[str, Any] = field(default_factory=dict)
    reference_evidence: dict = field(default_factory=dict, compare=False, repr=False)
    selection_evidence: dict = field(default_factory=dict, compare=False, repr=False)
    # Placebo candidates use displaced features; library and market states
    # continue to use the original point-in-time panels.
    reference_features: dict | None = field(default=None, compare=False, repr=False)
    # Training-only anchors, populated after every fixed baseline is checked.
    # Never carry this mutable account cache into another stage or placebo.
    baseline_evidence: dict = field(default_factory=dict, compare=False, repr=False)
    # Fold-local certified account results only; selection/feedback stay private.
    training_account_cache: dict = field(default_factory=dict, compare=False, repr=False)
    # Retain raw PIT membership for market-wide diagnostics when signals use a quality mask.
    market_membership: pd.DataFrame | None = field(default=None, compare=False, repr=False)
    training_styles: dict | None = field(default=None, compare=False, repr=False)


def _day(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    timestamp = timestamp.normalize()
    return timestamp


def _validate_panel(frame: pd.DataFrame, name: str, dates: pd.DatetimeIndex, columns: pd.Index) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is not None:
        raise ValueError(f"{name} must use a UTC-naive daily index")
    if not frame.index.equals(dates) or not frame.columns.equals(columns):
        raise ValueError(f"{name} axes do not match the stage axes")
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f"{name} contains duplicate axes")


def _validate_membership_axes(
    frame: pd.DataFrame, dates: pd.DatetimeIndex, columns: pd.Index
) -> None:
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError("eligible membership axes contain duplicate labels")
    if not frame.index.equals(dates) or not frame.columns.equals(columns):
        raise ValueError("eligible membership axes do not match the feature axes")


def _canonical_frame(name: str, frame: pd.DataFrame) -> bytes:
    frame = frame.sort_index().sort_index(axis=1)
    payload = {
        "name": name,
        "index": [pd.Timestamp(value).isoformat() for value in frame.index],
        "columns": [str(value) for value in frame.columns],
        "schema": [str(frame[column].dtype) for column in frame.columns],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    for column in frame.columns:
        series = frame[column]
        mask = series.isna().to_numpy(dtype=np.uint8)
        digest.update(mask.tobytes())
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="raise").astype("float64").to_numpy().copy()
            values[mask.astype(bool)] = 0.0
            digest.update(np.ascontiguousarray(values).tobytes())
        else:
            digest.update(json.dumps(series.fillna("").astype(str).tolist()).encode())
    return digest.digest()


def _fingerprint(
    features: dict[str, pd.DataFrame],
    eligible: pd.DataFrame,
    quality_eligible: pd.DataFrame,
    opens: pd.DataFrame,
    *,
    stage: Stage,
) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps({
        "fingerprint_version": _FINGERPRINT_VERSION,
        "stage": {
            "name": stage.name,
            "start": _day(stage.start).isoformat(),
            "end": _day(stage.end).isoformat(),
        },
    }, sort_keys=True).encode())
    for name, frame in [
        *sorted(features.items()),
        ("eligible", eligible),
        ("quality_eligible", quality_eligible),
        ("opens", opens),
    ]:
        digest.update(_canonical_frame(name, frame))
    digest.update(json.dumps({
        name: {
            "schema_version": spec.schema_version,
            "columns": list(spec.columns),
        }
        for name, spec in sorted(TABLE_SPECS.items())
        if name in {
            "klines_daily",
            "funding_events",
            "universe_monthly",
            "research_panel_daily",
        }
    }, sort_keys=True).encode())
    return digest.hexdigest()


def _code_fingerprint() -> str:
    digest = hashlib.sha256()
    metadata = {
        "fingerprint_version": _FINGERPRINT_VERSION,
        "operator_version": _OPERATOR_VERSION,
        "source_files": list(_CODE_FINGERPRINT_SOURCES),
    }
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    repository_root = Path(__file__).resolve().parents[1]
    for relative_path in _CODE_FINGERPRINT_SOURCES:
        path = repository_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(
                f"stage fingerprint source is missing: {relative_path}"
            )
        digest.update(relative_path.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _validate_training_stage(stage: Stage) -> None:
    frozen = STAGES["train"]
    if (
        stage.name != frozen.name
        or _day(stage.start) != _day(frozen.start)
        or _day(stage.end) != _day(frozen.end)
    ):
        raise ValueError("training audit requires the frozen train stage")


def _matrix_from_quality(
    quality: pd.DataFrame, field: str, dates: pd.DatetimeIndex, columns: pd.Index
) -> pd.DataFrame:
    if field not in quality:
        return pd.DataFrame(index=dates, columns=columns, dtype="float64")
    matrix = quality[field].unstack("instrument")
    return matrix.reindex(index=dates, columns=columns)


def load_stage(
    h5_path: str | Path,
    stage: Stage,
    warmup_days: int,
    fields: Iterable[str],
    *,
    include_accounting: bool = False,
    bounded_intraday: bool = False,
    signal_eligibility: str | None = None,
) -> StageData:
    """Load one point-in-time stage and its required feature history.

    The provider cutoff is the stage end. This function deliberately never
    requests labels or any rows after that cutoff.
    The versioned signal policy uses the exported factor's quality mask on
    the entire feature history, including warmup. The default preserves the
    historical membership-only research convention.
    """
    if signal_eligibility not in (None, CLOSED_BAR_SIGNAL_ELIGIBILITY):
        raise ValueError(f"unknown signal eligibility policy: {signal_eligibility!r}")
    if stage.name == "train":
        _validate_training_stage(stage)
    if isinstance(warmup_days, bool) or not isinstance(warmup_days, int) or warmup_days < 0:
        raise ValueError("warmup_days must be a non-negative integer")
    fields = tuple(dict.fromkeys(fields))
    if not fields:
        raise ValueError("fields must not be empty")
    start, end = _day(stage.start), _day(stage.end)
    history_start = start - pd.Timedelta(days=warmup_days)
    provider = DataProvider(h5_path, as_of=end)
    path_fields = sorted(set(fields) & set(ALL_INTRADAY_PATH_FIELDS))
    intraday_sources = None
    if path_fields:
        from factor_common.storage import snapshot_source_stats
        intraday_sources = snapshot_source_stats(provider.intraday_source_paths(start=history_start, end=end))
    # The explicit research loader groups requests by aggregation version.
    # The provider also bounds minute reads when loading fields individually.
    versions = ([INTRADAY_PATH_VERSION] if set(path_fields) & set(INTRADAY_PATH_FIELDS) else [])
    if set(path_fields) & set(INTRADAY_PATH_FIELDS_V3):
        versions.append(INTRADAY_PATH_VERSION_V3)
    if set(path_fields) & set(INTRADAY_EVENT_FIELDS):
        versions.append(INTRADAY_EVENT_VERSION)
    if set(path_fields) & set(INTRADAY_MOMENT_FIELDS):
        versions.append(INTRADAY_MOMENT_VERSION)
    bounded_paths = {}
    if path_fields and bounded_intraday:
        for version in versions:
            bounded_paths.update(provider._compute_intraday_paths(
                pd.date_range(history_start, end, freq="D", name="date"),
                provider.intraday_source_paths(start=history_start, end=end), version=version))
    features = {
        field: (bounded_paths[field] if field in bounded_paths else
                provider.get_single_data(field, start=history_start, end=end)).astype("float64")
        for field in fields
    }
    if intraday_sources is not None:
        if intraday_sources != snapshot_source_stats(provider.intraday_source_paths(start=history_start, end=end)):
            raise ValueError("five-minute sources changed during stage loading")
    history_dates = pd.date_range(history_start, end, freq="D", name="date")
    stage_dates = pd.date_range(start, end, freq="D", name="date")
    columns = features[fields[0]].columns
    for field, frame in features.items():
        _validate_panel(frame, f"feature {field}", history_dates, columns)
    eligible = provider.get_universe(start=history_start, end=end)
    _validate_membership_axes(eligible, history_dates, columns)
    _validate_panel(eligible, "eligible", history_dates, columns)
    if eligible.isna().any().any():
        raise ValueError("eligible contains unknown membership")
    eligible = eligible.astype(bool)

    opens = provider.get_single_data("open", start=start, end=end).reindex(
        index=stage_dates, columns=columns
    ).astype("float64")
    _validate_panel(opens, "opens", stage_dates, columns)
    quality_start = history_start if signal_eligibility else start
    quality = provider.get_quality(start=quality_start, end=end, symbols=columns.tolist())
    complete = _matrix_from_quality(quality, "has_complete_kline", stage_dates, columns)
    placeholder = _matrix_from_quality(quality, "has_placeholder_kline", stage_dates, columns)
    current_members = eligible.loc[stage_dates]
    quality_eligible = (
        current_members
        & complete.fillna(False).astype(bool)
        & ~placeholder.fillna(True).astype(bool)
    )
    market_membership = None
    if signal_eligibility:
        market_membership = eligible
        eligible = eligible & _quality_mask_from_frame(quality, expected=(history_dates, columns))
        quality_eligible = eligible.loc[stage_dates].copy()
    _validate_panel(quality_eligible, "quality_eligible", stage_dates, columns)

    active = current_members
    unknown = active & (complete.isna() | placeholder.isna())
    known = active & ~unknown
    placeholder_count = int((known & placeholder.astype(bool)).to_numpy().sum())
    incomplete_count = int(
        (known & ~placeholder.astype(bool) & ~complete.astype(bool)).to_numpy().sum()
    )
    warmup_dates = history_dates[history_dates < start]
    code_fingerprint = _code_fingerprint()
    content_fingerprint = _fingerprint(
        features,
        eligible,
        quality_eligible,
        opens,
        stage=stage,
    )
    if signal_eligibility:
        digest = hashlib.sha256(content_fingerprint.encode())
        digest.update(signal_eligibility.encode())
        digest.update(_canonical_frame("market_membership", market_membership))
        content_fingerprint = digest.hexdigest()
    if path_fields:
        content_fingerprint = hashlib.sha256(
            (content_fingerprint + "|".join(versions)).encode()).hexdigest()
    audit = {
        "provider_cutoff": end.strftime("%Y-%m-%d"),
        "stage_days": int(len(stage_dates)),
        "history_days": int(len(history_dates)),
        "per_day_eligible_counts": {
            day.strftime("%Y-%m-%d"): int(value)
            for day, value in current_members.sum(axis=1).items()
        },
        "missing_fields": {
            field: int(frame.loc[stage_dates].isna().sum().sum())
            for field, frame in features.items()
        },
        "warmup_availability": {
            "requested_days": warmup_days,
            "available_days": int(
                pd.concat(
                    [frame.loc[warmup_dates].notna().any(axis=1) for frame in features.values()],
                    axis=1,
                ).any(axis=1).sum()
            ),
            "history_start": history_start.strftime("%Y-%m-%d"),
        },
        "quality_counts": {
            "eligible": int(active.to_numpy().sum()),
            "quality_eligible": int(quality_eligible.to_numpy().sum()),
            "unknown": int(unknown.to_numpy().sum()),
            "ineligible_placeholder": placeholder_count,
            "ineligible_incomplete_kline": incomplete_count,
        },
        "provenance": {
            "code_fingerprint": code_fingerprint,
            "operator_version": _OPERATOR_VERSION,
            "source_files": list(_CODE_FINGERPRINT_SOURCES),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "pid": os.getpid(),
            },
        },
        "cache_identity": {
            "content_fingerprint": content_fingerprint,
            "code_fingerprint": code_fingerprint,
            "fingerprint_version": _FINGERPRINT_VERSION,
            "operator_version": _OPERATOR_VERSION,
        },
    }
    if signal_eligibility:
        audit["signal_eligibility"] = signal_eligibility
    if path_fields:
        audit["intraday_daily"] = {
            "bounded_read": True,
            "aggregation_version": versions[0] if len(versions) == 1 else versions,
            "input_frequency": "5m", "signal_frequency": "daily",
            "required_bars_per_day": 288,
            "fields": path_fields,
            "source_stat_before": intraday_sources,
            "unavailable_member_cells": {
                name: int((current_members & features[name].loc[stage_dates].isna()).to_numpy().sum())
                for name in path_fields
            },
        }
    funding_events = None
    accounting_quality = None
    if include_accounting:
        funding_events = provider.get_funding(start=start, end=end, symbols=list(columns))
        accounting_quality = provider.get_quality(
            start=start - pd.Timedelta(days=1), end=end, symbols=list(columns),
        )
        digest = hashlib.sha256(content_fingerprint.encode())
        for frame in (funding_events, accounting_quality):
            digest.update(frame.to_json(orient="split", date_format="iso", double_precision=15).encode())
        audit["accounting_included"] = True
        audit["accounting_fingerprint"] = digest.hexdigest()
    return StageData(
        stage=stage,
        features=features,
        eligible=eligible,
        quality_eligible=quality_eligible,
        opens=opens,
        fingerprint=content_fingerprint,
        audit=audit,
        funding_events=funding_events,
        accounting_quality=accounting_quality,
        market_membership=market_membership,
    )


def write_training_audit(output_path: str | Path, stage_data: StageData) -> Path:
    """Retain the already-loaded training audit without reading another stage.

    The helper accepts only ``StageData`` so an audit retention step cannot
    accidentally load validation or test rows. The temporary file is placed
    beside the destination and atomically renamed into place.
    """
    _validate_training_stage(stage_data.stage)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "training_only": True,
        "stage": {
            "name": stage_data.stage.name,
            "start": _day(stage_data.stage.start).strftime("%Y-%m-%d"),
            "end": _day(stage_data.stage.end).strftime("%Y-%m-%d"),
        },
        "fingerprint": stage_data.fingerprint,
        "audit": stage_data.audit,
    }
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, destination)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return destination


def run_training_audit(
    h5_path: str | Path,
    output_path: str | Path,
    *,
    stage: Stage,
    warmup_days: int,
    fields: Iterable[str],
) -> Path:
    """Load and retain the training audit before a search entry point.

    This workflow loads exactly one train stage and never loads validation or
    test data. The search boundary calls it before handing off to its search
    stage callback.
    """
    _validate_training_stage(stage)
    stage_data = load_stage(h5_path, stage, warmup_days=warmup_days, fields=fields)
    return write_training_audit(output_path, stage_data)


__all__ = ["StageData", "load_stage", "run_training_audit", "write_training_audit"]
