"""Register every return window that informed candidate selection.

A return window that participated in parent selection, elite scoring, direction
choice or candidate elimination is *selection data*. Any later request to treat
an overlapping window as independent validation must be refused **before** the
validation returns are read.

The overlap test uses the actual signal and label dates, never stage names:
a signal at ``t`` reads ``open[t+1]`` and ``open[t+hold_days+1]``, so a window
whose last label exits on day ``d`` carries information through ``d``. Two
windows overlap when one window's label exit is on or after the other's first
signal date. Adjacent stage names with an unpurged label tail therefore overlap.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

LEDGER_VERSION = "gp-selection-ledger-v1"


class SelectionDataOverlap(ValueError):
    """Requested independent evidence overlaps a registered selection window."""


@dataclass(frozen=True)
class SelectionInterval:
    """One window whose returns influenced candidate selection.

    ``signal_start``/``signal_end`` bound the signals actually scored; the
    label for ``signal_end`` exits at ``label_exit`` (``signal_end`` plus the
    hold and the next-open step). Comparison uses the closed information
    interval ``[signal_start, label_exit]``.
    """

    stage: str
    signal_start: str
    signal_end: str
    label_exit: str
    purpose: str
    source: str

    def __post_init__(self) -> None:
        start, signal_end, exit_day = (
            _day(self.signal_start), _day(self.signal_end), _day(self.label_exit)
        )
        if not start <= signal_end <= exit_day:
            raise ValueError("selection interval dates must be ordered")
        if not self.purpose or not self.source:
            raise ValueError("selection interval requires a purpose and source")

    @property
    def start(self) -> pd.Timestamp:
        return _day(self.signal_start)

    @property
    def end(self) -> pd.Timestamp:
        return _day(self.label_exit)

    def asdict(self) -> dict[str, str]:
        return asdict(self)


def _day(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tz is not None:
        raise ValueError("selection intervals require timezone-free calendar dates")
    return timestamp.normalize()


def interval_from_stage(stage: Any, hold_days: int, *, purpose: str, source: str) -> SelectionInterval:
    """Return the information interval a bounded stage actually uses.

    Scoring only uses signals whose full hold fits inside the stage, so the
    last scored signal is ``stage.end - (hold_days + 1)`` calendar days. Its
    label exits on ``stage.end``. Recording the raw stage end as the signal
    date would overstate the window by the execution tail.
    """
    if type(hold_days) is not int or hold_days < 1:
        raise ValueError("hold_days must be a positive integer")
    start = _day(stage.start)
    end = _day(stage.end)
    signal_end = end - pd.Timedelta(days=hold_days + 1)
    if signal_end < start:
        raise ValueError("stage is shorter than one complete holding period")
    return SelectionInterval(
        stage=str(stage.name),
        signal_start=start.date().isoformat(),
        signal_end=signal_end.date().isoformat(),
        label_exit=end.date().isoformat(),
        purpose=purpose,
        source=source,
    )


def overlaps(left: SelectionInterval, right: SelectionInterval) -> bool:
    """True when the two closed information intervals share any day."""
    return not (left.end < right.start or right.end < left.start)


def find_overlaps(
    ledger: Mapping[str, Any] | Iterable[SelectionInterval],
    window: SelectionInterval,
) -> list[SelectionInterval]:
    intervals = _intervals(ledger)
    return [item for item in intervals if overlaps(item, window)]


def _intervals(ledger: Mapping[str, Any] | Iterable[SelectionInterval]) -> list[SelectionInterval]:
    if isinstance(ledger, Mapping):
        rows = ledger.get("intervals", [])
    else:
        rows = list(ledger)
    result = []
    for row in rows:
        if isinstance(row, SelectionInterval):
            result.append(row)
        elif isinstance(row, Mapping):
            result.append(SelectionInterval(
                stage=str(row["stage"]),
                signal_start=str(row["signal_start"]),
                signal_end=str(row["signal_end"]),
                label_exit=str(row["label_exit"]),
                purpose=str(row["purpose"]),
                source=str(row["source"]),
            ))
        else:
            raise TypeError("selection ledger intervals must be mapping or SelectionInterval")
    return result


def build_ledger(
    intervals: Iterable[SelectionInterval],
    *,
    run_id: str,
    config_sha256: str | None,
    seed: int,
    search_strategy: str,
    hold_days: int,
) -> dict[str, Any]:
    rows = [item.asdict() for item in _intervals(list(intervals))]
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("selection ledger requires a run id")
    return {
        "ledger_version": LEDGER_VERSION,
        "run_id": run_id,
        "config_sha256": config_sha256,
        "seed": seed,
        "search_strategy": search_strategy,
        "hold_days": hold_days,
        "rule": (
            "a window whose returns informed parent selection, elite scoring, "
            "direction or elimination is selection data; overlap is tested on "
            "actual signal dates and label exits, not stage names"
        ),
        "intervals": rows,
    }


def read_ledger(path_or_run_dir: str | Path) -> dict[str, Any] | None:
    path = Path(path_or_run_dir)
    if path.is_dir():
        path = path / "selection_ledger.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or document.get("ledger_version") != LEDGER_VERSION:
        raise ValueError("unsupported selection ledger")
    return document


def assert_independent(
    ledger: Mapping[str, Any] | Iterable[SelectionInterval] | None,
    window: SelectionInterval,
    *,
    allow_overlap: bool = False,
) -> dict[str, Any]:
    """Raise before any validation return is read when the window is selection data.

    ``allow_overlap`` is the explicit historical-replay escape hatch. It never
    rewrites the old configuration; it only permits the caller to reproduce a
    documented selection-overlap result, which must then be labelled as such.
    """
    overlaps_found = find_overlaps(ledger, window) if ledger is not None else []
    document = {
        "requested_window": window.asdict(),
        "independent": not overlaps_found,
        "overlaps": [item.asdict() for item in overlaps_found],
    }
    if overlaps_found and not allow_overlap:
        stages = ", ".join(sorted({item.stage for item in overlaps_found}))
        raise SelectionDataOverlap(
            "requested independent window "
            f"{window.signal_start}..{window.label_exit} overlaps selection data "
            f"from {stages}; these returns already influenced candidate selection"
        )
    if overlaps_found:
        document["evidence_role"] = "selection_only_historical"
        document["independent_validation"] = False
    else:
        document["evidence_role"] = "independent_validation"
        document["independent_validation"] = True
    return document


__all__ = [
    "LEDGER_VERSION",
    "SelectionDataOverlap",
    "SelectionInterval",
    "assert_independent",
    "build_ledger",
    "find_overlaps",
    "interval_from_stage",
    "overlaps",
    "read_ledger",
]
