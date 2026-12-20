"""Checkpoint-selection policies with explicit validation-data boundaries."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .inference import white_reality_check

VALIDATION_ARGMAX = "validation_argmax"
FINAL = "final"
WRC = "white_reality_check"
MODES = (VALIDATION_ARGMAX, FINAL, WRC)

#: p-value ceiling for the White reality check to admit *any* candidate. If the
#: best in-sample validation IC fails this multiple-comparison correction the whole
#: checkpoint set is rejected and the policy falls back to the label-free FINAL rule.
WRC_ALPHA = 0.05


def selection_mode(config: dict) -> str:
    """Return the configured policy, preserving the historical default."""
    mode = config.get("checkpoint_selection", VALIDATION_ARGMAX)
    if mode not in MODES:
        raise ValueError(f"unknown checkpoint_selection {mode!r}; expected one of {MODES}")
    return mode


def select_checkpoint(candidates: list[dict], mode: str) -> dict:
    """Select one checkpoint without mutating its candidate record.

    ``validation_argmax`` reproduces the archived rule exactly: highest validation
    Pearson IC, ties resolved towards the earliest step. ``final`` is label-free
    and always chooses the greatest token step, so no validation labels can affect
    the selected pool, policy or formulas.

    ``white_reality_check`` runs White's (2000) reality check on the per-day
    validation IC of every candidate, jointly. The observed statistic is the best
    candidate's in-sample mean; the null distribution is the block-bootstrap maximum
    centred on each candidate's own mean, so the p value answers "does the best
    candidate beat zero *after* searching over all of them?". Only when that p value
    clears ``WRC_ALPHA`` is the highest-IC candidate admitted; otherwise the set is
    rejected and the label-free ``final`` checkpoint is chosen, mirroring how the
    archived pipeline already treats un-scorable validation sets.
    """
    if not candidates:
        raise ValueError("no checkpoints available for selection")
    if mode == FINAL:
        return max(candidates, key=lambda row: row["step"])
    if mode == VALIDATION_ARGMAX:
        finite = [row for row in candidates if row.get("validation_combination_pearson_ic") is not None]
        if not finite:
            raise ValueError("no validation-scorable checkpoint")
        return max(finite, key=lambda row: (row["validation_combination_pearson_ic"], -row["step"]))
    if mode == WRC:
        scorable = [row for row in candidates if row.get("validation_combination_pearson_ic") is not None]
        if not scorable:
            raise ValueError("no validation-scorable checkpoint")
        daily = _daily_matrix(scorable)
        if daily.shape[1] == 1:
            # A single candidate has no multiple-comparison search; select it directly.
            return scorable[0]
        result = white_reality_check(daily)
        if result["p_value"] > WRC_ALPHA:
            return max(candidates, key=lambda row: row["step"])
        return max(scorable, key=lambda row: (row["validation_combination_pearson_ic"], -row["step"]))
    raise ValueError(f"unknown checkpoint selection mode {mode!r}")


def _daily_matrix(scorable: list[dict]) -> pd.DataFrame:
    """Stack per-day validation IC into a ``T x N`` frame aligned on date.

    Candidates carry ``validation_daily_ic`` as either an index-aligned Series or a
    JSON-safe ``{date_str: value}`` mapping (``frozen.json`` is ``allow_nan=False``);
    the frame is built on the union of dates so every candidate contributes its
    finite days and missing days are ``nan`` (exactly what ``white_reality_check``
    expects).
    """
    series = []
    for row in scorable:
        ic = row.get("validation_daily_ic")
        if ic is None:
            raise ValueError("white_reality_check requires per-day validation IC per candidate")
        if isinstance(ic, pd.Series):
            series.append(ic.astype(float))
        else:
            series.append(pd.Series({pd.Timestamp(day): value for day, value in ic.items()},
                                    dtype=float))
    index = pd.Index(np.unique(np.concatenate([s.index.to_numpy() for s in series])))
    return pd.DataFrame({i: s.reindex(index) for i, s in enumerate(series)}, index=index)
