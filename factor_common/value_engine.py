"""Calculate label-independent daily factor values using historical context."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from data.crypto_quant import reader as _cq_reader

from . import data_provider as _data_provider
from . import loader as _loader
from . import preprocessing as _preprocessing
from .definitions import FactorSpec
from .preprocessing import rank_to_unit_by_date, winsorize_by_date


def value_pipeline_fingerprint() -> str:
    """Hash of the sources that define cached factor-value semantics.

    Masking, preprocessing, and universe/quality access all shape the saved
    value matrix, so any edit to those modules must invalidate cached factor
    values instead of silently reusing a matrix built by older code.
    """

    digest = hashlib.sha256()
    for path in (
        _cq_reader.__file__,
        _data_provider.__file__,
        _loader.__file__,
        _preprocessing.__file__,
        __file__,
    ):
        digest.update(Path(path).read_bytes())
    digest.update(b"context-eligible-v1")
    return digest.hexdigest()


def _broadcast_daily_to_grid(daily: pd.DataFrame, bar_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Broadcast a daily matrix onto the five-minute grid by UTC day.

    Day-D values appear on every day-D bar; they are day-level information and
    factors may only aggregate them into day-D output, which the framework
    executes at the next day's open.
    """
    matched = daily.reindex(bar_index.normalize())
    matched.index = bar_index
    matched.index.name = "date"
    matched.columns.name = None
    return matched


def load_factor_context(spec, dp, *, start, end):
    """Load declared inputs together; the five-minute branch retains open times."""
    setting = spec.setting
    if setting.get("data_frequency", "daily") == "5m":
        fields = list(setting["data_needed"])
        daily_fields = [field for field in fields if field in _data_provider.FUNDING_DAILY_FIELDS]
        intraday_fields = [field for field in fields if field not in daily_fields]
        if not intraday_fields:
            raise ValueError("data_frequency='5m' requires at least one five-minute field")
        ctx = dp.get_intraday_data(intraday_fields, start=start, end=end,
                                   window_minutes=setting.get("intraday_window_minutes", 1440))
        if daily_fields:
            bar_index = next(iter(ctx.values())).index
            for field in daily_fields:
                ctx[field] = _broadcast_daily_to_grid(
                    dp.get_single_data(field, start=start, end=end), bar_index)
        return ctx
    return {field: dp.get_single_data(field, start=start, end=end)
            for field in setting["data_needed"]}


def _validate_intraday_axes(matrix, *, name, expected=None, window_minutes=1440):
    if not isinstance(matrix, pd.DataFrame) or not isinstance(matrix.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must have a five-minute DatetimeIndex")
    index = matrix.index
    if index.tz is not None or index.hasnans or not index.is_unique or not matrix.columns.is_unique:
        raise ValueError(f"{name} must have unique UTC-naive axes without NaT")
    if len(index):
        days = pd.date_range(index[0].normalize(), index[-1].normalize(), freq="D")
        offsets = pd.timedelta_range(start="0min", periods=window_minutes // 5, freq="5min")
        grid = pd.DatetimeIndex((days.to_numpy()[:, None] + offsets.to_numpy()).reshape(-1)).as_unit("ns")
        if not index.equals(grid):
            raise ValueError(f"{name} must preserve the requested five-minute grid including gaps")
    if expected is not None and (not index.equals(expected[0]) or not matrix.columns.equals(expected[1])):
        raise ValueError(f"{name} axes must exactly match context axes")


def _validate_axes(matrix, *, name, expected=None):
    if not isinstance(matrix, pd.DataFrame):
        raise TypeError(f"{name} must be a DataFrame with daily axes")
    index = matrix.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f"{name} date axis must be a DatetimeIndex")
    if index.tz is not None or index.hasnans or not index.equals(index.normalize()):
        raise ValueError(f"{name} date axis must be daily UTC-naive midnight without NaT")
    if not index.is_unique or not matrix.columns.is_unique:
        raise ValueError(f"{name} axes must be unique")
    if not index.is_monotonic_increasing:
        raise ValueError(f"{name} date axis must be increasing")
    if len(index) and not index.equals(pd.date_range(index[0], index[-1], freq="D")):
        raise ValueError(f"{name} date axis must preserve every calendar day")
    if expected is not None:
        dates, instruments = expected
        if not index.equals(dates) or not matrix.columns.equals(instruments):
            raise ValueError(f"{name} axes must exactly match context axes")


def _day(value):
    day = pd.Timestamp(value)
    if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
        raise ValueError("start/end must be daily UTC-naive midnight dates")
    return day


def _validate_universe(eligible, *, expected):
    _validate_axes(eligible, name="universe", expected=expected)
    if not all(is_bool_dtype(dtype) for dtype in eligible.dtypes) or eligible.isna().any().any():
        raise ValueError("universe must contain only non-missing boolean eligibility")


def _quality_mask(dp, *, start, end, expected):
    _, instruments = expected
    quality = dp.get_quality(start=start, end=end, symbols=instruments)
    return _quality_mask_from_frame(quality, expected=expected)


def _quality_mask_from_frame(quality, *, expected):
    dates, instruments = expected
    if not isinstance(quality, pd.DataFrame):
        raise TypeError("quality must be a DataFrame indexed by date/instrument")
    if not isinstance(quality.index, pd.MultiIndex) or quality.index.nlevels != 2:
        raise ValueError("quality must be indexed by (date, instrument)")
    if quality.index.names != ["date", "instrument"]:
        raise ValueError("quality must be indexed by (date, instrument)")
    required = {"has_complete_kline", "has_placeholder_kline"}
    missing = sorted(required - set(quality.columns))
    if missing:
        raise ValueError(f"quality is missing required field(s): {missing}")
    quality_index = pd.MultiIndex.from_product(
        [dates, instruments], names=["date", "instrument"]
    )
    quality = quality.reindex(quality_index)
    complete = quality["has_complete_kline"].map(
        lambda value: type(value) in (bool, np.bool_) and bool(value)
    ).to_numpy().reshape(
        len(dates), len(instruments)
    )
    non_placeholder = quality["has_placeholder_kline"].map(
        lambda value: type(value) in (bool, np.bool_) and not bool(value)
    ).to_numpy().reshape(
        len(dates), len(instruments)
    )
    return pd.DataFrame(
        complete & non_placeholder,
        index=dates,
        columns=instruments,
    )


def compute_factor(spec: FactorSpec, dp, *, start, end) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return a daily matrix and counts over the inclusive requested interval.

    Warmup uses calendar days and includes pre-entry market history. Only after
    calculation are values masked by same-day membership and preprocessed.
    Missing/non-finite eligible values remain NaN; no labels are requested.
    Diagnostics count eligible, ineligible, missing eligible, and valid cells
    after slicing (warmup is excluded). Formula causality is the caller's contract.
    """
    setting = spec.setting
    if setting.get("pasteurization", False):
        raise ValueError("pasteurization=True has no defined meaning; use preprocessing")
    mode = setting["preprocessing"]
    if mode not in ("none", "mad_rank"):
        raise ValueError("preprocessing must be 'none' or 'mad_rank'")
    warmup = setting["warmup_bars"]
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup_bars must be a non-negative integer")
    start, end = _day(start), _day(end)
    if start > end:
        raise ValueError("start must be on or before end")
    history_start = start - pd.Timedelta(days=warmup)
    ctx = load_factor_context(spec, dp, start=history_start, end=end)
    if not ctx:
        raise ValueError("data_needed must not be empty")
    axes = None
    intraday = setting.get("data_frequency", "daily") == "5m"
    for field, matrix in ctx.items():
        if intraday:
            _validate_intraday_axes(matrix, name=f"context {field}", expected=axes,
                                    window_minutes=setting.get("intraday_window_minutes", 1440))
        else:
            _validate_axes(matrix, name=f"context {field}", expected=axes)
        if axes is None:
            axes = (matrix.index.copy(), matrix.columns.copy())
    context_eligible = setting.get("context_eligible", False)
    eligible = None
    if intraday:
        eligible = dp.get_universe(start=history_start, end=end)
        days = pd.DatetimeIndex(axes[0].normalize().unique(), name="date")
        _validate_universe(eligible, expected=(days, axes[1]))
        axes = (eligible.index.copy(), eligible.columns.copy())
    if context_eligible:
        universe = dp.get_universe(start=history_start, end=end)
        _validate_universe(universe, expected=axes)
        quality = _quality_mask(dp, start=history_start, end=end, expected=axes)
        eligible = universe & quality
        if intraday:
            bar_index = next(iter(ctx.values())).index
            bar_eligible = eligible.reindex(bar_index.normalize()).copy()
            bar_eligible.index = bar_index
            ctx["__eligible__"] = bar_eligible
        else:
            ctx["__eligible__"] = eligible

    raw = spec.calc_factor(ctx)
    _validate_axes(raw, name="factor output", expected=axes)
    raw = raw.replace([np.inf, -np.inf], np.nan)
    if eligible is None:
        eligible = dp.get_universe(start=history_start, end=end)
        _validate_universe(eligible, expected=axes)
    masked = raw.where(eligible)
    if mode == "mad_rank":
        # Omit missing entries before ranking: legacy singleton math returns 0
        # even for NaN rows when a date has at most one finite observation.
        rows, cols = np.nonzero(masked.notna().to_numpy())
        long = pd.DataFrame({"date": masked.index.take(rows),
                             "factor": masked.to_numpy()[rows, cols]})
        ranked = rank_to_unit_by_date(winsorize_by_date(long, "factor"), "factor")
        values = np.full(masked.shape, np.nan)
        values[rows, cols] = ranked["factor"].to_numpy()
        masked = pd.DataFrame(values, index=masked.index, columns=masked.columns)
    result = masked.loc[start:end].copy()
    selected = eligible.loc[start:end]
    eligible_count = int(selected.to_numpy().sum())
    valid_count = int(result.notna().to_numpy().sum())
    diagnostics = {
        "eligible_count": eligible_count,
        "ineligible_count": int(selected.size - eligible_count),
        "missing_count": eligible_count - valid_count,
        "valid_count": valid_count,
    }
    return result, diagnostics
