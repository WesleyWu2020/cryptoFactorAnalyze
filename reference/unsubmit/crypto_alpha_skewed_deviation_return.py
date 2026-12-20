import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "30"))
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = os.getenv("FACTOR_SIGNAL_FREQ", "3min")
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
USE_SESSION_ONLY = os.getenv("FACTOR_USE_SESSION_ONLY", "0") == "1"
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:30")
SESSION_END = os.getenv("FACTOR_SESSION_END", "12:00")
MIN_CS_ASSETS = int(os.getenv("FACTOR_MIN_CS_ASSETS", "5"))
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_skewed_deviation_return",
    "author": "chatgpt",
    "level": "minutes",
    "tag": "skewed_deviation_return",
    "category": "intraday_reversal",
}

SETTING = {
    "data_needed": ["close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _get_frame(data_ctx: dict[str, pd.DataFrame], *names: str) -> pd.DataFrame:
    for name in names:
        frame = data_ctx.get(name)
        if frame is not None:
            return frame
    raise KeyError(f"None of these fields are available in data_ctx: {names}")


def _to_target_tz(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert minute-bar index to TARGET_TZ; naive timestamps are treated as UTC."""
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _resample_close(close_et: pd.DataFrame) -> pd.DataFrame:
    """Use the last close in each signal bar; do not forward-fill missing bars."""
    return close_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()


def _resample_mask(
    mask_et: pd.DataFrame,
    index: pd.DatetimeIndex,
    columns: pd.Index,
) -> pd.DataFrame:
    """Align tradable/listed masks to signal bars. Missing mask means not tradable."""
    mask = mask_et.reindex(columns=columns).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()
    return mask.reindex(index=index, columns=columns).fillna(False).astype(bool)


def _maybe_session_only(frame: pd.DataFrame) -> pd.DataFrame:
    """For 24/7 crypto keep the whole day by default; optional session filter is available."""
    if not USE_SESSION_ONLY:
        return frame
    return frame.between_time(SESSION_START, SESSION_END, inclusive="left")




def _get_target_day_info(index: pd.DatetimeIndex):
    day_keys = index.normalize()
    all_days = pd.DatetimeIndex(day_keys.unique()).sort_values()
    day_codes = all_days.get_indexer(day_keys).astype(np.int32)

    if USE_SESSION_ONLY:
        active_rows = np.zeros(len(index), dtype=bool)
        active_rows[index.indexer_between_time(SESSION_START, SESSION_END, include_start=True, include_end=False)] = True
    else:
        active_rows = np.ones(len(index), dtype=bool)

    return all_days, day_codes, active_rows


def _calc_daily_deviation_sum_np(
    close_values: np.ndarray,
    valid_values: np.ndarray,
    active_rows: np.ndarray,
    day_codes: np.ndarray,
    n_days: int,
    min_cs_assets: int,
) -> np.ndarray:
    n_rows, n_assets = close_values.shape
    out = np.zeros((n_days, n_assets), dtype=np.float32)

    close_values = close_values.astype(np.float64, copy=False)
    valid_values = valid_values.astype(bool, copy=False)

    for i in range(1, n_rows):
        if not active_rows[i]:
            continue

        prev = close_values[i - 1]
        curr = close_values[i]
        ret_valid = (
            valid_values[i]
            & np.isfinite(prev)
            & np.isfinite(curr)
            & (prev > 0.0)
            & (curr > 0.0)
        )

        active_count = int(ret_valid.sum())
        if active_count < min_cs_assets:
            continue

        ret = np.empty(n_assets, dtype=np.float64)
        ret.fill(np.nan)
        ret[ret_valid] = np.log(curr[ret_valid]) - np.log(prev[ret_valid])

        positive = ret_valid & (ret > 0.0)
        negative = ret_valid & (ret < 0.0)

        deviation = np.zeros(n_assets, dtype=np.float64)
        if positive.any():
            deviation[positive] = ret[positive] - ret[positive].mean()
        if negative.any():
            deviation[negative] = ret[negative] - ret[negative].mean()

        row = deviation[ret_valid]
        if row.size < 3:
            continue

        centered = row - row.mean()
        m2 = np.mean(centered * centered)
        if not np.isfinite(m2) or m2 <= 0.0:
            continue

        m3 = np.mean(centered * centered * centered)
        if np.isfinite(m3) and m3 > 0.0:
            out[day_codes[i], ret_valid] += deviation[ret_valid].astype(np.float32)

    return out


def _rolling_std_shifted_np(values: np.ndarray, window: int) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    n_days, n_assets = values.shape
    out = np.full((n_days, n_assets), np.nan, dtype=np.float32)

    if window <= 1 or n_days <= window:
        return out

    finite = np.isfinite(values)
    x = np.where(finite, values, 0.0).astype(np.float64, copy=False)

    csum = np.empty((n_days + 1, n_assets), dtype=np.float64)
    csum2 = np.empty((n_days + 1, n_assets), dtype=np.float64)
    ccnt = np.empty((n_days + 1, n_assets), dtype=np.int32)
    csum[0] = 0.0
    csum2[0] = 0.0
    ccnt[0] = 0

    np.cumsum(x, axis=0, out=csum[1:])
    np.cumsum(x * x, axis=0, out=csum2[1:])
    np.cumsum(finite.astype(np.int32), axis=0, out=ccnt[1:])

    for i in range(window, n_days):
        win_sum = csum[i] - csum[i - window]
        win_sum2 = csum2[i] - csum2[i - window]
        win_count = ccnt[i] - ccnt[i - window]
        ok = win_count == window
        if not ok.any():
            continue

        var = (win_sum2 - win_sum * win_sum / window) / (window - 1)
        var = np.maximum(var, 0.0)
        out[i, ok] = np.sqrt(var[ok]).astype(np.float32)

    return out


def _align_daily_to_original_index(
    factor_daily: pd.DataFrame,
    original_index: pd.Index,
) -> pd.DataFrame:
    """Map daily factor values back to the original minute index."""
    if original_index.tz is None:
        et_index = original_index.tz_localize("UTC").tz_convert(TARGET_TZ)
    else:
        et_index = original_index.tz_convert(TARGET_TZ)

    out = factor_daily.reindex(et_index.normalize())
    out.index = original_index
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    偏锋涨跌幅，适配加密货币分钟数据。

    逻辑：
    1. 使用 close 计算 SIGNAL_FREQ 级别的 1-bar 对数收益率；
    2. 每个时刻分别计算上涨币种、下跌币种的平均收益，作为正向/负向动量基准；
    3. 每个币种减去同方向动量基准，得到偏离度；收益为 0 的币种偏离度记为 0；
    4. 横截面偏离度偏度 > 0 的时刻记为“动量时刻”；
    5. 对动量时刻的偏离度按日求和，计算过去 WINDOW_DAYS 天标准差并滞后 1 天；
    6. 研报中该因子为反向因子，这里输出取负，保证数值越大越偏多。
    """
    close = _get_frame(data_ctx, "close", "closes", "mark_close")
    close_et = _to_target_tz(close)
    close_sig = _resample_close(close_et)

    valid = close_sig.notna() & (close_sig > 0)
    for mask_name in ("tradable_mask", "tradables", "listed_mask"):
        mask_frame = data_ctx.get(mask_name)
        if mask_frame is not None:
            mask_et = _to_target_tz(mask_frame)
            valid &= _resample_mask(mask_et, close_sig.index, close_sig.columns)

    all_days, day_codes, active_rows = _get_target_day_info(close_sig.index)
    daily_values = _calc_daily_deviation_sum_np(
        close_sig.to_numpy(dtype=np.float64, copy=False),
        valid.to_numpy(dtype=bool, copy=False),
        active_rows,
        day_codes,
        len(all_days),
        MIN_CS_ASSETS,
    )

    factor_values = -_rolling_std_shifted_np(daily_values, WINDOW_DAYS)
    factor_daily = pd.DataFrame(factor_values, index=all_days, columns=close_sig.columns)
    return _align_daily_to_original_index(factor_daily, close.index)
