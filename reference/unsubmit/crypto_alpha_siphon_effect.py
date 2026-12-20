import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "30"))
MINUTES_PER_DAY = int(os.getenv("FACTOR_MINUTES_PER_DAY", "390"))
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "128"))

TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
SOURCE_TZ = os.getenv("FACTOR_SOURCE_TZ", "UTC")
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:30")
SESSION_END = os.getenv("FACTOR_SESSION_END", "16:00")
USE_SESSION_ONLY = os.getenv("FACTOR_USE_SESSION_ONLY", "1") == "1"

VOLUME_KEY = os.getenv("FACTOR_VOLUME_KEY", "volume")
AMOUNT_KEY = os.getenv("FACTOR_AMOUNT_KEY", "dollar_volume")
CLOSE_KEY = os.getenv("FACTOR_CLOSE_KEY", "close")
SELL_AMOUNT_KEY = os.getenv("FACTOR_SELL_AMOUNT_KEY", AMOUNT_KEY)

HOT_MINUTES_OVERRIDE = os.getenv("FACTOR_HOT_MINUTES")
HOT_FRACTION = float(os.getenv("FACTOR_HOT_FRACTION", "0.10"))
REFLOW_OBSERVATIONS = 1
REFLOW_BARS = int(os.getenv("FACTOR_REFLOW_BARS", "5"))
EXCLUDE_CLOSE_BARS_FOR_HEAT = int(os.getenv("FACTOR_EXCLUDE_CLOSE_BARS_FOR_HEAT", "3"))
SHIFT_DAYS = int(os.getenv("FACTOR_SHIFT_DAYS", "1"))

# Existing crypto fields do not include active sell amount, so dollar_volume is the default flow proxy.
# Override FACTOR_SELL_AMOUNT_KEY if a directional flow field becomes available.

# The report says the raw net-siphon residual is a reverse factor. Default output is positive-oriented.
SIPHON_SIGN = float(os.getenv("FACTOR_SIPHON_SIGN", "-1"))

META = {
    "factor_name": "ms_siphon_effect",
    "author": "replicated_from_minsheng_report",
    "level": "minutes",
    "tag": "siphon_effect",
    "category": "liquidity_flow",
}

SETTING = {
    "data_needed": list(dict.fromkeys([VOLUME_KEY, AMOUNT_KEY, CLOSE_KEY, SELL_AMOUNT_KEY])),
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _to_target_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.index.tz is None:
        return frame.tz_localize(SOURCE_TZ).tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _session_mask(index: pd.DatetimeIndex) -> np.ndarray:
    if not USE_SESSION_ONLY:
        return np.ones(len(index), dtype=bool)
    t = pd.Series(index.time, index=index)
    session = (t >= pd.Timestamp(SESSION_START).time()) & (t < pd.Timestamp(SESSION_END).time())
    return session.to_numpy()


def _hot_minutes_for_session(session_bars: int) -> int:
    if HOT_MINUTES_OVERRIDE is not None:
        return max(int(HOT_MINUTES_OVERRIDE), 1)
    heat_and_reflow = int(round(session_bars * HOT_FRACTION))
    return max(heat_and_reflow - REFLOW_OBSERVATIONS, 1)


def _pct_change_by_day(close_et: pd.DataFrame) -> pd.DataFrame:
    dates = close_et.index.normalize()
    return close_et.groupby(dates).pct_change(fill_method=None)


def _volume_ratio_by_day(volume_et: pd.DataFrame) -> pd.DataFrame:
    dates = volume_et.index.normalize()
    prev = volume_et.groupby(dates).shift(1)
    ratio = volume_et.div(prev.where(prev > 0))
    return ratio.replace([np.inf, -np.inf], np.nan)


def _corr_with_vector(mat: pd.DataFrame, vec: pd.Series) -> pd.Series:
    """Column-wise Pearson correlation with a same-index vector."""
    if len(vec) < 2:
        return pd.Series(np.nan, index=mat.columns)
    x = mat.astype(float)
    y = vec.astype(float)
    valid_y = y.notna()
    x = x.loc[valid_y]
    y = y.loc[valid_y]
    n = x.notna().sum(axis=0)
    if len(y) < 2:
        return pd.Series(np.nan, index=mat.columns)
    xm = x.mean(axis=0, skipna=True)
    ym = y.mean(skipna=True)
    cov = x.sub(xm, axis=1).mul(y - ym, axis=0).sum(axis=0, min_count=2)
    xvar = x.sub(xm, axis=1).pow(2).sum(axis=0, min_count=2)
    yvar = float(((y - ym) ** 2).sum())
    corr = cov.div(np.sqrt(xvar * yvar))
    corr[n < 2] = np.nan
    return corr


def _cross_section_residual(y: pd.Series, x: pd.Series) -> pd.Series:
    valid = x.notna() & y.notna()
    res = pd.Series(np.nan, index=y.index, dtype=float)
    if valid.sum() < 3:
        return res
    xv = x[valid].astype(float).to_numpy()
    yv = y[valid].astype(float).to_numpy()
    x_mean = xv.mean()
    y_mean = yv.mean()
    denom = ((xv - x_mean) ** 2).sum()
    if denom <= 0:
        res.loc[valid] = yv - y_mean
        return res
    beta = ((xv - x_mean) * (yv - y_mean)).sum() / denom
    alpha = y_mean - beta * x_mean
    res.loc[valid] = yv - (alpha + beta * xv)
    return res


def _calc_daily_raw(volume: pd.DataFrame, amount: pd.DataFrame, close: pd.DataFrame, sell_amount: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_target_index(volume).clip(lower=0)
    amount_et = _to_target_index(amount).clip(lower=0)
    close_et = _to_target_index(close)
    sell_et = _to_target_index(sell_amount).clip(lower=0)

    common_index = volume_et.index.intersection(amount_et.index).intersection(close_et.index).intersection(sell_et.index)
    common_columns = volume_et.columns.intersection(amount_et.columns).intersection(close_et.columns).intersection(sell_et.columns)
    volume_et = volume_et.loc[common_index, common_columns]
    amount_et = amount_et.loc[common_index, common_columns]
    close_et = close_et.loc[common_index, common_columns]
    sell_et = sell_et.loc[common_index, common_columns]

    sess = _session_mask(common_index)
    volume_et = volume_et.loc[sess]
    amount_et = amount_et.loc[sess]
    close_et = close_et.loc[sess]
    sell_et = sell_et.loc[sess]

    dates = volume_et.index.normalize()
    ret = _pct_change_by_day(close_et)
    am = _volume_ratio_by_day(volume_et)
    ta = amount_et.groupby(dates).transform("sum").replace(0, np.nan)

    weighted_ret_num = ret.mul(ta).sum(axis=1, min_count=1)
    weighted_ret_den = ta.where(ret.notna()).sum(axis=1, min_count=1).replace(0, np.nan)
    market_ret = weighted_ret_num.div(weighted_ret_den)

    ram = am.where(ret.gt(market_ret, axis=0), 0.0).replace([np.inf, -np.inf], np.nan)
    market_heat = ram.mul(ta).sum(axis=1, min_count=1).div(ta.sum(axis=1, min_count=1).replace(0, np.nan))

    out = []
    for day, idx in volume_et.groupby(dates).groups.items():
        day_idx = pd.Index(idx)
        hot_minutes = _hot_minutes_for_session(len(day_idx))
        if len(day_idx) < hot_minutes + REFLOW_BARS + 2:
            continue

        day_sell = sell_et.loc[day_idx]
        denom = float(day_sell.sum(axis=1, min_count=1).sum())
        if not np.isfinite(denom) or denom <= 0:
            out.append(pd.Series(np.nan, index=common_columns, name=day))
            continue

        indiv_share = day_sell / denom
        market_share = day_sell.sum(axis=1, min_count=1) / denom

        heat = market_heat.loc[day_idx].copy()
        valid_heat = pd.Series(True, index=day_idx)

        # Exclude the closing auction / final bars when selecting hot minutes.
        if EXCLUDE_CLOSE_BARS_FOR_HEAT > 0:
            valid_heat.iloc[-EXCLUDE_CLOSE_BARS_FOR_HEAT:] = False

        candidate_heat = heat.loc[valid_heat & heat.notna()]
        if len(candidate_heat) < hot_minutes:
            out.append(pd.Series(np.nan, index=common_columns, name=day))
            continue
        hot_idx = candidate_heat.nlargest(hot_minutes).index

        siphon = _corr_with_vector(indiv_share.loc[hot_idx], market_share.loc[hot_idx])

        reflow_idx = day_idx[-REFLOW_BARS:]
        reflow_indiv = indiv_share.loc[reflow_idx].sum(axis=0, min_count=1)
        reflow_market = pd.Series([market_share.loc[reflow_idx].sum()], index=["__reflow__"])

        comb_indiv = pd.concat([indiv_share.loc[hot_idx], pd.DataFrame([reflow_indiv], index=["__reflow__"])], axis=0)
        comb_market = pd.concat([market_share.loc[hot_idx], reflow_market], axis=0)
        combined = _corr_with_vector(comb_indiv, comb_market)

        net_siphon = _cross_section_residual(combined, siphon)
        net_siphon.name = day
        out.append(net_siphon)

    if not out:
        return pd.DataFrame(columns=common_columns, dtype=float)
    return pd.DataFrame(out).sort_index()


def _daily_factor(volume: pd.DataFrame, amount: pd.DataFrame, close: pd.DataFrame, sell_amount: pd.DataFrame) -> pd.DataFrame:
    raw = _calc_daily_raw(volume, amount, close, sell_amount)
    positive_oriented = raw * SIPHON_SIGN
    return positive_oriented.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).mean().shift(SHIFT_DAYS)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volume = data_ctx[VOLUME_KEY]
    amount = data_ctx[AMOUNT_KEY]
    close = data_ctx[CLOSE_KEY]
    sell_amount = data_ctx[SELL_AMOUNT_KEY]

    factor_daily = _daily_factor(volume, amount, close, sell_amount)
    volume_et = _to_target_index(volume)
    aligned = factor_daily.reindex(volume_et.index.normalize())
    aligned.index = volume.index

    factor = pd.DataFrame(index=volume.index, columns=volume.columns, dtype=np.float32)
    for cols in _chunk_columns(list(volume.columns), CHUNK_SIZE):
        use_cols = [c for c in cols if c in aligned.columns]
        factor.loc[:, use_cols] = aligned.loc[:, use_cols].to_numpy(dtype=np.float32)
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)
