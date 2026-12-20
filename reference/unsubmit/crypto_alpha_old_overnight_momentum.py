import gc
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

TYPE = "regular"

WINDOW_DAYS        = int(os.getenv("FACTOR_WINDOW_DAYS", "60"))
MINUTES_PER_DAY    = 1440
TARGET_TZ          = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
SESSION_START      = os.getenv("FACTOR_SESSION_START", "09:30")
SESSION_END        = os.getenv("FACTOR_SESSION_END", "12:00")
CHUNK_SIZE         = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
MAX_WORKERS        = max(int(os.getenv("FACTOR_MAX_WORKERS", "1")), 1)
OUTPUT_ALPHA       = os.getenv("FACTOR_OUTPUT_ALPHA", "1") == "1"
STRICT_DIRECTION   = os.getenv("FACTOR_STRICT_REPORT_DIRECTION", "0") == "1"
WARMUP_BARS        = (WINDOW_DAYS + 3) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_old_overnight_momentum",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "old_overnight_momentum",
    "category": "intraday",
}

SETTING = {
    "data_needed": ["open", "close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}

# ─── 预解析常量，避免每次 chunk 重复计算 ────────────────────────────────────
def _parse_hhmm(value: str) -> int:
    h, m = value.split(":", 1)
    return int(h) * 60 + int(m)

_SESSION_START_MIN = _parse_hhmm(SESSION_START)
_SESSION_END_MIN   = _parse_hhmm(SESSION_END)


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i : i + chunk_size]


def _to_tz_numpy(frame: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """转时区后立刻提取 float32 numpy，释放 DataFrame。返回 (array, tz-aware index)。"""
    if TARGET_TZ.upper() != "UTC" or frame.index.tz is not None:
        if frame.index.tz is None:
            frame = frame.tz_localize("UTC").tz_convert(TARGET_TZ)
        else:
            frame = frame.tz_convert(TARGET_TZ)
    return frame.to_numpy(dtype=np.float32, copy=False), frame.index


def _session_mask(index: pd.DatetimeIndex) -> np.ndarray:
    """返回 bool 数组，True 表示该分钟在交易时段内。"""
    mod = index.hour * 60 + index.minute   # (T,) int
    s, e = _SESSION_START_MIN, _SESSION_END_MIN
    if s <= e:
        return (mod >= s) & (mod < e)
    return (mod >= s) | (mod < e)


def _build_day_ids(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """
    把 index 映射为 0-based 连续整数 day_id。
    返回 (day_ids: int32 (T,), unique_day_ts: int64 (n_days,))
    """
    dates = index.normalize().view(np.int64)
    unique_days, day_ids = np.unique(dates, return_inverse=True)
    return day_ids.astype(np.int32), unique_days


def _groupby_first_last_numpy(
    arr: np.ndarray,         # (T_session, C)
    day_ids: np.ndarray,     # (T_session,)  0-based
    n_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    纯 numpy 实现 groupby(day).first() 和 groupby(day).last()。
    返回 (first: n_days×C, last: n_days×C)，无数据的天填 nan。
    """
    C = arr.shape[1]
    first = np.full((n_days, C), np.nan, dtype=np.float32)
    last  = np.full((n_days, C), np.nan, dtype=np.float32)

    # 利用 day_ids 是有序的（时间序列单调）→ 只需扫描边界
    # 找每天的第一行和最后一行索引
    # 因为时间是升序的，第一次出现 = first，最后一次出现 = last
    if len(day_ids) == 0:
        return first, last

    change = np.concatenate(([True], day_ids[1:] != day_ids[:-1]))  # 每天起始位置
    first_idx = np.where(change)[0]                                   # (n_days,)
    last_idx  = np.concatenate((first_idx[1:] - 1, [len(day_ids) - 1]))

    for i, (fi, li) in enumerate(zip(first_idx, last_idx)):
        d = day_ids[fi]
        row_f = arr[fi]
        row_l = arr[li]
        # valid price: > 0 且有限
        valid_f = (row_f > 0) & np.isfinite(row_f)
        valid_l = (row_l > 0) & np.isfinite(row_l)
        first[d] = np.where(valid_f, row_f, np.nan)
        last[d]  = np.where(valid_l, row_l, np.nan)

    return first, last


def _rolling_log_product(
    gross_ret: np.ndarray,   # (n_days, C)  1+r，nan 表示无效
    window: int,
) -> np.ndarray:             # (n_days, C)
    """
    用 log-cumsum 在 O(n_days×C) 内完成 rolling(window).product(1+r)，
    彻底替代 rolling().apply(np.prod)，内存节省 O(window) 倍。
    结果已 shift(1)（即用前 window 天计算当天因子）。
    """
    n_days, C = gross_ret.shape
    result = np.full((n_days, C), np.nan, dtype=np.float64)

    valid = (gross_ret > 0) & np.isfinite(gross_ret)
    log_r = np.where(valid, np.log(gross_ret.astype(np.float64)), np.nan)

    # 用 nan-aware cumsum：nan 替换为 0 累加，同时记录 nan 计数
    log_filled  = np.where(np.isfinite(log_r), log_r, 0.0)
    nan_cnt     = (~np.isfinite(log_r)).astype(np.int32)

    cum_log  = np.cumsum(log_filled, axis=0)   # (n_days, C)
    cum_nan  = np.cumsum(nan_cnt,    axis=0)   # (n_days, C)

    # rolling sum of window ending at row i (包含 i)
    # shift(1) → 用 [i-window, i-1] 这个窗口
    # 即 hi = i-1, lo = i-1-window
    if n_days <= window:
        return result.astype(np.float32)

    hi = np.arange(window, n_days) - 1        # i-1，从 window 开始
    lo = hi - window                           # i-1-window

    prev_log = np.zeros_like(cum_log[hi])
    prev_nan = np.zeros_like(cum_nan[hi])
    has_prev = lo >= 0
    if has_prev.any():
        prev_log[has_prev] = cum_log[lo[has_prev]]
        prev_nan[has_prev] = cum_nan[lo[has_prev]]

    win_log = cum_log[hi] - prev_log   # (n_days-window, C)
    win_nan = cum_nan[hi] - prev_nan

    # 窗口内有任何 nan → 结果为 nan
    product = np.where(win_nan == 0, np.exp(win_log), np.nan)
    result[window:] = product

    return result.astype(np.float32)


# ─── chunk 主逻辑（全程 numpy，无中间 DataFrame）────────────────────────────

def _calc_chunk(
    open_df:  pd.DataFrame,
    close_df: pd.DataFrame,
) -> np.ndarray:
    # ① 转 numpy + 时区
    O, tz_index = _to_tz_numpy(open_df)    # (T, C) float32
    K, _         = _to_tz_numpy(close_df)

    # ② 交易时段掩码
    session   = _session_mask(tz_index)    # (T,) bool
    O_sess    = O[session]                 # (T_s, C)
    K_sess    = K[session]
    del O, K

    sess_index = tz_index[session]
    if len(sess_index) == 0:
        return np.full((len(tz_index), open_df.shape[1]), np.nan, dtype=np.float32)

    # ③ 日级 id（仅针对 session 内）
    day_ids_sess, unique_days = _build_day_ids(sess_index)
    n_days = len(unique_days)

    # ④ groupby first/last（纯 numpy）
    sess_open,  _          = _groupby_first_last_numpy(O_sess, day_ids_sess, n_days)
    _,           sess_close = _groupby_first_last_numpy(K_sess, day_ids_sess, n_days)
    del O_sess, K_sess

    # ⑤ overnight return：open[d] / close[d-1] - 1
    prev_close     = np.empty_like(sess_close)
    prev_close[0]  = np.nan
    prev_close[1:] = sess_close[:-1]            # shift(1)
    del sess_close

    with np.errstate(divide="ignore", invalid="ignore"):
        overnight_ret = sess_open / prev_close - 1.0   # (n_days, C)
    del sess_open, prev_close

    overnight_ret = np.where(np.isfinite(overnight_ret), overnight_ret, np.nan)

    # ⑥ gross_ret = 1 + r，过滤 r <= -1
    gross_ret = np.where(
        overnight_ret > -1.0,
        1.0 + overnight_ret,
        np.nan,
    ).astype(np.float32)
    del overnight_ret

    # ⑦ rolling product（log-cumsum，O(n_days×C)，已内含 shift(1)）
    factor_daily = _rolling_log_product(gross_ret, WINDOW_DAYS) - 1.0
    del gross_ret

    # ⑧ 方向
    if STRICT_DIRECTION or not OUTPUT_ALPHA:
        factor_daily = -factor_daily

    factor_daily = np.where(np.isfinite(factor_daily), factor_daily, np.nan).astype(np.float32)

    # ⑨ 展开回分钟级（全量 index，含非 session 时段）
    # 用完整 tz_index 的 day_ids 做 lookup
    day_ids_full, unique_days_full = _build_day_ids(tz_index)

    # unique_days_full 与 unique_days 可能不完全一致（warmup 等），需做对齐
    # 构造 unique_days → factor_daily 行的映射
    day_ts_to_row = {ts: i for i, ts in enumerate(unique_days)}
    row_lookup = np.array(
        [day_ts_to_row.get(ts, -1) for ts in unique_days_full],
        dtype=np.int32,
    )

    T_full = len(tz_index)
    C      = factor_daily.shape[1]
    factor_minute = np.full((T_full, C), np.nan, dtype=np.float32)

    valid_rows = row_lookup[day_ids_full] >= 0
    factor_minute[valid_rows] = factor_daily[row_lookup[day_ids_full[valid_rows]]]
    del factor_daily

    gc.collect()
    return factor_minute


# ─── 并行主入口 ──────────────────────────────────────────────────────────────

def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    _open  = data_ctx.get("open")
    open_  = _open  if _open  is not None else data_ctx["opens"]

    _close = data_ctx.get("close")
    close  = _close if _close is not None else data_ctx["closes"]

    all_cols   = list(close.columns)
    col_chunks = list(_chunk_columns(all_cols, CHUNK_SIZE))
    col_pos    = {col: i for i, col in enumerate(all_cols)}

    factor_values = np.full(
        (len(close.index), len(close.columns)),
        np.nan,
        dtype=np.float32,
    )

    def _values(result) -> np.ndarray:
        if isinstance(result, pd.DataFrame):
            return result.to_numpy(dtype=np.float32, copy=False)
        return np.asarray(result, dtype=np.float32)

    if MAX_WORKERS <= 1:
        for cols in col_chunks:
            col_idx = [col_pos[col] for col in cols]
            factor_values[:, col_idx] = _values(_calc_chunk(open_[cols], close[cols]))
            gc.collect()
    else:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {
                pool.submit(_calc_chunk, open_[cols], close[cols]): cols
                for cols in col_chunks
            }
            for fut in as_completed(futures):
                cols = futures[fut]
                col_idx = [col_pos[col] for col in cols]
                factor_values[:, col_idx] = _values(fut.result())
                gc.collect()

    return pd.DataFrame(factor_values, index=close.index, columns=close.columns)
