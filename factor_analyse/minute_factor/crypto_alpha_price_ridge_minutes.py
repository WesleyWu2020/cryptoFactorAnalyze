"""crypto_alpha_price_ridge_minutes — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_price_ridge_minutes.py（原 1 分钟线版本；
      原 META.factor_name 为 crypto_alpha_price_ridge_minutes_USA，改造后与文件名一致）。
公式: 美东 session(09:30–12:00 ET, 左闭) 内 amplitude=(high-low)/close，
      jump = amplitude > 当日 amplitude 样本 std(ddof=1) * 1.0；
      price_ridge = jump 且相邻 bar 至少一侧同为 jump 且与两侧 bar 价格区间
      完全分离（gap）；factor = -60 个 session 日的日 ridge 计数滚动和。
可得性: session(09:30–12:00 ET = 13:30–17:00 UTC) 落在同一 UTC 日，输出日 =
      指标数据日（ET session 日 == UTC 日），框架 D+1 开盘执行，无未来函数。
      原版的 rolling(W).shift(1) 是分钟级回测的可用性写法，由框架执行延迟
      天然覆盖，故去除（保留 rolling(W)，按数据日定日）；日内邻居比较用
      numpy 切片实现（日度口径下日内回看合规，不用 shift(-k)）。
字段映射: high/low/close 直接使用本地 5m klines 同名字段；tradable_mask 删除
      （引擎后置宇宙掩码）；原环境变量 FACTOR_* 默认值已固化进 params；
      ThreadPoolExecutor/_chunk_columns 按改造规则移除（纯循环/向量化）。
warmup: 原 (60+1)*1440 分钟 → ceil(61)+2 = 63 自然日；rolling(60, full) 首个
      有效值需 60 个日度计数，63 日覆盖。
已知差异: 5m 口径下当日 std 与 ridge 判定基于 288 根 bar（原 1440 根），阈值
      命中率随数据频率变化，属预期差异；全程 float64（原版部分 float32）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_price_ridge_minutes",
    "author": "wesleywu",
    "level": "daily",
    "category": "price_structure",
    "description": "negative 60d rolling sum of US-session (09:30-12:00 ET) "
                   "price-ridge bar counts (amplitude > 1x intraday std, gapped "
                   "vs neighbors), from 5m bars",
}

SETTING = {
    "data_needed": ["high", "low", "close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 63,
    "preprocessing": "none",
    "params": {
        "window_days": 60,
        "target_tz": "America/New_York",
        "session_start": "09:30",
        "session_end": "12:00",
        "jump_std_mult": 1.0,
    },
    "factor_direction": 1,
}


def _parse_hhmm(value: str) -> int:
    hour, minute = value.split(":", 1)
    return int(hour) * 60 + int(minute)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    close = data_ctx["close"].astype("float64")

    index_et = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    minute_of_day = index_et.hour * 60 + index_et.minute
    session_mask = np.asarray(
        (minute_of_day >= _parse_hhmm(p["session_start"]))
        & (minute_of_day < _parse_hhmm(p["session_end"]))
    )
    # ET session day == contributing bars' UTC day (session ends 12:00 ET <= 17:00 UTC)
    day_index = index_et.normalize().tz_localize(None)

    high_arr = high.to_numpy(dtype="float64")
    low_arr = low.to_numpy(dtype="float64")
    close_arr = close.to_numpy(dtype="float64")
    valid_arr = (
        np.isfinite(high_arr) & np.isfinite(low_arr) & np.isfinite(close_arr)
        & (high_arr > 0) & (low_arr > 0) & (close_arr > 0)
        & (high_arr >= low_arr)
        & session_mask[:, None]
    )
    valid = pd.DataFrame(valid_arr, index=close.index, columns=close.columns)
    amplitude = ((high - low) / close).where(valid)
    amp_std = amplitude.groupby(day_index).transform("std")
    jump = amplitude.gt(amp_std * p["jump_std_mult"]).to_numpy(dtype=bool)

    codes = pd.factorize(day_index)[0]
    prev_same = np.empty(len(codes), dtype=bool)
    next_same = np.empty(len(codes), dtype=bool)
    prev_same[0] = False
    next_same[-1] = False
    prev_same[1:] = codes[1:] == codes[:-1]
    next_same[:-1] = codes[:-1] == codes[1:]
    prev_same_2d = prev_same[:, None]
    next_same_2d = next_same[:, None]

    n_cols = jump.shape[1]
    false_row = np.zeros((1, n_cols), dtype=bool)
    nan_row = np.full((1, n_cols), np.nan)
    prev_jump = np.vstack([false_row, jump[:-1]]) & prev_same_2d
    next_jump = np.vstack([jump[1:], false_row]) & next_same_2d

    prev_valid = np.vstack([false_row, valid_arr[:-1]]) & prev_same_2d
    next_valid = np.vstack([valid_arr[1:], false_row]) & next_same_2d

    prev_high = np.vstack([nan_row, high_arr[:-1]])
    next_high = np.vstack([high_arr[1:], nan_row])
    prev_low = np.vstack([nan_row, low_arr[:-1]])
    next_low = np.vstack([low_arr[1:], nan_row])

    gap = prev_valid & next_valid & ((prev_high < next_low) | (next_high < prev_low))
    price_ridge = jump & (prev_jump | next_jump) & gap

    ridge = pd.DataFrame(
        price_ridge.astype("float64"), index=close.index, columns=close.columns)
    daily_count = ridge.groupby(day_index).sum()
    daily_valid = valid.groupby(day_index).sum()
    daily_count = daily_count.where(daily_valid > 0)
    factor_daily = -daily_count.rolling(
        p["window_days"], min_periods=p["window_days"]).sum()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
