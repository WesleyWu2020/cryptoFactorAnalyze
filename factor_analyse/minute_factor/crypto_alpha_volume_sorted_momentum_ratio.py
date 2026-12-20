"""crypto_alpha_volume_sorted_momentum_ratio — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volume_sorted_momentum_ratio.py（原 1 分钟线
      版本，numba kernel 已改写为逐列 numpy 循环，数值口径一致）。
公式: 美东 session(09:30–11:30 ET, 左闭) 内，session 日 close = 末根 bar close、
      session 日 volume = bar volume 求和（clip 负值为 0）；session 日收益
      ret_d = close_d/close_{d-1} - 1（prev_close=0 记 NaN）。每 symbol 在
      30 个 session 日滚动窗内（30 天全部有效才出值），按 volume 升序排序，
      取量最低 15 日收益和 low_sum 与量最高 15 日收益和 high_sum，
      factor = high_sum / low_sum（low_sum=0 或比值非有限记 NaN）。
可得性: 窗口右端 = session 日 D（含 D 的 09:30–11:25 ET bar），输出日 = 该
      指标最后一根贡献 bar 所在的 UTC 日（美东日内 session 即同一 UTC 日）；
      框架 D+1 开盘执行。原版 kernel 把窗口值写到 end_day+1（分钟级回测的
      可用性平移，且因此丢弃最后一个窗口），由框架执行延迟天然覆盖，故改为
      写到 end_day。无未来函数。
字段映射: close/volume 直接使用本地 5m klines 同名字段。原版 SIGNAL_FREQ=
      "5min" 的 1m→5m 重采样在本地 5m 网格上为恒等操作，故省略；原环境变量
      FACTOR_CHUNK_SIZE（默认 2）对应的分块逻辑去掉；float32→float64，数值
      差异可忽略。
warmup: ceil((30+1)*1440/1440) + 2 = 33 自然日（最长回看链 = 30 个 session
      日窗口 + 1 个前序 session 日用于首项收益 = 31 天）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volume_sorted_momentum_ratio",
    "author": "wesleywu",
    "level": "daily",
    "category": "momentum",
    "description": "30d window of US-session (09:30-11:30 ET) daily returns sorted "
                   "by session volume: sum of top-15-volume-day returns over sum "
                   "of bottom-15-volume-day returns, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 33,
    "preprocessing": "none",
    "params": {
        "window_days": 30,
        "tail_days": 15,
        "target_tz": "America/New_York",
        "session_start": "09:30",
        "session_end": "11:30",
    },
    "factor_direction": 1,
}


def _tail_ratio_by_sorter(metric: pd.DataFrame, sorter: pd.DataFrame,
                          window: int, tail: int) -> pd.DataFrame:
    """逐列 numpy 循环复刻原 numba kernel: 窗口内按 sorter 升序排序，
    比较 tail 高/低组的 metric 和；要求 window 天全部有效。"""
    m = metric.to_numpy(dtype="float64")
    s = sorter.to_numpy(dtype="float64")
    n_days, n_cols = m.shape
    out = np.full((n_days, n_cols), np.nan)
    for col in range(n_cols):
        mc = m[:, col]
        sc = s[:, col]
        for end in range(window - 1, n_days):
            mw = mc[end - window + 1:end + 1]
            sw = sc[end - window + 1:end + 1]
            if (np.isnan(mw) | np.isnan(sw)).any():
                continue
            order = np.argsort(sw)
            low_sum = float(mw[order[:tail]].sum())
            high_sum = float(mw[order[window - tail:]].sum())
            if low_sum == 0.0:
                continue
            ratio = high_sum / low_sum
            if np.isfinite(ratio):
                out[end, col] = ratio
    return pd.DataFrame(out, index=metric.index, columns=metric.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64").clip(lower=0)

    et_index = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    close_et = close.copy(deep=False)
    close_et.index = et_index
    volume_et = volume.copy(deep=False)
    volume_et.index = et_index

    session_close = close_et.between_time(p["session_start"], p["session_end"],
                                          inclusive="left")
    session_volume = volume_et.between_time(p["session_start"], p["session_end"],
                                            inclusive="left")

    day = session_close.index.normalize()
    daily_close = session_close.groupby(day).last()
    daily_volume = session_volume.groupby(day).sum()

    ret = daily_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    ratio_daily = _tail_ratio_by_sorter(ret, daily_volume,
                                        p["window_days"], p["tail_days"])

    last_bar_utc = (
        session_close.index.to_series().groupby(day).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    ratio_utc = ratio_daily.groupby(last_bar_utc).last()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = ratio_utc.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
