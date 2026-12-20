"""crypto_alpha_ppo_3_123_20260709150104 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_ppo_3_123_20260709150104.py
      （PPO shadow 候选单因子: EMA($price_peak_minutes_120d, 20d)；原
      level="minutes" 为日度指标广播到分钟）。
公式: price_peak_minutes_120d = -(日内振幅突增孤立 bar 计数的 120 日滚动和,
      min_periods=60)；factor = EMA_20d(price_peak_minutes_120d)，EMA 为原版
      定长窗口加权算子（alpha=1-2/(1+W)，权重 alpha**[W..1] 归一化，窗口须全
      有效）。原版注记: 该候选曾因 train_rankic_spread_sign_mismatch 被拒，
      符号按字面表达式复刻，未做方向修正。
可得性: 日 D 指标用日 D 全天 5m 数据，输出日 = 数据最后一日 D；框架 D+1
      开盘执行。原版 rolling(120).sum().shift(1) 的 shift(1) 是分钟级回测的
      可用性写法，日频框架下由执行延迟天然覆盖，故去除（README 规则 1）。
      原版末尾"日度值重采样广播回分钟索引"的写法按 README 规则 1-2 收敛为
      直接输出日频宽表。日内峰值检测用 numpy 相邻切片（允许日内回看）。
字段映射: close/high/low 直接使用本地 5m klines 同名字段；原版
      open/volume/turnover/tradable_mask 在计算中未实际使用，不列入
      data_needed；tradable_mask 删除，掩码退化为"当日 last close 非 NaN"
      （原版 tradable_mask 缺失时的回退口径）。
已知差异: 日内统计基于 288 根 5m bar（原版 1440 根 1m bar），峰值计数粒度
      变粗；输出 dtype 为 float64（原版 float32）。
warmup 计算: 原 WARMUP_DAYS=180 → ceil(180*1440/1440) + 2 = 182 自然日；
      最长链路 rolling(120, min60) → 第 59 天起有值，再叠加 20 日 EMA 需全
      有效窗口 → 第 78 天起有值，182 日充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_ppo_3_123_20260709150104",
    "author": "wesleywu",
    "level": "daily",
    "category": "single",
    "description": "PPO shadow candidate: 20d EMA of -(120d rolling sum of "
                   "intraday price-peak minutes), daily aggregates from 5m bars",
}

SETTING = {
    "data_needed": ["close", "high", "low"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 182,
    "preprocessing": "none",
    "params": {
        "eps": 1e-12,
        "peak_window_days": 120,
        "peak_min_periods": 60,
        "ema_window_days": 20,
    },
    "factor_direction": 1,
}


def _day_groups(index: pd.Index) -> list[tuple[pd.Timestamp, np.ndarray]]:
    dt_index = pd.DatetimeIndex(index)
    day_index = dt_index.normalize()
    positions = pd.Series(np.arange(len(dt_index), dtype=np.int64), index=dt_index)
    return [
        (day, group.to_numpy(dtype=np.int64, copy=False))
        for day, group in positions.groupby(day_index, sort=True)
    ]


def _rowwise_price_peak_minutes(
    minute_high: np.ndarray,
    minute_low: np.ndarray,
    minute_close: np.ndarray,
    eps: float,
) -> np.ndarray:
    amplitude = (minute_high - minute_low) / (minute_close + eps)
    valid = (
        np.isfinite(amplitude)
        & np.isfinite(minute_close)
        & (minute_close > 0.0)
        & (minute_high >= minute_low)
    )
    amplitude = np.where(valid, amplitude, np.nan)
    amp_valid = np.isfinite(amplitude)
    count = amp_valid.sum(axis=0)
    safe = np.where(amp_valid, amplitude, 0.0)
    mean = safe.sum(axis=0) / np.maximum(count, 1)
    centered = np.where(amp_valid, amplitude - mean, 0.0)
    std = np.sqrt((centered * centered).sum(axis=0) / np.maximum(count, 1))
    jump = amplitude > std[None, :]
    prev_jump = np.zeros_like(jump, dtype=bool)
    next_jump = np.zeros_like(jump, dtype=bool)
    prev_jump[1:] = jump[:-1]
    next_jump[:-1] = jump[1:]
    peak = jump & ~(prev_jump & next_jump)
    peak = np.where(amp_valid, peak, False)
    return peak.astype(np.float64).sum(axis=0)


def _daily_price_peak_minutes(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    eps: float,
) -> pd.DataFrame:
    groups = _day_groups(close.index)
    days = [day for day, _ in groups]
    peak = np.full((len(groups), len(close.columns)), np.nan, dtype=np.float64)

    for row, (_, positions) in enumerate(groups):
        peak[row] = _rowwise_price_peak_minutes(
            high.iloc[positions].to_numpy(dtype=np.float64, copy=False),
            low.iloc[positions].to_numpy(dtype=np.float64, copy=False),
            close.iloc[positions].to_numpy(dtype=np.float64, copy=False),
            eps,
        )

    return pd.DataFrame(peak, index=pd.Index(days), columns=close.columns)


def _rolling_ema(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    window = int(window)
    alpha = 1.0 - 2.0 / (1.0 + window)
    weights = alpha ** np.arange(window, 0, -1, dtype=np.float64)
    weights /= weights.sum()

    arr = frame.to_numpy(dtype=np.float64, copy=False)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    for row in range(window - 1, arr.shape[0]):
        block = arr[row - window + 1:row + 1]
        valid = np.isfinite(block).all(axis=0)
        if np.any(valid):
            out[row, valid] = (block[:, valid] * weights[:, None]).sum(axis=0)
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")

    # 1) Daily intraday price-peak minutes.
    peak_daily = _daily_price_peak_minutes(high, low, close, p["eps"])

    # 2) 120-day rolling sum (template's price_peak_minutes_120d definition;
    #    original trailing shift(1) removed: framework executes at D+1 open).
    price_peak_minutes_120d = -peak_daily.rolling(
        p["peak_window_days"], min_periods=p["peak_min_periods"]
    ).sum()

    # 3) 20-day EMA of the 120-day peak-minutes feature.
    factor_daily = _rolling_ema(price_peak_minutes_120d, p["ema_window_days"])

    # 4) NaN-only mask (tradable_mask dropped): day must have a last close.
    daily_close = close.groupby(close.index.normalize()).last()
    factor_daily = factor_daily.where(daily_close.notna())

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
