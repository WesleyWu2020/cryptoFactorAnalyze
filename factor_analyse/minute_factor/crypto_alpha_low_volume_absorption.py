"""crypto_alpha_low_volume_absorption — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_low_volume_absorption.py（原 1 分钟线版本）。
公式: event_score = LowScore * VolumeShock * SellPressure * PriceResilience，其中
      LowScore = 1 - 收盘价在过去 288 根(=1 日)区间中的位置(clip 0..1)，
      VolumeShock = quote_volume 相对过去 48 根(=240min)成交额中位数的放量(clip 后归一)，
      SellPressure = clip(1 - 2*taker_buy_quote_volume/quote_volume, 0)，
      PriceResilience = 0.5*收盘位置(close-low)/(high-low) + 0.5*跌不动
      (1 + 收益/12 根(=60min)|收益|均值, clip 0..1)；
      日频输出 = 当日 event_score 的 bar 均值（正号，低位承接看多）。
可得性: 日 D 输出用日 D 全天 5m bar 及其历史滚动窗口，输出日期为 D；框架
      D+1 开盘执行，无未来函数。原版 groupby(day).mean().shift(1) 的 shift 是
      分钟级回测可用性写法，由框架执行延迟天然覆盖，故去除。
字段映射: close/high/low/quote_volume/taker_buy_quote_volume 直接使用本地 5m
      klines 同名字段；原版 returns_1m 字段本地不存在，按批注改为本地
      close.pct_change() 的 5m bar 收益（响应尺度由 1m 收益变为 5m 收益，
      为已知口径差异）；窗口 1440/240/60 分钟 -> 288/48/12 根 5m bar；
      原环境变量 FACTOR_CHUNK_SIZE(默认 8) 固化进 params。
warmup: 原 (1440+1440)min = 2 自然日 -> ceil(2)+2 = 4 天；最长依赖链为
      288 根滚动窗口(1 日)，4 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_low_volume_absorption",
    "author": "wesleywu",
    "level": "daily",
    "category": "pvc",
    "description": "low-position abnormal taker selling with resilient price "
                   "(absorption), positive bounded event score averaged per day, "
                   "from 5m bars",
}

SETTING = {
    "data_needed": ["close", "high", "low", "quote_volume", "taker_buy_quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 4,
    "preprocessing": "none",
    "params": {
        "position_window_bars": 288,
        "volume_window_bars": 48,
        "response_window_bars": 12,
        "chunk_size": 8,
        "eps": 1e-12,
    },
    "factor_direction": 1,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for start in range(0, len(columns), chunk_size):
        yield columns[start:start + chunk_size]


def _daily_score_chunk(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    bar_ret: pd.DataFrame,
    quote_volume: pd.DataFrame,
    taker_buy_quote_volume: pd.DataFrame,
    p: dict,
) -> pd.DataFrame:
    eps = p["eps"]
    rolling_low = close.rolling(p["position_window_bars"], min_periods=p["position_window_bars"]).min()
    rolling_high = close.rolling(p["position_window_bars"], min_periods=p["position_window_bars"]).max()
    low_score = (1.0 - (close - rolling_low) / (rolling_high - rolling_low + eps)).clip(0.0, 1.0)

    volume_median = quote_volume.where(quote_volume >= 0).rolling(
        p["volume_window_bars"], min_periods=p["volume_window_bars"]).median()
    volume_shock = ((quote_volume / (volume_median + eps)).clip(1.0, 5.0) - 1.0) / 4.0
    volume_shock = volume_shock.where(quote_volume > 0)

    buy_ratio = (taker_buy_quote_volume / (quote_volume + eps)).where(quote_volume > 0).clip(0.0, 1.0)
    sell_pressure = (1.0 - 2.0 * buy_ratio).clip(lower=0.0)

    close_location = ((close - low) / (high - low + eps)).clip(0.0, 1.0)
    return_scale = bar_ret.abs().rolling(p["response_window_bars"], min_periods=p["response_window_bars"]).mean()
    downside_stall = (1.0 + bar_ret / (return_scale + eps)).clip(0.0, 1.0)
    price_resilience = 0.5 * close_location + 0.5 * downside_stall

    event_score = low_score * volume_shock * sell_pressure * price_resilience
    return event_score.groupby(close.index.normalize()).mean()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    bar_ret = close.pct_change()

    parts = []
    for columns in _chunk_columns(list(close.columns), p["chunk_size"]):
        parts.append(_daily_score_chunk(
            close.loc[:, columns], data_ctx["high"].loc[:, columns].astype("float64"),
            data_ctx["low"].loc[:, columns].astype("float64"), bar_ret.loc[:, columns],
            data_ctx["quote_volume"].loc[:, columns].astype("float64"),
            data_ctx["taker_buy_quote_volume"].loc[:, columns].astype("float64"), p,
        ))
    factor_daily = pd.concat(parts, axis=1)[close.columns]

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
