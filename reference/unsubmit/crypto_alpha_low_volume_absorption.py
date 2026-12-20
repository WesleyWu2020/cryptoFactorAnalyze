import os

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event": {"id": "taker_imbalance", "statement": "主动卖出失衡在异常成交量中出现"},
    "context": {"id": "recent_extreme_zone", "statement": "价格位于过去 1440 分钟区间低位"},
    "qualities": [
        {"id": "taker_confirm", "statement": "Binance taker 买入成交额占比确认卖压"},
        {"id": "volume_confirm", "statement": "相对 240 分钟成交额中位数的异常放量确认"},
        {"id": "intraday_structure", "statement": "close-location 与分钟收益响应刻画卖压承接"},
    ],
    "direction": {"id": "reversal", "statement": "卖压被承接且不再下跌，预期随后反弹"},
    "output": {"id": "bounded_score", "statement": "各成分裁剪到 [0, 1] 后相乘的 [0, 1] 分数"},
    "mechanism": "近期低位的异常卖方主动成交若未带来继续下跌，且收盘远离当分钟低点，说明限价买方承接；"
                 "卖压耗尽后未来一日收益偏正。",
    "fields": ["close", "high", "low", "returns_1m", "quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "1d",
    "invalidation": "RankIC 不显著为正，或移除卖方流/价格响应后表现不变（订单流背离机制不成立）",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|recent_extreme_zone|intraday_structure+taker_confirm+volume_confirm|reversal|bounded_score",
}

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "pvc",
    "hypothesis": "1440 分钟低位的异常卖方 taker 流，如果没有造成进一步下跌且收盘脱离分钟低点，"
                  "反映被动买方承接，次日应有正向截面收益。",
    "change": "新建低位承接因子：分钟 LowScore、相对 240m 中位数的 VolumeShock、SellPressure 与"
              "PriceResilience 相乘；UTC 日均后 shift(1) 广播。",
    "expected": "RankIC 0.01~0.03、RankICIR > 2、ls_netir > 1；事件分数有界，日频换手预期 < 0.8，"
                "coverage > 0.6，prod_corr < 0.85。",
}


TYPE = "regular"

POSITION_WINDOW = 1440
VOLUME_WINDOW = 240
RESPONSE_WINDOW = 60
MINUTES_PER_DAY = 1440
WARMUP_BARS = (POSITION_WINDOW + MINUTES_PER_DAY)
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_low_volume_absorption",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "low_volume_absorption",
    "category": "pvc",
}

SETTING = {
    "data_needed": ["close", "high", "low", "quote_volume", "taker_buy_quote_volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    for start in range(0, len(columns), max(int(chunk_size), 1)):
        yield columns[start:start + max(int(chunk_size), 1)]


def _calc_chunk(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    returns_1m: pd.DataFrame,
    quote_volume: pd.DataFrame,
    taker_buy_quote_volume: pd.DataFrame,
) -> pd.DataFrame:
    rolling_low = close.rolling(POSITION_WINDOW, min_periods=POSITION_WINDOW).min()
    rolling_high = close.rolling(POSITION_WINDOW, min_periods=POSITION_WINDOW).max()
    low_score = (1.0 - (close - rolling_low) / (rolling_high - rolling_low + EPS)).clip(0.0, 1.0)

    volume_median = quote_volume.where(quote_volume >= 0).rolling(VOLUME_WINDOW, min_periods=VOLUME_WINDOW).median()
    volume_shock = ((quote_volume / (volume_median + EPS)).clip(1.0, 5.0) - 1.0) / 4.0
    volume_shock = volume_shock.where(quote_volume > 0)

    buy_ratio = (taker_buy_quote_volume / (quote_volume + EPS)).where(quote_volume > 0).clip(0.0, 1.0)
    sell_pressure = (1.0 - 2.0 * buy_ratio).clip(lower=0.0)

    close_location = ((close - low) / (high - low + EPS)).clip(0.0, 1.0)
    return_scale = returns_1m.abs().rolling(RESPONSE_WINDOW, min_periods=RESPONSE_WINDOW).mean()
    downside_stall = (1.0 + returns_1m / (return_scale + EPS)).clip(0.0, 1.0)
    price_resilience = 0.5 * close_location + 0.5 * downside_stall

    event_score = low_score * volume_shock * sell_pressure * price_resilience
    day = close.index.normalize()
    daily_score = event_score.groupby(day).mean().shift(1)
    factor = daily_score.reindex(day)
    factor.index = close.index
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    returns_1m = data_ctx.get("returns_1m")
    if returns_1m is None:
        returns_1m = close.pct_change(fill_method=None)
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
    for columns in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, columns] = _calc_chunk(
            close.loc[:, columns], data_ctx["high"].loc[:, columns], data_ctx["low"].loc[:, columns],
            returns_1m.loc[:, columns], data_ctx["quote_volume"].loc[:, columns],
            data_ctx["taker_buy_quote_volume"].loc[:, columns],
        )
    return factor
