import os

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event": {"id": "taker_imbalance", "statement": "主动买入失衡在异常成交量中出现"},
    "context": {"id": "recent_extreme_zone", "statement": "价格位于过去 1440 分钟区间高位"},
    "qualities": [
        {"id": "taker_confirm", "statement": "Binance taker 买入成交额占比确认买压"},
        {"id": "volume_confirm", "statement": "相对 240 分钟成交额中位数的异常放量确认"},
        {"id": "intraday_structure", "statement": "上影线与分钟收益响应刻画买压派发"},
    ],
    "direction": {"id": "reversal", "statement": "买压被卖方吸收且涨不动，预期随后回落"},
    "output": {"id": "bounded_score", "statement": "各成分裁剪到 [0, 1] 后相乘并取负的 [-1, 0] 分数"},
    "mechanism": "近期高位的异常买方主动成交若未带来继续上涨，且收盘远离当分钟高点，说明限价卖方派发；"
                 "买压耗尽后未来一日收益偏负。",
    "fields": ["close", "high", "low", "returns_1m", "quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "1d",
    "invalidation": "RankIC 不显著为负，或移除买方流/价格响应后表现不变（订单流背离机制不成立）",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|recent_extreme_zone|intraday_structure+taker_confirm+volume_confirm|reversal|bounded_score",
}

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "pvc",
    "hypothesis": "1440 分钟高位的异常买方 taker 流，如果没有造成继续上涨且收盘脱离分钟高点，"
                  "反映被动卖方派发，次日应有负向截面收益。",
    "change": "新建高位派发因子：分钟 HighScore、相对 240m 中位数的 VolumeShock、BuyPressure 与"
              "PriceWeakness 相乘后取负；UTC 日均后 shift(1) 广播。",
    "expected": "RankIC -0.01~-0.03、|RankICIR| > 2、ls_netir > 1；事件分数有界，日频换手预期 < 0.8，"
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
    "factor_name": "crypto_alpha_high_volume_distribution",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "high_volume_distribution",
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
    high_score = ((close - rolling_low) / (rolling_high - rolling_low + EPS)).clip(0.0, 1.0)

    volume_median = quote_volume.where(quote_volume >= 0).rolling(VOLUME_WINDOW, min_periods=VOLUME_WINDOW).median()
    volume_shock = ((quote_volume / (volume_median + EPS)).clip(1.0, 5.0) - 1.0) / 4.0
    volume_shock = volume_shock.where(quote_volume > 0)

    buy_ratio = (taker_buy_quote_volume / (quote_volume + EPS)).where(quote_volume > 0).clip(0.0, 1.0)
    buy_pressure = (2.0 * buy_ratio - 1.0).clip(lower=0.0)

    upper_rejection = ((high - close) / (high - low + EPS)).clip(0.0, 1.0)
    return_scale = returns_1m.abs().rolling(RESPONSE_WINDOW, min_periods=RESPONSE_WINDOW).mean()
    upside_stall = (1.0 - returns_1m / (return_scale + EPS)).clip(0.0, 1.0)
    price_weakness = 0.5 * upper_rejection + 0.5 * upside_stall

    event_score = -(high_score * volume_shock * buy_pressure * price_weakness)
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
