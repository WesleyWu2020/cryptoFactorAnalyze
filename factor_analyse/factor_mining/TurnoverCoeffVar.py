"""CV of Binance daily quote turnover divided by observed daily market cap.

Requires ``data/market_cap_usd_daily.parquet`` or ``.csv`` with ``date``,
``instrument``, and ``market_cap_usd``. The market-cap observation for date t
must be available by the end of UTC day t. No rank or index-weight substitute
is used when the amount is unavailable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "volume",
    "hypothesis": "相对于币市值的交易活跃度稳定，可能反映较持续的交易参与；换手率阵发可能反映事件驱动交易。",
    "change": "每日 T=Binance USDT 永续 quote_volume/逐币逐日 USD 市值，再计算20日样本标准差/20日均值。",
    "expected": "低换手率CV做多，高换手率CV做空；市值观测缺失时保留缺失。",
    "reproduction_scope": "公式与方向由用户给定；20日为固定示例窗口，原附录8个窗口和入选名单未知。",
    "data_requirement": "data/market_cap_usd_daily.parquet 或 .csv；date/instrument/market_cap_usd，日期t的市值需在t日收盘前可得。",
    "status": "DATA_BLOCKED until genuine daily market-cap amounts are supplied",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "volume_instability", "statement": "Binance成交额/逐币市值的20日相对离散度"},
    "context": None,
    "qualities": [],
    "direction": {"id": "premium", "statement": "低换手率CV多、高CV空"},
    "output": {"id": "rank", "statement": "每日每币一个换手率CV分数"},
    "semantic_key": "volume_instability|-|-|premium|rank",
    "mechanism": "相对于流通价值的交易活跃度若持续平稳，可能代表稳定参与；阵发性换手率可能对应事件关注或短期拥挤。",
    "fields": ["quote_volume", "market_cap_usd"],
    "expected_horizon": "3d",
    "search_mode": "replication",
    "invalidation": "只在真实逐币逐日市值可得且口径验证后，才能评价该固定20日代理。",
    "MECHANISM_CARD": {
        "mechanism_id": "cap_normalized_trading_stability",
        "proxy_id": "quote_volume_over_market_cap_cv_20d",
        "actors_and_constraint": "不同市值币的交易者相对币规模提供持续或阵发成交。",
        "payoff_channel": "稳定换手可能改善成交预期，阵发换手可能包含短期注意力需求。",
        "state_and_timing": "使用t及此前19个UTC日的成交额和当日可得市值，t日收盘后产生信号。",
        "observable_mapping": "quote_volume为Binance USDT永续成交额，market_cap_usd为逐币USD市值；USDT/USD近似计价差异需单独披露。",
        "competing_explanation": "高换手可能体现知情资金或基本面变化，并非纯投机。",
        "novel_prediction": "固定20日换手率CV与后续3日相对收益负相关。",
        "minimal_test": "先验证市值文件覆盖与日期可得性，再固定20日、3日调仓、10组运行IS及用户指定全段。",
        "source_and_transfer": "公式由用户提供；原始8窗口值及最终入选集合未提供。",
    },
}

TYPE = "regular"
META = {
    "factor_name": "TurnoverCoeffVar",
    "author": "local",
    "level": "daily",
    "category": "volume",
    "description": "20-day CV of Binance quote volume / daily coin market cap; prefer lower CV",
}
SETTING = {
    "data_needed": ["quote_volume", "market_cap_usd"],
    "universe": "historical_top50",
    "warmup_bars": 20,
    "preprocessing": "none",
    "params": {"window": 20, "std_ddof": 1},
    "factor_direction": -1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return std_w(T) / mean_w(T), T = quote_volume / market_cap_usd."""

    window = SETTING["params"]["window"]
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer >= 2")
    amount = data_ctx["quote_volume"].astype("float64")
    cap = data_ctx["market_cap_usd"].astype("float64")
    observed = np.isfinite(amount) & np.isfinite(cap) & (amount > 0) & (cap > 0)
    turnover = (amount / cap).where(observed)
    trailing = turnover.rolling(window=window, min_periods=window)
    mean = trailing.mean()
    std = trailing.std(ddof=SETTING["params"]["std_ddof"])
    return (std / mean.where(mean > 0)).replace([np.inf, -np.inf], np.nan)
