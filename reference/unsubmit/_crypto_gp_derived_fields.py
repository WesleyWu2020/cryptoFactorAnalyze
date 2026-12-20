from typing import Dict, MutableMapping, Optional

import numpy as np
import pandas as pd


def add_derived_fields(
    data_ctx: Dict[str, pd.DataFrame],
    *,
    columns: Optional[pd.Index] = None,
    include_typical_price: bool = True,
    cache: Optional[MutableMapping[str, pd.DataFrame]] = None,
) -> Dict[str, pd.DataFrame]:
    """Derive only the requested minute columns and cache daily rank state."""
    close = data_ctx["close"]
    selected = close.columns if columns is None else pd.Index(columns)
    ctx = {
        name: value.loc[:, selected] if isinstance(value, pd.DataFrame) else value
        for name, value in data_ctx.items()
    }
    if include_typical_price and "typical_price" not in ctx and "high" in ctx and "low" in ctx:
        ctx["typical_price"] = (ctx["high"] + ctx["low"] + ctx["close"]) / 3.0
    if "dollar_volume_rank" not in ctx:
        cache = {} if cache is None else cache
        daily_rank = cache.get("daily_dollar_volume_rank")
        if daily_rank is None:
            if "turnover" in data_ctx:
                daily_dollar = data_ctx["turnover"].groupby(data_ctx["turnover"].index.normalize()).sum(min_count=1)
            else:
                daily_dollar = (close * data_ctx["volume"]).groupby(close.index.normalize()).sum(min_count=1)
            lookback = daily_dollar.shift(1).rolling(30, min_periods=1).mean()
            daily_rank = np.log1p(lookback.where(lookback > 0.0)).rank(axis=1, pct=True, method="average")
            cache["daily_dollar_volume_rank"] = daily_rank
        minute_rank = daily_rank.reindex(ctx["close"].index.normalize(), method="ffill")
        minute_rank.index = ctx["close"].index
        ctx["dollar_volume_rank"] = minute_rank.loc[:, selected]
        daily_rank_for_mask = daily_rank.copy()
        daily_rank_for_mask.index = pd.DatetimeIndex(pd.to_datetime(daily_rank_for_mask.index, utc=True, errors="raise")).tz_convert(None)
        ctx["_daily_dollar_volume_rank"] = daily_rank_for_mask
    return ctx
