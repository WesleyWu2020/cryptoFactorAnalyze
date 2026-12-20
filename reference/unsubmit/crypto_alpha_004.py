import numpy as np
import pandas as pd


TYPE = "regular"

META = {
    "factor_name":"crypto_alpha_004",
    "author":"cursor",
    "level":"minutes",
    "tag":"crypto_demo",
    "category":"trend",
}

SETTING = {
    "data_needed":["close","volume"],
    "universe":"tradable_mask",
    "pasteurization":True,
    "warmup_bars":10080,
}


def calc_factor(data_ctx:dict[str,pd.DataFrame])->pd.DataFrame:
    close = data_ctx["close"]
    volume = data_ctx["volume"]

    ret_1440 = close.pct_change(1440,fill_method=None)
    ret_4320 = close.pct_change(4320,fill_method=None)
    vol_1440 = close.pct_change(fill_method=None).rolling(1440,min_periods=240).std()
    vol_support = volume.ewm(span=1440,min_periods=240).mean() / volume.ewm(span=10080,min_periods=1440).mean()

    raw = (0.5 * ret_1440 + ret_4320) / (vol_1440 * np.sqrt(1440) + 1e-6)
    raw = raw * vol_support
    raw = raw.replace([float("inf"),float("-inf")],np.nan)
    return raw.ewm(span=1440,min_periods=240).mean()
