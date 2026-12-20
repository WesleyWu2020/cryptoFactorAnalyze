import numpy as np
import pandas as pd


TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_005",
    "author": "claude",
    "level": "minutes",
    "tag": "volume_weighted_reversal",
    "category": "reversal",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 4320,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """成交量加权反转因子

    逻辑: 放量上涨后更容易回调, 放量下跌后更容易反弹
    - 计算 8h 收益率
    - 用成交量相对强度作为权重放大信号
    - 取负 → 反转方向
    - 慢速 EWM (span=1440, ~1天) 平滑降低换手
    """
    close = data_ctx["close"]
    volume = data_ctx["volume"]

    # 8h 收益率
    ret = close.pct_change(480, fill_method=None)

    # 成交量相对强度
    vol_fast = volume.rolling(480, min_periods=120).mean()
    vol_slow = volume.rolling(4320, min_periods=1440).mean()
    vol_strength = vol_fast / (vol_slow + 1e-12)

    # 放量涨 → 大负值(做空), 放量跌 → 大正值(做多)
    raw = -ret * vol_strength
    raw = raw.replace([float("inf"), float("-inf")], np.nan)

    return raw.ewm(span=1440, min_periods=480).mean()
