"""crypto_alpha_realized_kurtosis — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_realized_kurtosis.py（原 1 分钟线版本）。
公式: 日内 5m 对数收益（groupby(UTC 日).diff()，不含隔夜跳空）的日度峰度
      （pandas Fisher 峰度，样本调整），20 日滚动均值；原版无取负，保持原号。
可得性: 日 D 峰度用日 D 全天 5m 数据，输出日 = 数据日 D；框架 D+1 开盘执行，
      原版 rolling 后的 shift(1) 是分钟级回测的可用性写法，日频框架下去除。
字段映射: close 直接使用本地 5m klines 同名字段；tradable_mask 依规则删除
      （引擎后置掩码）。
已知差异: 峰度基于 5m 收益（每日 ~288 个样本）而非 1m（~1440 个），分块计算
      改为整表向量化（groupby.kurt 与原版逐组 x.kurt() 同为 pandas 峰度口径）；
      float64 替代 float32。
warmup: 原 (20+1)*1440 分钟 = 21 自然日 → ceil(21)+2 = 23 天。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_realized_kurtosis",
    "author": "wesleywu",
    "level": "daily",
    "category": "volatility",
    "description": "20d mean of daily kurtosis (Fisher) of intraday log returns, "
                   "from 5m bars",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {"window_days": 20},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")

    signal_close = close.where(close > 0)
    day_index = signal_close.index.normalize()
    intraday_return = np.log(signal_close).groupby(day_index).diff()

    daily_kurt = intraday_return.groupby(day_index).kurt()
    factor_daily = daily_kurt.rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
