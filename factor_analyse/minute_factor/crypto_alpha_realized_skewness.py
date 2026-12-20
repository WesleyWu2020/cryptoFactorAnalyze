"""crypto_alpha_realized_skewness — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_realized_skewness.py（原 1 分钟线版本）。
公式: 日内 5m 对数收益（groupby(UTC 日).diff()，不含隔夜跳空）的日度偏度
      （pandas 样本调整偏度），20 日滚动均值，最终取负（原版 return -factor）。
可得性: 日 D 偏度用日 D 全天 5m 数据，输出日 = 数据日 D；框架 D+1 开盘执行，
      原版 rolling 后的 shift(1) 是分钟级回测的可用性写法，日频框架下去除。
字段映射: close 直接使用本地 5m klines 同名字段；原版 FACTOR_CHUNK_SIZE 环境
      变量已无意义（整表向量化），tradable_mask 依规则删除（引擎后置掩码）。
已知差异: 偏度基于 5m 收益（每日 ~288 个样本）而非 1m（~1440 个），分块计算
      改为整表向量化；float64 替代 float32。
warmup: 原 (20+1)*1440 分钟 = 21 自然日 → ceil(21)+2 = 23 天（20 日滚动
      需要 20 个日度偏度值，23 天充足）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_realized_skewness",
    "author": "wesleywu",
    "level": "daily",
    "category": "volatility",
    "description": "negative 20d mean of daily skewness of intraday log returns, "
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

    daily_skew = intraday_return.groupby(day_index).skew()
    factor_daily = daily_skew.rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = (-factor_daily).reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
