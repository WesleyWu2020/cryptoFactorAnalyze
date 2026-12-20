"""crypto_alpha_avg_trade_size — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_avg_trade_size.py（原 1 分钟线版本，
      WINDOW_DAYS=10 为原版最终口径；原 ITER_NOTE 记录其与既有 GP 库因子
      相关性过高被判 REDUNDANCY_REJECT，仅作口径复刻，不做参数调整）。
公式: 15 分钟 bin 内 avg_trade_size = sum(quote_volume) / sum(trade_count)，
      取 log 后按日求均值，再取负做 10 日滚动均值。
可得性: 15min bin 用 origin="epoch" 对齐，5m 重采样与 1m 重采样落在同一
      bin 网格；日 D 指标用日 D 全天数据，框架 D+1 开盘执行，无未来函数。
      原版 shift(1) 的分钟级可用性写法由框架执行延迟天然覆盖，故去除。
字段映射: quote_volume/trade_count 直接使用本地 5m klines 同名字段。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_avg_trade_size",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "negative 10d mean of daily mean log average trade size "
                   "(15m bins), retail-activity proxy, from 5m bars",
}

SETTING = {
    "data_needed": ["quote_volume", "trade_count"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 13,
    "preprocessing": "none",
    "params": {"window_days": 10, "signal_freq": "15min", "eps": 1e-12},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    qv = data_ctx["quote_volume"].astype("float64").clip(lower=0)
    tc = data_ctx["trade_count"].astype("float64").clip(lower=0)

    qv_bin = qv.resample(p["signal_freq"], origin="epoch", label="left", closed="left").sum()
    tc_bin = tc.resample(p["signal_freq"], origin="epoch", label="left", closed="left").sum()
    avg_size = qv_bin / (tc_bin + p["eps"])
    log_avg = np.log(avg_size.where(avg_size > 0))

    daily_signal = log_avg.groupby(log_avg.index.normalize()).mean()
    factor_daily = (-daily_signal).rolling(p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(qv.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
