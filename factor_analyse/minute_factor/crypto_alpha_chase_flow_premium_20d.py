"""crypto_alpha_chase_flow_premium_20d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_chase_flow_premium_20d.py（原 1 分钟线版本；
      原 ITER_NOTE 记录其与库内 GP 因子 prod_corr=0.8355 判 REDUNDANCY_REJECT，
      仅作口径复刻，不做参数调整）。
公式: chase_ratio(日) = sum(taker_buy_quote_volume | bar_ret>0) / (sum(taker_buy_quote_volume)+eps)，
      chase20 = rolling_mean(chase_ratio, 20d)，factor = -(rank_pct(chase20) - 0.5)。
可得性: 日 D 指标用日 D 全天 5m bar 聚合，输出日期为 D；框架 D+1 开盘执行，
      无未来函数。原版末尾的 shift(1) 是分钟级回测的可用性写法，由框架执行
      延迟天然覆盖，故去除。
字段映射: taker_buy_quote_volume/close 直接使用本地 5m klines 同名字段；
      原版 returns_1m 字段本地不存在，按批注改为本地 close.pct_change() 的
      5m bar 收益（上涨 bar 判定粒度由 1m 变为 5m，为已知口径差异）；
      原环境变量 FACTOR_CHUNK_SIZE(默认 8) 固化进 params。
warmup: 原 (20+10)*1440min = 30 自然日 -> ceil(30)+2 = 32 天；最长依赖链为
      20d 日频滚动，32 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_chase_flow_premium_20d",
    "author": "wesleywu",
    "level": "daily",
    "category": "orderflow",
    "description": "20d mean of up-bar taker-buy quote-volume share (chase-flow "
                   "structure), negative cross-sectional rank premium, from 5m bars",
}

SETTING = {
    "data_needed": ["taker_buy_quote_volume", "close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 32,
    "preprocessing": "none",
    "params": {
        "chase_days": 20,
        "chunk_size": 8,
        "eps": 1e-12,
    },
    "factor_direction": 1,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    taker = data_ctx["taker_buy_quote_volume"].astype("float64")
    close = data_ctx["close"].astype("float64")
    bar_ret = close.pct_change()
    day = close.index.normalize()

    chase_parts, taker_parts = [], []
    for cols in _chunk_columns(list(close.columns), p["chunk_size"]):
        taker_c = taker.loc[:, cols].clip(lower=0)
        chase_parts.append(
            taker_c.where(bar_ret.loc[:, cols] > 0, 0.0).groupby(day).sum()
        )
        taker_parts.append(taker_c.groupby(day).sum())

    chase_daily = pd.concat(chase_parts, axis=1)[close.columns]
    taker_daily = pd.concat(taker_parts, axis=1)[close.columns]

    chase_ratio = chase_daily / (taker_daily + p["eps"])
    chase20 = chase_ratio.rolling(p["chase_days"], min_periods=p["chase_days"]).mean()
    factor_daily = -(chase20.rank(axis=1, pct=True) - 0.5)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
