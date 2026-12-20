"""crypto_alpha_intraday_path_noise_10d — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_intraday_path_noise_10d.py（原 1 分钟线
      版本；原 SEMANTIC_PLAN/ITER_NOTE 元信息不搬运，仅留本说明）。
公式: lr = log(close).diff()（全网格连续 diff，日首 bar 含隔夜跳空，与原版
      一致）；日路径长 = Σ|lr|，日净位移 = |Σ lr|（按 UTC 日聚合）；
      noise = log1p(路径长 / (净位移 + eps))；10 日滚动均值，输出不取负
      （高=日内反复拉锯，低=单边干净；原输出语义为截面 rank 前原始值）。
可得性: 日 D 指标用日 D 全天 5m 数据，输出日 = 数据日 D；框架 D+1 开盘
      执行，原版 rolling 后 shift(1) 广播是分钟级可用性写法，日频框架下去除。
字段映射: close 直接使用本地 5m klines 同名字段；FACTOR_CHUNK_SIZE 环境
      变量移除（整表向量化）；tradable_mask 依规则删除。
已知差异: 路径统计基于 5m 收益（每日 ~288 个）而非 1m（~1440 个）；float64
      替代 float32。
warmup: 原 (10+2)*1440 分钟 = 12 自然日 → ceil(12)+2 = 14 天。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_intraday_path_noise_10d",
    "author": "wesleywu",
    "level": "daily",
    "category": "path",
    "description": "10d mean of log1p(daily path length / |daily net move|) "
                   "from 5m log returns, intraday choppiness proxy",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 14,
    "preprocessing": "none",
    "params": {"roll_days": 10, "eps": 1e-12},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")

    logret = np.log(close).diff()
    day = close.index.normalize()

    path_len = logret.abs().groupby(day).sum()
    net_move = logret.groupby(day).sum().abs()
    noise_ratio = np.log1p(path_len / (net_move + p["eps"]))

    factor_daily = noise_ratio.rolling(
        p["roll_days"], min_periods=p["roll_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
