"""crypto_alpha_volspike_breadth_regime_20d_tail — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_volspike_breadth_regime_20d_tail.py
      （原 1 分钟线版本，母体 volspike_breadth_regime_20d 的 M4 尾部稀疏化
      变体；原 SEMANTIC_PLAN/ITER_NOTE 不搬运）。
公式: 与母体一致——日 RV = sqrt(Σ 日内 5m 对数收益²)（剔隔夜跳空）；
      spike = clip(log(RV / 20d 中位数 + eps), -2, 2)；base = sign(ret)*spike；
      breadth_mult 顺市场广度放大/逆向压零；市场 RV 状态 60d 滚动 30% 分位
      软门；单点差异：log spike < 0.5（RV < 1.65× 20d 中位）的币 score 置 0
      不交易，触发币保留原分数；截面 rank(pct)*2-1 + ewm(span=5, adjust=False)。
可得性: 全部日度量用日 D 全天数据，输出日 = 数据日 D；框架 D+1 开盘执行，
      原版 ewm 后 shift(1) 广播是分钟级可用性写法，日频框架下去除。
字段映射: close 直接使用本地 5m klines 同名字段；FACTOR_CHUNK_SIZE 环境
      变量移除；tradable_mask 依规则删除。
已知差异: RV 基于 5m 收益（每日 ~287 个）而非 1m（~1439 个）；float64
      替代 float32。
warmup: 原 (20+60+10)*1440 分钟 = 90 自然日 → ceil(90)+2 = 92 天。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_volspike_breadth_regime_20d_tail",
    "author": "wesleywu",
    "level": "daily",
    "category": "vol",
    "description": "tail-triggered (log spike >= 0.5) RV spike continuation, "
                   "breadth-confirmed and vol-regime soft-gated, "
                   "rank-centered [-1,1] with ewm(5), from 5m bars",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 92,
    "preprocessing": "none",
    "params": {
        "rv_slow_days": 20,
        "regime_days": 20,
        "regime_qwindow": 60,
        "regime_q": 0.30,
        "tail_th": 0.5,
        "smooth_span": 5,
        "eps": 1e-12,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    day = close.index.normalize()
    eps = p["eps"]

    close_daily = close.groupby(day).last()
    logret = np.log(close).groupby(day).diff()  # 日首 bar 为 NaN，剔隔夜跳空
    rv_daily = np.sqrt((logret ** 2).groupby(day).sum())

    ret_d = close_daily.pct_change(fill_method=None)

    rv_slow = rv_daily.rolling(p["rv_slow_days"], min_periods=p["rv_slow_days"]).median()
    spike = np.log(rv_daily / (rv_slow + eps) + eps).clip(-2.0, 2.0)

    base = np.sign(ret_d) * spike

    up_frac = (ret_d > 0).mean(axis=1)
    market_dir = np.sign(up_frac - 0.5)
    breadth_str = (up_frac - 0.5).abs() * 2.0
    breadth_mult = 1.0 + np.sign(ret_d).mul(market_dir, axis=0).mul(breadth_str, axis=0)
    score = base * breadth_mult

    market_rv = rv_daily.median(axis=1)
    regime_ratio = market_rv / (
        market_rv.rolling(p["regime_days"], min_periods=p["regime_days"]).median() + eps)
    regime_th = regime_ratio.rolling(
        p["regime_qwindow"], min_periods=p["regime_qwindow"]).quantile(p["regime_q"])
    score = score.where(regime_ratio >= regime_th)

    # 尾部稀疏化：非尾部事件币置 0 不交易
    score = score.where(spike >= p["tail_th"], 0.0)

    factor_daily = score.rank(axis=1, pct=True) * 2.0 - 1.0
    factor_daily = factor_daily.ewm(span=p["smooth_span"], adjust=False).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
