"""crypto_alpha_vol_volume_elasticity_intraday — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_vol_volume_elasticity_intraday.py
      （原 1 分钟线版本）。
公式: 每币每 UTC 日以当日 |ret|（close pct_change 绝对值）对当日 quote_volume
      做 OLS，斜率 × 当日均 quote_volume（量纲归一 = 平均成交额 bar 对应的预期
      |ret|）。裸算子，无平滑。
可得性: 日 D 指标用日 D 全天 5m bar（原版落当日 23:59 decision bar），输出日期 =
      日 D，框架 D+1 开盘执行，无未来函数。bar 收益为全序列 pct_change，跨日边界
      首根 bar 用前一日收盘，数据 <= t。
字段映射: turnover/dollar_volume -> quote_volume（原库 turnover 即 USDT 成交额）；
      close 直接使用本地 5m 同名字段。
与原版的差异:
  - MIN_MINUTES=120（原分钟阈值）按时间等价换算为 24 根 5m bar（120/5）。
  - 计算精度 float64（原版落地 float32），数值差异在 1e-7 量级。
  - warmup_bars: 原 2880 分钟 = 2 天 -> ceil(2880/1440)+2 = 4 个自然日；算子只需
    1 个完整日 + pct_change 预热，4 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_vol_volume_elasticity_intraday",
    "author": "wesleywu",
    "level": "daily",
    "category": "price_volume",
    "description": "daily OLS slope of |ret| on quote_volume times mean "
                   "quote_volume (volatility-per-volume elasticity), from 5m bars",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 4,
    "preprocessing": "none",
    "params": {"min_minutes": 120},
    "factor_direction": 1,
}


def _day_bounds(index: pd.DatetimeIndex) -> list[tuple[int, int]]:
    day_id = index.normalize().values.astype("datetime64[D]")
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(index)]])
    return list(zip(starts.tolist(), ends.tolist()))


def _daily_elasticity(ret_abs: np.ndarray, dv: np.ndarray,
                      day_bounds: list[tuple[int, int]],
                      min_bars: int) -> np.ndarray:
    """逐日块计算 slope(|ret|, quote_volume) * mean(quote_volume)。"""
    n_days = len(day_bounds)
    out = np.full((n_days, dv.shape[1]), np.nan, dtype=np.float64)
    for i, (s, e) in enumerate(day_bounds):
        X = dv[s:e].astype(np.float64)        # quote_volume（自变量）
        Y = ret_abs[s:e].astype(np.float64)   # |ret|（因变量）
        valid = np.isfinite(X) & np.isfinite(Y) & (X > 0) & (Y >= 0)
        n = valid.sum(axis=0).astype(np.float64)

        Xc = np.where(valid, X, 0.0)
        Yc = np.where(valid, Y, 0.0)
        with np.errstate(all="ignore"):
            xm = Xc.sum(axis=0) / n
            ym = Yc.sum(axis=0) / n
            sxx = (Xc * Xc).sum(axis=0) - n * xm * xm
            sxy = (Xc * Yc).sum(axis=0) - n * xm * ym
            slope = sxy / np.maximum(sxx, 1e-12)
            val = slope * np.where(xm > 0, xm, np.nan)  # 量纲化

        val[~np.isfinite(val)] = np.nan
        val[n < min_bars] = np.nan
        out[i] = val
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    min_bars = p["min_minutes"] // 5
    close = data_ctx["close"].astype("float64")
    dv = data_ctx["quote_volume"].astype("float64")

    # bar 收益（全序列 pct_change，跨日边界首根 bar 用前一日收盘，数据 <= t）
    ret_abs = close.pct_change(fill_method=None).abs()

    idx = close.index
    day_bounds = _day_bounds(idx)
    daily_mat = _daily_elasticity(ret_abs.values, dv.values, day_bounds, min_bars)

    days = pd.DatetimeIndex(idx.normalize().unique(), name="date")
    factor = pd.DataFrame(daily_mat, index=days, columns=close.columns)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
