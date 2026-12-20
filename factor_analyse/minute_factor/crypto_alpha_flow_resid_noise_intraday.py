"""crypto_alpha_flow_resid_noise_intraday — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_flow_resid_noise_intraday.py（原 1 分钟线版本，
      最终口径 = iter2：日频残差噪声 + ewm(halflife=10) 平滑 + 负号输出）。
公式: 每币每 UTC 日以当日 quote_volume ~ close（水平值）做 OLS，取残差 std /
      当日均 quote_volume（量纲归一）得日频噪声；再对日频序列做
      ewm(halflife=10, min_periods=10) 平滑，最终输出取负（做多低噪声安静币）。
可得性: 日 D 指标用日 D 全天 5m bar（原版落当日 23:59 decision bar），ewm 只用
      <= 日 D 的日频值，输出日期 = 日 D，框架 D+1 开盘执行，无未来函数。
字段映射: turnover/dollar_volume -> quote_volume（原库 turnover 即 USDT 成交额）；
      close 直接使用本地 5m 同名字段。
与原版的差异:
  - MIN_MINUTES=120（原分钟阈值）按时间等价换算为 24 根 5m bar（120/5）。
  - 计算精度 float64（原版落地 float32），数值差异在 1e-7 量级。
  - warmup_bars: 原 30240 分钟 = 21 天 -> ceil(30240/1440)+2 = 23 个自然日；
    最长链 = ewm min_periods 10 个日频值 + 当日 1 天，23 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_flow_resid_noise_intraday",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "negative 10d-halflife ewm of daily residual std of intraday "
                   "quote_volume regressed on close, normalized by mean "
                   "quote_volume, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {"min_minutes": 120, "smooth_halflife": 10},
    "factor_direction": 1,
}


def _day_bounds(index: pd.DatetimeIndex) -> list[tuple[int, int]]:
    day_id = index.normalize().values.astype("datetime64[D]")
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(index)]])
    return list(zip(starts.tolist(), ends.tolist()))


def _daily_resid_noise(close_vals: np.ndarray, dv_vals: np.ndarray,
                       day_bounds: list[tuple[int, int]],
                       min_bars: int) -> np.ndarray:
    """逐日块计算 quote_volume ~ close 的残差 std / 均 quote_volume。"""
    n_days = len(day_bounds)
    out = np.full((n_days, close_vals.shape[1]), np.nan, dtype=np.float64)
    for i, (s, e) in enumerate(day_bounds):
        X = close_vals[s:e].astype(np.float64)
        Y = dv_vals[s:e].astype(np.float64)
        valid = np.isfinite(X) & np.isfinite(Y) & (X > 0) & (Y > 0)
        n = valid.sum(axis=0).astype(np.float64)

        Xc = np.where(valid, X, 0.0)
        Yc = np.where(valid, Y, 0.0)
        with np.errstate(all="ignore"):
            xm = Xc.sum(axis=0) / n
            ym = Yc.sum(axis=0) / n
            sxx = (Xc * Xc).sum(axis=0) - n * xm * xm
            syy = (Yc * Yc).sum(axis=0) - n * ym * ym
            sxy = (Xc * Yc).sum(axis=0) - n * xm * ym
            sxx = np.maximum(sxx, 1e-12)
            resid_var = (syy - sxy * sxy / sxx) / np.maximum(n, 1.0)
            resid_std = np.sqrt(np.clip(resid_var, 0.0, None))
            val = resid_std / np.where(ym > 0, ym, np.nan)

        val[~np.isfinite(val)] = np.nan
        val[n < min_bars] = np.nan
        out[i] = val
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    min_bars = p["min_minutes"] // 5
    close = data_ctx["close"].astype("float64")
    dv = data_ctx["quote_volume"].astype("float64")

    idx = close.index
    day_bounds = _day_bounds(idx)
    daily_mat = _daily_resid_noise(close.values, dv.values, day_bounds, min_bars)

    days = pd.DatetimeIndex(idx.normalize().unique(), name="date")
    daily = pd.DataFrame(daily_mat, index=days, columns=close.columns)
    smoothed = daily.ewm(halflife=p["smooth_halflife"],
                         min_periods=p["smooth_halflife"]).mean()

    # iter2 sign flip：做多低噪声安静币，做空高噪声投机币
    factor = (-smoothed).reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
