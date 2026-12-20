"""crypto_alpha_flow_resid_mkt_intraday — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_flow_resid_mkt_intraday.py（原 1 分钟线版本）。
公式: 市场 bar 收益 = close pct_change 的截面等权均值，日内累计得 market_cum_return
      （每 UTC 日重置）；每币每 UTC 日以当日 quote_volume ~ market_cum_return 做
      OLS，取残差 std / 当日均 quote_volume（量纲归一）。裸算子，无平滑。
可得性: 日 D 指标用日 D 全天 5m bar（原版落当日 23:59 decision bar），输出日期 = 日
      D，框架 D+1 开盘执行，无未来函数。原版逐分钟广播写法在日频口径下即每日一值。
字段映射: turnover/dollar_volume -> quote_volume（原库 turnover 即 USDT 成交额）；
      close 直接使用本地 5m 同名字段；市场收益由 close 截面自给（axis=1）。
与原版的差异:
  - MIN_MINUTES=240（原分钟阈值）按时间等价换算为 48 根 5m bar（240/5）。
  - 计算精度 float64（原版落地 float32），数值差异在 1e-7 量级。
  - warmup_bars: 原 2880 分钟 = 2 天 -> ceil(2880/1440)+2 = 4 个自然日；算子只需
    1 个完整日 + pct_change 预热，4 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_flow_resid_mkt_intraday",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "daily residual std of intraday quote_volume regressed on "
                   "market cumulative return, normalized by mean quote_volume, "
                   "from 5m bars",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 4,
    "preprocessing": "none",
    "params": {"min_minutes": 240},
    "factor_direction": 1,
}


def _day_bounds(index: pd.DatetimeIndex) -> list[tuple[int, int]]:
    day_id = index.normalize().values.astype("datetime64[D]")
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(index)]])
    return list(zip(starts.tolist(), ends.tolist()))


def _daily_resid_mkt(dv: np.ndarray, mkt_cum: np.ndarray,
                     day_bounds: list[tuple[int, int]],
                     min_bars: int) -> dict[int, np.ndarray]:
    """逐日块计算 quote_volume ~ market_cum_return 的残差 std / 均 quote_volume。"""
    out: dict[int, np.ndarray] = {}
    for i, (s, e) in enumerate(day_bounds):
        Y = dv[s:e].astype(np.float64)                 # (n_bars, n_sym) 资金流
        x = mkt_cum[s:e].astype(np.float64)            # (n_bars,) 市场累计收益（全日共享）
        valid_y = np.isfinite(Y) & (Y > 0)
        valid_x = np.isfinite(x)
        n = valid_y.sum(axis=0).astype(np.float64)

        if valid_x.sum() < min_bars:
            continue  # 整个市场序列都不可用，当日全 NaN

        x_c = np.where(valid_x, x, 0.0)
        n_x = valid_x.sum()
        xm = x_c.sum() / n_x
        sxx = (x_c * x_c).sum() - n_x * xm * xm
        if sxx <= 1e-18:
            continue  # 市场当天无波动，回归无意义

        # 联合有效掩码：symbol bar 有效且市场 bar 有效
        joint = valid_y & valid_x[:, None]
        nj = joint.sum(axis=0).astype(np.float64)
        Xj = np.where(joint, x[:, None], 0.0)
        Yj = np.where(joint, Y, 0.0)
        with np.errstate(all="ignore"):
            xmj = Xj.sum(axis=0) / nj
            ymj = Yj.sum(axis=0) / nj
            sxxj = (Xj * Xj).sum(axis=0) - nj * xmj * xmj
            syyj = (Yj * Yj).sum(axis=0) - nj * ymj * ymj
            sxyj = (Xj * Yj).sum(axis=0) - nj * xmj * ymj
            sxxj = np.maximum(sxxj, 1e-18)
            resid_var = (syyj - sxyj * sxyj / sxxj) / np.maximum(nj, 1.0)
            resid_std = np.sqrt(np.clip(resid_var, 0.0, None))
            val = resid_std / np.where(ymj > 0, ymj, np.nan)

        val[~np.isfinite(val)] = np.nan
        val[(nj < min_bars) | (n < min_bars)] = np.nan
        out[i] = val
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    min_bars = p["min_minutes"] // 5
    close = data_ctx["close"].astype("float64")
    dv = data_ctx["quote_volume"].astype("float64")

    # 市场 bar 收益：截面等权均值（自给），日内累计（每日重置）
    ret = close.pct_change(fill_method=None)
    mkt_ret = ret.mean(axis=1, skipna=True)

    idx = close.index
    day_bounds = _day_bounds(idx)

    mkt_cum = np.zeros(len(idx), dtype=np.float64)
    mkt_vals = mkt_ret.values.astype(np.float64)
    for s, e in day_bounds:
        seg = mkt_vals[s:e]
        seg = np.where(np.isfinite(seg), seg, 0.0)
        mkt_cum[s:e] = np.cumsum(seg)

    daily_vals = _daily_resid_mkt(dv.values, mkt_cum, day_bounds, min_bars)

    days = pd.DatetimeIndex(idx.normalize().unique(), name="date")
    factor = pd.DataFrame(np.nan, index=days, columns=close.columns, dtype="float64")
    for i, vals in daily_vals.items():
        factor.iloc[i] = vals
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
