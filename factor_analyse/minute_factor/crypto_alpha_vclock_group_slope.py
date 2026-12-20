"""crypto_alpha_vclock_group_slope — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_vclock_group_slope.py（原 1 分钟线版本，
      最终口径 = iter2：日频 vclock 斜率 + ewm(halflife=10) 平滑，保持原号输出
      ——iter1 IS 证据把 direction 更正为 continuation，signed slope 不取负）。
公式: 每币每 UTC 日按累计 quote_volume 把日内时间轴等分为 12 格（量能时钟），
      取各格平均 signed bar 收益对格序（0..11）的 OLS 斜率；任一格为空或当日
      有效 bar 不足则 NaN；再对日频序列做 ewm(halflife=10, min_periods=10)。
可得性: 日 D 指标用日 D 全天 5m bar（原版落当日 23:59 decision bar），ewm 只用
      <= 日 D 的日频值，输出日期 = 日 D，框架 D+1 开盘执行，无未来函数。bar 收益
      为全序列 pct_change，跨日边界首根 bar 用前一日收盘，数据 <= t。
字段映射: turnover/dollar_volume -> quote_volume（原库 turnover 即 USDT 成交额）；
      close 直接使用本地 5m 同名字段。
与原版的差异:
  - MIN_MINUTES=360（原分钟阈值）按时间等价换算为 72 根 5m bar（360/5）；12 格
    量能时钟的分箱按 bar 内累计 quote_volume 占比，与 1m 口径同公式。
  - 计算精度 float64（原版落地 float32），数值差异在 1e-7 量级。
  - warmup_bars: 原 30240 分钟 = 21 天 -> ceil(30240/1440)+2 = 23 个自然日；
    最长链 = ewm min_periods 10 个日频值 + 当日 1 天，23 天充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_vclock_group_slope",
    "author": "wesleywu",
    "level": "daily",
    "category": "reversal",
    "description": "slope of per-bin mean signed returns over 12 volume-clock "
                   "bins (cumulative quote_volume quantiles), 10d-halflife "
                   "ewm-smoothed, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 23,
    "preprocessing": "none",
    "params": {"n_bins": 12, "min_minutes": 360, "smooth_halflife": 10},
    "factor_direction": 1,
}


def _day_bounds(index: pd.DatetimeIndex) -> list[tuple[int, int]]:
    day_id = index.normalize().values.astype("datetime64[D]")
    change = np.where(day_id[1:] != day_id[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(index)]])
    return list(zip(starts.tolist(), ends.tolist()))


def _daily_vclock_slope(ret: np.ndarray, dv: np.ndarray,
                        day_bounds: list[tuple[int, int]],
                        n_bins: int, min_bars: int) -> np.ndarray:
    """逐日块：按累计 quote_volume 等分 n_bins 格，格均收益对格序的斜率。"""
    g_idx = np.arange(n_bins, dtype=np.float64)
    mx = g_idx.mean()
    w = (g_idx - mx) / ((g_idx - mx) ** 2).sum()   # 斜率权重，常数向量

    n_days = len(day_bounds)
    out = np.full((n_days, dv.shape[1]), np.nan, dtype=np.float64)
    for i, (s, e) in enumerate(day_bounds):
        X = dv[s:e].astype(np.float64)       # quote_volume（时钟通道）
        Y = ret[s:e].astype(np.float64)      # bar 收益（signed）
        valid = np.isfinite(X) & np.isfinite(Y) & (X > 0)
        n = valid.sum(axis=0).astype(np.float64)

        Xc = np.where(valid, X, 0.0)
        cum = np.cumsum(Xc, axis=0)
        total = cum[-1]
        with np.errstate(all="ignore"):
            frac = cum / np.where(total > 0, total, np.nan)
            bin_idx = np.floor(frac * n_bins).astype(np.int64)
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
        bin_idx = np.where(valid, bin_idx, -1)

        # 各格收益和与计数：(n_bins, n_symbols)
        bin_sum = np.zeros((n_bins, X.shape[1]), dtype=np.float64)
        bin_cnt = np.zeros((n_bins, X.shape[1]), dtype=np.float64)
        Yc = np.where(valid, Y, 0.0)
        for g in range(n_bins):
            m = bin_idx == g
            bin_sum[g] = np.where(m, Yc, 0.0).sum(axis=0)
            bin_cnt[g] = m.sum(axis=0)

        with np.errstate(all="ignore"):
            bin_mean = bin_sum / np.where(bin_cnt > 0, bin_cnt, np.nan)
            slope = np.nansum(w[:, None] * bin_mean, axis=0)

        # 任一格为空（时钟坍缩）或有效 bar 不足 -> NaN
        bad = (bin_cnt == 0).any(axis=0) | (n < min_bars) | ~(total > 0)
        slope[bad] = np.nan
        slope[~np.isfinite(slope)] = np.nan
        out[i] = slope
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    min_bars = p["min_minutes"] // 5
    close = data_ctx["close"].astype("float64")
    dv = data_ctx["quote_volume"].astype("float64")

    # bar 收益（全序列 pct_change，跨日边界首根 bar 用前一日收盘，数据 <= t）
    ret = close.pct_change(fill_method=None)

    idx = close.index
    day_bounds = _day_bounds(idx)
    daily_mat = _daily_vclock_slope(
        ret.values, dv.values, day_bounds, p["n_bins"], min_bars)

    days = pd.DatetimeIndex(idx.normalize().unique(), name="date")
    daily = pd.DataFrame(daily_mat, index=days, columns=close.columns)
    smoothed = daily.ewm(halflife=p["smooth_halflife"],
                         min_periods=p["smooth_halflife"]).mean()

    # continuation 口径：保持原号输出（iter1 IS RankIC +0.0185 证伪 reversal）
    factor = smoothed.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
