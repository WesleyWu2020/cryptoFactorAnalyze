"""crypto_alpha_siphon_effect — 本地 5m 数据版（A 股研报移植，加密口径固化）。

来源: reference/unsubmit/crypto_alpha_siphon_effect.py（原 1 分钟线版本，民生
      证券"虹吸效应"研报复现；原 META.factor_name 为 ms_siphon_effect，按规范
      改为文件名）。
公式: 日内逐 bar 计算成交额加权市场收益 market_ret 与市场热度 market_heat
      （bar 量比 am = volume/前一根 volume，仅保留 ret > market_ret 者加权）；
      每日取热度最高的 10% bar（剔除尾盘 3 根）为"热 bar"，算个股卖出额份额与
      市场份额在热 bar 上的相关系数 siphon，再叠加尾盘 5 根回流 bar 算 combined；
      net = combined 对 siphon 的截面回归残差；最终因子 = -net 的 30 日均值。
可得性: 日 D 指标用日 D（UTC）全天 288 根 bar（日总成交额广播、日内极值选取
      均为日内回看，日度口径下不构成未来函数），输出日 = D；框架 D+1 开盘执行。
      原版最终 shift(SHIFT_DAYS=1) 为分钟级可用性写法，去除。
字段映射: volume / close 同名使用；AMOUNT_KEY 与 SELL_AMOUNT_KEY 固化为
      quote_volume（原默认 dollar_volume → quote_volume，同为美元成交额口径；
      加密数据无主动卖出额字段，沿用原版以总成交额近似卖出流的口径）。
环境变量固化（近似处理，在此说明）: 原版为 A 股口径设计——
      FACTOR_MINUTES_PER_DAY=390、TARGET_TZ=America/New_York、
      USE_SESSION_ONLY=1（09:30–16:00 ET session）。本版固化为加密口径：
      完整 1440 分钟 UTC 日、不做 session 切割与时区转换，即
      MINUTES_PER_DAY=1440 / USE_SESSION_ONLY=0 / TARGET_TZ=UTC 的语义；
      "热 bar 比例 10%"、"剔除尾盘 3 根"、"回流 5 根"等参数直接作用于
      288 根 5m bar 的全天（热 bar 数 = max(round(288*0.10)-1, 1) = 28），
      与原版 390 分钟 session 下的计数口径不同，属必要近似。
warmup: 原 (30+2)*390 分钟，按加密口径折算 (30+2) 自然日 → 32 + 2 = 34；
      公式最长链 = 30 日滚动均值窗口（min_periods=30）。
与原版的已知差异: 除上述 session/时区固化外，截面（市场收益/热度/回归）基于
      ctx 全部列（引擎随后再按宇宙掩码）；不再做 float32 存储转换。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_siphon_effect",
    "author": "replicated_from_minsheng_report",
    "level": "daily",
    "category": "liquidity_flow",
    "description": "siphon effect: negative 30d mean of cross-sectional residual of "
                   "hot-minute sell-share correlation (with close-auction reflow), "
                   "full-UTC-day crypto port, from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 34,
    "preprocessing": "none",
    "params": {
        "window_days": 30,
        "hot_fraction": 0.10,
        "reflow_observations": 1,
        "reflow_bars": 5,
        "exclude_close_bars_for_heat": 3,
        "siphon_sign": -1.0,
    },
    "factor_direction": 1,
}


def _corr_with_vector(mat: pd.DataFrame, vec: pd.Series) -> pd.Series:
    """Column-wise Pearson correlation with a same-index vector."""
    if len(vec) < 2:
        return pd.Series(np.nan, index=mat.columns)
    x = mat.astype(float)
    y = vec.astype(float)
    valid_y = y.notna()
    x = x.loc[valid_y]
    y = y.loc[valid_y]
    n = x.notna().sum(axis=0)
    if len(y) < 2:
        return pd.Series(np.nan, index=mat.columns)
    xm = x.mean(axis=0, skipna=True)
    ym = y.mean(skipna=True)
    cov = x.sub(xm, axis=1).mul(y - ym, axis=0).sum(axis=0, min_count=2)
    xvar = x.sub(xm, axis=1).pow(2).sum(axis=0, min_count=2)
    yvar = float(((y - ym) ** 2).sum())
    corr = cov.div(np.sqrt(xvar * yvar))
    corr[n < 2] = np.nan
    return corr


def _cross_section_residual(y: pd.Series, x: pd.Series) -> pd.Series:
    valid = x.notna() & y.notna()
    res = pd.Series(np.nan, index=y.index, dtype=float)
    if valid.sum() < 3:
        return res
    xv = x[valid].astype(float).to_numpy()
    yv = y[valid].astype(float).to_numpy()
    x_mean = xv.mean()
    y_mean = yv.mean()
    denom = ((xv - x_mean) ** 2).sum()
    if denom <= 0:
        res.loc[valid] = yv - y_mean
        return res
    beta = ((xv - x_mean) * (yv - y_mean)).sum() / denom
    alpha = y_mean - beta * x_mean
    res.loc[valid] = yv - (alpha + beta * xv)
    return res


def _calc_daily_raw(
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    close: pd.DataFrame,
    sell_amount: pd.DataFrame,
    p: dict,
) -> pd.DataFrame:
    grouper = close.index.normalize()

    # 日内（不跨日）收益与量比：每日首根 bar 为 NaN
    prev_close = close.groupby(grouper).shift(1)
    ret = close.div(prev_close.where(prev_close > 0)) - 1.0
    prev_volume = volume.groupby(grouper).shift(1)
    am = volume.div(prev_volume.where(prev_volume > 0)).replace([np.inf, -np.inf], np.nan)
    # 日总成交额广播到当日每根 bar（日度口径下属于日内回看，允许）
    ta = amount.groupby(grouper).transform("sum").replace(0, np.nan)

    weighted_ret_num = ret.mul(ta).sum(axis=1, min_count=1)
    weighted_ret_den = ta.where(ret.notna()).sum(axis=1, min_count=1).replace(0, np.nan)
    market_ret = weighted_ret_num.div(weighted_ret_den)

    ram = am.where(ret.gt(market_ret, axis=0), 0.0).replace([np.inf, -np.inf], np.nan)
    market_heat = ram.mul(ta).sum(axis=1, min_count=1).div(
        ta.sum(axis=1, min_count=1).replace(0, np.nan))

    days = pd.DatetimeIndex(grouper.unique(), name="date")
    codes = days.get_indexer(grouper)
    breaks = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(codes)]

    out = []
    for day, s, e in zip(days, starts, ends):
        day_idx = close.index[s:e]
        n_bars = e - s
        hot_minutes = max(
            int(round(n_bars * p["hot_fraction"])) - p["reflow_observations"], 1)
        if n_bars < hot_minutes + p["reflow_bars"] + 2:
            continue

        day_sell = sell_amount.iloc[s:e]
        denom = float(day_sell.sum(axis=1, min_count=1).sum())
        if not np.isfinite(denom) or denom <= 0:
            out.append(pd.Series(np.nan, index=sell_amount.columns, name=day))
            continue

        indiv_share = day_sell / denom
        market_share = day_sell.sum(axis=1, min_count=1) / denom

        heat = market_heat.iloc[s:e]
        valid_heat = pd.Series(True, index=day_idx)
        # 选取热 bar 时剔除尾盘 bar（原研报剔除收盘竞价/尾盘时段）
        if p["exclude_close_bars_for_heat"] > 0:
            valid_heat.iloc[-p["exclude_close_bars_for_heat"]:] = False

        candidate_heat = heat.loc[valid_heat & heat.notna()]
        if len(candidate_heat) < hot_minutes:
            out.append(pd.Series(np.nan, index=sell_amount.columns, name=day))
            continue
        hot_idx = candidate_heat.nlargest(hot_minutes).index

        siphon = _corr_with_vector(indiv_share.loc[hot_idx], market_share.loc[hot_idx])

        reflow_idx = day_idx[-p["reflow_bars"]:]
        reflow_indiv = indiv_share.loc[reflow_idx].sum(axis=0, min_count=1)
        reflow_market = pd.Series([market_share.loc[reflow_idx].sum()], index=["__reflow__"])

        comb_indiv = pd.concat(
            [indiv_share.loc[hot_idx], pd.DataFrame([reflow_indiv], index=["__reflow__"])],
            axis=0,
        )
        comb_market = pd.concat([market_share.loc[hot_idx], reflow_market], axis=0)
        combined = _corr_with_vector(comb_indiv, comb_market)

        net_siphon = _cross_section_residual(combined, siphon)
        net_siphon.name = day
        out.append(net_siphon)

    if not out:
        return pd.DataFrame(columns=sell_amount.columns, dtype=float)
    return pd.DataFrame(out).sort_index()


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64").clip(lower=0)
    quote_volume = data_ctx["quote_volume"].astype("float64").clip(lower=0)

    raw = _calc_daily_raw(volume, quote_volume, close, quote_volume, p)
    factor_daily = (raw * p["siphon_sign"]).rolling(
        p["window_days"], min_periods=p["window_days"]).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
