"""crypto_alpha_dollar_volume_convergence_factor — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_dollar_volume_convergence_factor.py
      （原 1 分钟线版本；原 META.factor_name 为
      crypto_alpha_gk_vol_normalized_volume_convergence_factor_v2，按规范改为文件名）。
公式: 分钟级 Garman-Klass 波动率标准化成交额 VNL = dollar_volume / (gk_std + 1e-5)，
      按日求和后经 7 日滚动成交额流动性过滤（截面 rank > 30% 保留），再对
      (1,3,7,14,21) 日多周期均线求收敛度 -log1p(std(MAs))（5 条均线全有效才出值），
      最后做截面 pct rank 与时序 ewm(span=3, adjust=False) 平滑。
可得性: 日 D 指标用日 D（UTC）全天数据，输出日 = D；框架 D+1 开盘执行，无
      未来函数。原版 _convergence_factor 后的 shift(1) 为分钟级可用性写法，去除。
字段映射: 原版分钟级 dollar_volume = close * volume → 本地 quote_volume 字段
      （美元成交额口径，且为交易所申报值，比 close*volume 更精确）；
      tradable_mask 删除（引擎后置做宇宙掩码）。
warmup: 原 (21+1)*1440 分钟 = 22 自然日 → 22 + 2 = 24；公式最长链为 21 日
      均线窗口（regime filter 仅需 3 日），21 + 2 = 23，取 24 覆盖原版口径。
与原版的已知差异: (1) 原版的列分块 ThreadPool 结构去除，直接全宽表向量化；
      (2) 流动性 regime 过滤是因子公式的一部分（决定哪些标的当日参与收敛度
      计算），予以保留，引擎宇宙掩码仍在其后叠加；(3) 截面 rank / ewm 平滑在
      日频矩阵上进行（README 规则 5），语义不变；(4) 不再做 float32 存储转换。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_dollar_volume_convergence_factor",
    "author": "wesleywu_production",
    "level": "daily",
    "category": "liquidity",
    "description": "GK-vol-normalized volume convergence: -log1p(std of 1/3/7/14/21d "
                   "MAs of daily vol-normalized dollar volume), liquidity-gated, "
                   "cross-sectional rank with EMA(3) smoothing, from 5m bars",
}

SETTING = {
    "data_needed": ["open", "high", "low", "close", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 24,
    "preprocessing": "none",
    "params": {
        "windows": (1, 3, 7, 14, 21),
        "ema_span": 3,
        "gk_eps": 1e-5,
        "price_floor": 1e-8,
        "regime_window": 7,
        "regime_min_periods": 3,
        "regime_min_rank": 0.30,
    },
    "factor_direction": 1,
}


def _convergence_factor(daily_value: pd.DataFrame, windows: tuple) -> pd.DataFrame:
    """多周期均线收敛度：std 越小（收敛度越高），-log1p(std) 越大。"""
    mas = [
        daily_value.rolling(window, min_periods=window).mean()
        for window in windows
    ]
    values = np.stack(
        [ma.to_numpy(dtype=np.float64, copy=False) for ma in mas],
        axis=0,
    )
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    safe_values = np.where(valid, values, 0.0)
    mean = np.divide(
        safe_values.sum(axis=0),
        count,
        out=np.full(count.shape, np.nan, dtype=np.float64),
        where=count > 0,
    )
    var = np.divide(
        np.where(valid, (values - mean) ** 2, 0.0).sum(axis=0),
        count,
        out=np.full(count.shape, np.nan, dtype=np.float64),
        where=count > 0,
    )
    std = np.sqrt(var)
    raw = np.where(count == len(windows), -np.log1p(std), np.nan)
    return pd.DataFrame(raw, index=daily_value.index, columns=daily_value.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    open_df = data_ctx["open"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    close = data_ctx["close"].astype("float64")
    qv = data_ctx["quote_volume"].astype("float64").clip(lower=0)

    grouper = close.index.normalize()

    # 1. 分钟级 Garman-Klass 波动率
    log_hl = np.log(high / low.where(low > 0, p["price_floor"]))
    log_co = np.log(close / open_df.where(open_df > 0, p["price_floor"]))
    gk_var = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
    gk_std = np.sqrt(gk_var.clip(lower=0))

    # 2. 风险调整成交额 (VNL) → 日度求和
    vnl = qv / (gk_std + p["gk_eps"])
    daily_vnl = vnl.groupby(grouper).sum()

    # 3. 动态交易量 regime 过滤（公式内流动性看门狗）：过去 7 日滚动平均成交额
    #    截面 rank 后 70% 分位以内的标的才参与收敛度计算
    daily_total_qv = qv.groupby(grouper).sum()
    rolling_vol = daily_total_qv.rolling(
        p["regime_window"], min_periods=p["regime_min_periods"]).mean()
    liquidity_mask = rolling_vol.rank(axis=1, pct=True) > p["regime_min_rank"]
    daily_vnl = daily_vnl.where(liquidity_mask)

    # 4. 收敛度 → 截面 pct rank → 时序 EMA 平滑（输出日 = 最后数据日）
    conv = _convergence_factor(daily_vnl, p["windows"])
    rank_daily = conv.rank(axis=1, pct=True)
    smoothed = rank_daily.ewm(span=p["ema_span"], adjust=False).mean()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = smoothed.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
