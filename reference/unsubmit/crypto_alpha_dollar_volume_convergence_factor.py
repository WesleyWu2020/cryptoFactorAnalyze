import os
import numpy as np
import pandas as pd

TYPE = "regular"

MINUTES_PER_DAY = 1440
WINDOWS = (1, 3, 7, 14, 21)
WARMUP_BARS = (max(WINDOWS) + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))

# 新增：控制平滑力度的超参数（Span 越大，换手越低，但对信号的敏感度会下降，通常 3~5 是加密市场的平衡点）
EMA_SPAN = int(os.getenv("FACTOR_EMA_SPAN", "3"))

META = {
    "factor_name": "crypto_alpha_gk_vol_normalized_volume_convergence_factor_v2",
    "author": "wesleywu_production",
    "level": "minutes",
    "tag": "smoothed_gk_volume_convergence",
    "category": "liquidity_portfolio_optimized",
}

SETTING = {
    "data_needed": ["open", "high", "low", "close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i : i + chunk_size]


def _convergence_factor(daily_value: pd.DataFrame) -> pd.DataFrame:
    """
    核心多周期均线收敛度计算（保持向量化高效实现）
    """
    mas = [
        daily_value.rolling(window, min_periods=window).mean()
        for window in WINDOWS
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
    # 标准差越小（收敛度越高），负对数越大
    raw = np.where(count == len(WINDOWS), -np.log1p(std), np.nan)
    return pd.DataFrame(raw, index=daily_value.index, columns=daily_value.columns)


def _calc_chunk_gk(
    open_df: pd.DataFrame,
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    liquidity_mask_chunk: pd.DataFrame,
) -> pd.DataFrame:
    """
    分块计算底层 GK 波动率标准化因子，并引入日内流动性过滤
    """
    # 1. 计算分钟级美金成交量
    dollar_volume = close_df * volume_df
    dollar_volume = dollar_volume.clip(lower=0)

    # 2. 计算分钟级 Garman-Klass 波动率
    log_hl = np.log(high_df / np.where(low_df > 0, low_df, 1e-8))
    log_co = np.log(close_df / np.where(open_df > 0, open_df, 1e-8))
    gk_var = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
    gk_std = np.sqrt(np.maximum(gk_var, 0.0))

    # 3. 风险调整成交量 (VNL)
    vol_normalized_volume = dollar_volume / (gk_std + 1e-5)

    # 4. 天级重采样聚合
    daily_vnl = vol_normalized_volume.resample(
        "1440min",
        origin="epoch",
        label="left",
        closed="left",
    ).sum()

    # 5. 核心改进：应用流动性看门狗过滤（将通过门槛审查的标的送入计算，尾部僵尸币直接赋 NaN）
    daily_vnl = daily_vnl.where(liquidity_mask_chunk)

    # 6. 计算收敛度并向后滞后 1 天防止未来函数
    factor_daily = _convergence_factor(daily_vnl).shift(1)
    
    # 7. 重映射回分钟级轴
    factor = factor_daily.reindex(dollar_volume.index.normalize())
    factor.index = dollar_volume.index

    return factor


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    生产级因子主入口：集成了流动性初筛、分块计算、截面 Rank 化以及时序 EMA 平滑
    """
    open_df = data_ctx["open"]
    high_df = data_ctx["high"]
    low_df = data_ctx["low"]
    close_df = data_ctx["close"]
    volume_df = data_ctx["volume"]
    
    # ----------------------------------------------------------------
    # 优化一：动态交易量制度过滤器 (Volume Regime Filter)
    # 目的是解决右下角图示标的扩容后（Coverage 增加），小市值垃圾币 GK 异常波动带来的噪声
    # ----------------------------------------------------------------
    raw_dollar_volume = close_df * volume_df
    daily_total_vol = raw_dollar_volume.resample("1440min", origin="epoch", label="left", closed="left").sum()
    
    # 计算过去 7 天的滚动平均交易量
    rolling_vol_7d = daily_total_vol.rolling(window=7, min_periods=3).mean()
    # 截面筛选：只保留每日交易量排在前 70% 的标的，其余标的不参与流动性收敛计算
    liquidity_mask = rolling_vol_7d.rank(axis=1, pct=True) > 0.30

    # ----------------------------------------------------------------
    # 分块计算基础因子
    # ----------------------------------------------------------------
    raw_factor = pd.DataFrame(index=close_df.index, columns=close_df.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close_df.columns), CHUNK_SIZE):
        raw_factor.loc[:, cols] = _calc_chunk_gk(
            open_df.loc[:, cols],
            high_df.loc[:, cols],
            low_df.loc[:, cols],
            close_df.loc[:, cols],
            volume_df.loc[:, cols],
            liquidity_mask.loc[:, cols],
        )

    # ----------------------------------------------------------------
    # 优化二：截面 Rank + 时序 EMA 双重缓动平滑 (Turnover Killer)
    # 这是降低线型横跳、挽回计费后净值（ls_netrets）最有力的一步
    # ----------------------------------------------------------------
    # 1. 每天在分钟级别上其数值是完全等同的（因为是从天级 reindex 下来的），我们对天级切片进行截面 Rank
    # 为节省内存，直接在分钟矩阵上按日 normalize 的索引位置进行操作
    raw_factor_daily = raw_factor.resample("1440min", origin="epoch", label="left", closed="left").first()
    
    # 2. 转换为截面百分比排名 (0.0 ~ 1.0)
    rank_daily = raw_factor_daily.rank(axis=1, pct=True)
    
    # 3. 对 Rank 进行时序指数平滑。这会给资产排名加上“摩擦力”，使其不会在 Group 8 和 Group 9 之间天天反复横跳
    smoothed_rank_daily = rank_daily.ewm(span=EMA_SPAN, adjust=False).mean()
    
    # 4. 重新对齐回原始分钟频级
    optimized_factor = smoothed_rank_daily.reindex(raw_factor.index.normalize())
    optimized_factor.index = raw_factor.index

    # 5. 清理边界异常值
    return optimized_factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)