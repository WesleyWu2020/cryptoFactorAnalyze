import numpy as np
import pandas as pd
import gc

TYPE = "regular"

META = {
    "factor_name": "cpv_preemption_cdpdv_v",
    "author": "root",
    "level": "minutes",
    "tag": "volume_price_interaction",
    "category": "microstructure",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 4850, 
}

def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    # 1. 基础转换，尽量减小初始开销
    close = data_ctx["close"].astype(np.float32)
    volume = data_ctx["volume"].astype(np.float32)

    # 在全局先算好最基础的一阶差分与时序错位（此步开销极小且无边界效应）
    X = volume.diff(1).shift(1)
    Y = close.diff(1)

    # 算完立刻释放大表
    del close, volume
    gc.collect()

    window = 4800
    min_obs = 30
    
    # ==========================================
    # 核心优化：时间轴分块因子（Chunk Size）
    # 30000 根分钟线大约是数字货币 20 天 / A股半年的数据量
    # 如果内存依然紧张，可将此值调小（如 10000）
    # ==========================================
    chunk_size = 30000 
    total_len = len(X.index)
    results = []

    # 纵向切片时序循环
    for start_idx in range(0, total_len, chunk_size):
        end_idx = min(start_idx + chunk_size, total_len)
        
        # 绝妙之处：前向多切出 window 长度的数据，用以正确初始化滚动窗口
        slice_start = max(0, start_idx - window)
        
        X_slice = X.iloc[slice_start:end_idx]
        Y_slice = Y.iloc[slice_start:end_idx]
        
        # 记录当前切片真正需要保留的起始相对位置
        keep_start_pos = start_idx - slice_start
        
        # 调用切片内部微算子
        res_slice = _calc_rolling_corr_slice(X_slice, Y_slice, window, min_obs, keep_start_pos)
        results.append(res_slice)
        
        del X_slice, Y_slice, res_slice
        gc.collect()

    # 将所有切片纵向无缝拼回，方向与原模板末尾保持一致取反 (-)
    final_df = pd.concat(results, axis=0)
    return -final_df


def _calc_rolling_corr_slice(X: pd.DataFrame, Y: pd.DataFrame, window: int, min_obs: int, keep_start: int) -> pd.DataFrame:
    """
    单次切片流水线微算子：仅在内存中处理一小段时序
    """
    # 仅为当前 chunk 需要输出的有效时间戳创建空的底表
    valid_idx = X.index[keep_start:]
    raw_cdpdv = pd.DataFrame(0.0, index=valid_idx, columns=X.columns, dtype=np.float32)

    quadrants = [
        {"mask_fn": lambda x, y: (x >= 0) & (y > 0), "sign": 1},   # dV+ & dP+
        {"mask_fn": lambda x, y: (x < 0) & (y < 0), "sign": 1},    # dV- & dP-
        {"mask_fn": lambda x, y: (x >= 0) & (y < 0), "sign": -1},  # dV+ & dP-
        {"mask_fn": lambda x, y: (x < 0) & (y > 0), "sign": -1},   # dV- & dP+
    ]

    for q in quadrants:
        valid_mask = q["mask_fn"](X, Y) & X.notna() & Y.notna()
        
        n = valid_mask.astype(np.float32).rolling(window, min_periods=min_obs).sum()
        
        X_m = X.where(valid_mask)
        sum_x = X_m.rolling(window, min_periods=min_obs).sum()
        sum_x2 = (X_m**2).rolling(window, min_periods=min_obs).sum()
        var_x = sum_x2 - (sum_x**2) / n
        del sum_x2
        var_x = var_x.where(var_x > 1e-12)
        
        Y_m = Y.where(valid_mask)
        sum_y = Y_m.rolling(window, min_periods=min_obs).sum()
        sum_y2 = (Y_m**2).rolling(window, min_periods=min_obs).sum()
        var_y = sum_y2 - (sum_y**2) / n
        del sum_y2
        var_y = var_y.where(var_y > 1e-12)
        
        denom = np.sqrt(var_x * var_y)
        del var_x, var_y
        
        sum_xy = (X_m * Y_m).rolling(window, min_periods=min_obs).sum()
        del X_m, Y_m, valid_mask
        
        cov = sum_xy - (sum_x * sum_y) / n
        del sum_xy, sum_x, sum_y
        
        corr = (cov / denom).clip(-1.0, 1.0)
        del cov, denom, n
        
        # ==========================================
        # 关键降维操作：在此处直接抛弃用于 warmup 的历史行！
        # 只保留当前大循环区间所要输出的行，后面横截面 Z-Score 的运算矩阵体量直接骤降
        # ==========================================
        corr_active = corr.iloc[keep_start:]
        del corr
        
        # 执行横截面标准化
        mean = corr_active.mean(axis=1)
        std = corr_active.std(axis=1)
        std = std.where(std > 1e-12)
        zscore = corr_active.sub(mean, axis=0).div(std, axis=0)
        del corr_active, mean, std
        
        if q["sign"] == 1:
            raw_cdpdv += zscore
        else:
            raw_cdpdv -= zscore
            
        del zscore
        gc.collect()

    raw_cdpdv = raw_cdpdv.replace([float("inf"), float("-inf")], np.nan)
    return raw_cdpdv