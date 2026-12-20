from concurrent.futures import ThreadPoolExecutor
import gc
import os
import numpy as np
import pandas as pd
from numba import njit

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_daily_rebalance_fit",
    "author": "root",
    "level": "minutes",
    "tag": "crypto_demo",
    "category": "momentum",
}

SETTING = {
    "data_needed": ["high", "low", "close", "volume", "funding", "dollar_volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 1440,
}


@njit(nogil=True, cache=False)
def calc_single_asset_numba(mf_smooth, funding_smooth, dvr, 
                            w_skew, w_decay, weights, n_top, 
                            g_sizes, g_starts, g_ends):
    """
    用 Numba 强力编译的原生 C 级单资产核心函数。
    计算完整的分钟级时序偏度与长周期时序衰减。
    """
    T = len(mf_smooth)
    skew_full = np.full(T, np.nan, dtype=np.float32)
    
    # 预分配静态高速缓存，整个时序复用，实现零内存碎片
    fd_buf = np.empty(w_skew, dtype=np.float32)
    dvr_buf = np.empty(w_skew, dtype=np.float32)
    mf_buf = np.empty(w_skew, dtype=np.float32)
    dvr_top = np.empty(n_top, dtype=np.float32)
    mf_top = np.empty(n_top, dtype=np.float32)
    g_means = np.zeros(4, dtype=np.float32)
    
    for t in range(w_skew - 1, T):
        # 1. 安全校验：检查平滑后的 funding 窗口内有效样本数
        nan_count = 0
        for k in range(t - w_skew + 1, t + 1):
            if np.isnan(funding_smooth[k]):
                nan_count += 1
        if nan_count > (w_skew - n_top):
            continue
            
        # 2. 原地载入缓存并洗掉 NaN
        idx_w = 0
        for k in range(t - w_skew + 1, t + 1):
            f_val = funding_smooth[k]
            d_val = dvr[k]
            m_val = mf_smooth[k]
            fd_buf[idx_w] = -1e38 if np.isnan(f_val) else f_val
            dvr_buf[idx_w] = -1e38 if np.isnan(d_val) else d_val
            mf_buf[idx_w] = 0.0 if np.isnan(m_val) else m_val
            idx_w += 1
            
        # 3. 筛选前 30% 最高资费样本的局部时序索引
        fd_sort_idx = np.argsort(fd_buf)
        
        # 4. 提取对应的 DVR 和 MF 缓存，并对这 54 个样本按 DVR 再次升序排列
        for i_top in range(n_top):
            orig_idx = fd_sort_idx[w_skew - n_top + i_top]
            dvr_top[i_top] = dvr_buf[orig_idx]
            mf_top[i_top] = mf_buf[orig_idx]
            
        dvr_sort_idx = np.argsort(dvr_top)
        
        # 5. 划分 4 个组并计算组内均值
        for g in range(4):
            g_sum = 0.0
            for i_g in range(g_starts[g], g_ends[g]):
                sorted_top_idx = dvr_sort_idx[i_g]
                g_sum += mf_top[sorted_top_idx]
            g_means[g] = g_sum / g_sizes[g]
            
        # 6. 计算这 4 个组均值的横向偏度 (Skewness)
        m_val = 0.0
        for g in range(4):
            m_val += g_means[g]
        m_val /= 4.0
        
        var_val = 0.0
        cube_val = 0.0
        for g in range(4):
            diff = g_means[g] - m_val
            var_val += diff * diff
            cube_val += diff * diff * diff
        var_val /= 4.0
        cube_val /= 4.0
        
        std_val = np.sqrt(var_val)
        if std_val > 1e-8:
            skew_full[t] = cube_val / (std_val * std_val * std_val)
            
    # 7. 原地计算 60 分钟时序衰减 (WMA)
    final_arr = np.full(T, np.nan, dtype=np.float32)
    for t in range(w_skew + w_decay - 2, T):
        has_nan = False
        decay_sum = 0.0
        for i in range(w_decay):
            val = skew_full[t - i]
            if np.isnan(val):
                has_nan = True
                break
            decay_sum += val * weights[w_decay - 1 - i]
        if not has_nan:
            final_arr[t] = decay_sum
            
    return final_arr


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ref_df = data_ctx["close"]
    num_times, num_assets = ref_df.shape
    
    # 核心超参数（保留平滑参数，去除稀疏控制）
    w_skew = 180
    w_decay = 60          # 1小时线性时序衰减平滑，确保日频抽样点信号极其稳健
    
    if num_times < w_skew + w_decay:
        return pd.DataFrame(np.nan, index=ref_df.index, columns=ref_df.columns)

    # 1. 预分配全局唯一的 float32 返回结果矩阵
    final_arr = np.full((num_times, num_assets), np.nan, dtype=np.float32)

    # 2. 前置 Pandas 矩阵低噪声预处理
    high = data_ctx["high"].astype(np.float32)
    low = data_ctx["low"].astype(np.float32)
    close = data_ctx["close"].astype(np.float32)
    volume = data_ctx["volume"].astype(np.float32)
    
    # 基础 money_flow 复合后进行 30 分钟滚动均值化
    mf_raw = ((high + low + close) / 3.0) * volume
    mf_smoothed = mf_raw.rolling(30, min_periods=5).mean().values
    del mf_raw; gc.collect()
    
    # 对 funding 进行 60 分钟滚动均值化，稳固高资费过滤池名单
    funding_smoothed = data_ctx["funding"].astype(np.float32).rolling(60, min_periods=1).mean().values
    
    # 3. 稳健的时间分块横截面排序 (防爆内存)
    dvr_np = np.empty((num_times, num_assets), dtype=np.float32)
    rank_chunk = 200000
    for r in range(0, num_times, rank_chunk):
        r_end = min(r + rank_chunk, num_times)
        dvr_np[r:r_end] = data_ctx["dollar_volume"].iloc[r:r_end].rank(axis=1, pct=True).values.astype(np.float32)
    
    # 4. 动态切分 4 个组的内部边界索引结构
    n_top = int(w_skew * 0.3)  # 54
    splits = np.array_split(np.arange(n_top), 4)
    g_sizes = np.array([len(s) for s in splits], dtype=np.int32)
    g_starts = np.array([s[0] for s in splits], dtype=np.int32)
    g_ends = np.array([s[-1] + 1 for s in splits], dtype=np.int32)
    
    # 5. 准备 60 分钟的衰减权重
    weights = np.arange(1, w_decay + 1, dtype=np.float32)
    weights /= weights.sum()

    # 6. 多线程全核全开，并发调用 Numba 原生机器码引擎
    def worker(col_idx):
        mf_c = mf_smoothed[:, col_idx]
        fd_c = funding_smoothed[:, col_idx]
        dvr_c = dvr_np[:, col_idx]
        
        res = calc_single_asset_numba(
            mf_c, fd_c, dvr_c,
            w_skew, w_decay, weights, n_top,
            g_sizes, g_starts, g_ends
        )
        final_arr[:, col_idx] = res

    max_workers = os.cpu_count() or 4
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(worker, range(num_assets)))

    # 7. 回收中间大矩阵变量
    del dvr_np, mf_smoothed, funding_smoothed
    gc.collect()

    # 8. 直接返回与原始输入维度完美对应的完整 DataFrame，交由你的回测系统在日频端自行切片
    return pd.DataFrame(final_arr, index=ref_df.index, columns=ref_df.columns)
