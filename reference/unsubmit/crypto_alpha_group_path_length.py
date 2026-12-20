from concurrent.futures import ThreadPoolExecutor
import gc
import os
import numpy as np
import pandas as pd
from numba import njit

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_group_path_length_low_mem",
    "author": "root",
    "level": "minutes",
    "tag": "crypto_alpha",
    "category": "momentum",
}

SETTING = {
    "data_needed": ["high", "low", "close", "volume", "funding"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 28800,  # 20天预热
}


@njit(nogil=True, cache=False)
def calc_single_asset_numba(high, low, close, volume, funding, sl_mask,
                            w_skew, w_decay, weights, n_top, 
                            g_sizes, g_starts, g_ends, vol_window):
    """
    极致优化内存版：将 20d 滚动波动率计算完全内敛到单资产时序中，
    避免任何全局 2D 大矩阵的生成。
    """
    T = len(close)
    
    # ==================== 1. 原地计算 20d 滚动波动率 (O(1) 空间更新) ====================
    rv_20d = np.full(T, np.nan, dtype=np.float32)
    log_ret = np.full(T, np.nan, dtype=np.float32)
    for t in range(1, T):
        if close[t-1] > 1e-8 and not np.isnan(close[t]) and not np.isnan(close[t-1]):
            log_ret[t] = np.log(close[t] / close[t-1])
            
    # 滑动窗口增量更新均值和平方和 (模拟 Pandas rolling std 且支持 NaN)
    current_sum = 0.0
    current_sum_sq = 0.0
    valid_count = 0
    
    # 初始化第一个窗口
    for t in range(1, vol_window):
        val = log_ret[t]
        if not np.isnan(val):
            current_sum += val
            current_sum_sq += val * val
            valid_count += 1
            
    if valid_count >= vol_window // 2 and valid_count > 1:
        mean = current_sum / valid_count
        var = (current_sum_sq / valid_count) - (mean * mean)
        if var > 1e-12:
            rv_20d[vol_window - 1] = np.sqrt(var)
            
    # 增量滚动
    for t in range(vol_window, T):
        old_val = log_ret[t - vol_window]
        if not np.isnan(old_val):
            current_sum -= old_val
            current_sum_sq -= old_val * old_val
            valid_count -= 1
            
        new_val = log_ret[t]
        if not np.isnan(new_val):
            current_sum += new_val
            current_sum_sq += new_val * new_val
            valid_count += 1
            
        if valid_count >= vol_window // 2 and valid_count > 1:
            mean = current_sum / valid_count
            var = (current_sum_sq / valid_count) - (mean * mean)
            if var > 1e-12:
                rv_20d[t] = np.sqrt(var)

    # ==================== 2. 核心因子逻辑计算 ====================
    mf = ((high + low + close) / 3.0) * volume
    path_length_full = np.full(T, np.nan, dtype=np.float32)
    
    # 预分配静态缓冲区
    fd_buf = np.empty(w_skew, dtype=np.float32)
    rv_buf = np.empty(w_skew, dtype=np.float32)
    mf_buf = np.empty(w_skew, dtype=np.float32)
    rv_top = np.empty(n_top, dtype=np.float32)
    mf_top = np.empty(n_top, dtype=np.float32)
    g_means = np.zeros(12, dtype=np.float32)
    
    for t in range(w_skew - 1, T):
        if not sl_mask[t]:
            continue
            
        nan_count = 0
        for k in range(t - w_skew + 1, t + 1):
            if np.isnan(funding[k]) or np.isnan(rv_20d[k]):
                nan_count += 1
        if nan_count > (w_skew - n_top):
            continue
            
        idx_w = 0
        for k in range(t - w_skew + 1, t + 1):
            f_val = funding[k]
            r_val = rv_20d[k]
            m_val = mf[k]
            fd_buf[idx_w] = -1e38 if np.isnan(f_val) else f_val
            rv_buf[idx_w] = -1e38 if np.isnan(r_val) else r_val
            mf_buf[idx_w] = 0.0 if np.isnan(m_val) else m_val
            idx_w += 1
            
        fd_sort_idx = np.argsort(fd_buf)
        
        for i_top in range(n_top):
            orig_idx = fd_sort_idx[w_skew - n_top + i_top]
            rv_top[i_top] = rv_buf[orig_idx]
            mf_top[i_top] = mf_buf[orig_idx]
            
        rv_sort_idx = np.argsort(rv_top)
        
        for g in range(12):
            g_sum = 0.0
            for i_g in range(g_starts[g], g_ends[g]):
                sorted_top_idx = rv_sort_idx[i_g]
                g_sum += mf_top[sorted_top_idx]
            g_means[g] = g_sum / g_sizes[g]
            
        num_val = abs(g_means[11] - g_means[0])
        den_val = 0.0
        for g in range(11):
            den_val += abs(g_means[g+1] - g_means[g])
            
        if den_val > 1e-8:
            path_length_full[t] = - (num_val / den_val)
            
    # ==================== 3. 时序衰减平滑 (ts_decay) ====================
    final_arr = np.full(T, np.nan, dtype=np.float32)
    for t in range(w_skew + w_decay - 2, T):
        has_nan = False
        decay_sum = 0.0
        for i in range(w_decay):
            val = path_length_full[t - i]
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
    
    w_skew = 240    
    w_decay = 20    
    vol_window = 20 * 1440  # 20天的Bar数
    
    if num_times < max(w_skew + w_decay, vol_window):
        return pd.DataFrame(np.nan, index=ref_df.index, columns=ref_df.columns)

    # 唯一常驻的高效 float32 返回矩阵
    final_arr = np.full((num_times, num_assets), np.nan, dtype=np.float32)

    # 生成日内 sl=0.3 掩码
    minutes_of_day = ref_df.index.hour * 60 + ref_df.index.minute
    sl_mask = (minutes_of_day <= int(1440 * 0.3)).astype(np.bool_)
    
    # 12 组的划分边界索引
    n_top = int(w_skew * 0.5)  
    splits = np.array_split(np.arange(n_top), 12)
    g_sizes = np.array([len(s) for s in splits], dtype=np.int32)
    g_starts = np.array([s[0] for s in splits], dtype=np.int32)
    g_ends = np.array([s[-1] + 1 for s in splits], dtype=np.int32)
    
    weights = np.arange(1, w_decay + 1, dtype=np.float32)
    weights /= weights.sum()

    # 原生多线程并发驱动
    def worker(col_idx):
        col_name = ref_df.columns[col_idx]
        
        # 仅抽取当前资产的 1D 视图，不触发全矩阵拷贝
        high_c = data_ctx["high"][col_name].values.astype(np.float32)
        low_c = data_ctx["low"][col_name].values.astype(np.float32)
        close_c = data_ctx["close"][col_name].values.astype(np.float32)
        volume_c = data_ctx["volume"][col_name].values.astype(np.float32)
        fd_c = data_ctx["funding"][col_name].values.astype(np.float32)
        
        # 抛入 Numba 引擎，内部会流式计算 rv_20d
        res = calc_single_asset_numba(
            high_c, low_c, close_c, volume_c, fd_c, sl_mask,
            w_skew, w_decay, weights, n_top,
            g_sizes, g_starts, g_ends, vol_window
        )
        final_arr[:, col_idx] = res

    # 限制并发线程数，防止底层框架本身拷贝过多引发额外开销
    max_workers = min(os.cpu_count() or 4, 8) 
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(worker, range(num_assets)))

    gc.collect()

    return pd.DataFrame(final_arr, index=ref_df.index, columns=ref_df.columns)
