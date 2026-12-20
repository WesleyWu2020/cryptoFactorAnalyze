import os

import numpy as np
import pandas as pd
 
 
TYPE = "regular"
 
WINDOW_DAYS = 120
MA_WINDOWS_DAYS = (20, 40, 60, 90, 120)
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
MA_WINDOWS_BARS = tuple(days * MINUTES_PER_DAY for days in MA_WINDOWS_DAYS)
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
# 新增：横截面计算行分块大小（10万行仅占约200MB临时内存，兼顾速度与内存）
ROW_CHUNK_SIZE = 100000
 
META = {
    "factor_name": "crypto_alpha_bias_neutralized_zscore",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "bias_neutralized_exp_weighted_ma",
    "category": "reversal",
}
 
SETTING = {
     "data_needed": ["close", "dollar_volume"],
     "universe": "tradable_mask",
     "pasteurization": True,
     "warmup_bars": WINDOW_BARS,
}


# 指数衰减权重：短窗口 MA 权重更高，参考 dollar_volume_convergence_factor 的加权方式
_MA_WEIGHTS = np.array([np.exp(-0.3 * i) for i in range(len(MA_WINDOWS_BARS))], dtype=np.float64)
_MA_WEIGHTS /= _MA_WEIGHTS.sum()
 
 
def _chunk_columns(columns: list[str], chunk_size: int):
     chunk_size = max(int(chunk_size), 1)
     for i in range(0, len(columns), chunk_size):
          yield columns[i:i + chunk_size]


def _exp_weighted_multi_ma(close: pd.DataFrame) -> pd.DataFrame:
     """
     多窗口 MA 指数加权均线。
     仅在所有 MA 窗口都有效时输出，避免长窗口尚未充分形成时引入短窗口偏差。
     """
     mas = [
          close.rolling(window, min_periods=window).mean()
          for window in MA_WINDOWS_BARS
     ]
     values = np.stack(
          [ma.to_numpy(dtype=np.float64, copy=False) for ma in mas],
          axis=0,
     )
     valid = np.isfinite(values)
     weights = _MA_WEIGHTS[:, None, None]
     valid_weight_sum = np.where(valid, weights, 0.0).sum(axis=0)
     weighted_sum = np.where(valid, values * weights, 0.0).sum(axis=0)
     weighted_mean = np.divide(
          weighted_sum,
          valid_weight_sum,
          out=np.full(valid_weight_sum.shape, np.nan, dtype=np.float64),
          where=valid_weight_sum > 0,
     )
     weighted_mean = np.where(valid.all(axis=0), weighted_mean, np.nan)
     return pd.DataFrame(weighted_mean, index=close.index, columns=close.columns)


def _calc_raw_z_chunk(close: pd.DataFrame) -> pd.DataFrame:
     """纵向分块计算所有资产未中性化的原始 Z-Score 因子"""
     close = close.astype(np.float32, copy=False)
     mean = _exp_weighted_multi_ma(close)
     std = close.rolling(WINDOW_BARS, min_periods=MINUTES_PER_DAY).std().replace(0, np.nan)
     
     factor = -(close - mean) / std
     return factor.astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
     close = data_ctx["close"]
     dollar_volume = data_ctx["dollar_volume"]

     # 1. 纵向资产分块：计算并填充原始 Z-Score 矩阵
     raw_factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
     for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
          raw_factor.loc[:, cols] = _calc_raw_z_chunk(close.loc[:, cols])

     # 2. 预分配最终的中性化输出矩阵（4.9 GB 基础常驻内存）
     neutralized_factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

     # 3. 横截面时间轴行分块（Row Chunking）计算，杜绝全矩阵运算带来的中间变量积压
     total_rows = len(close.index)
     for start_idx in range(0, total_rows, ROW_CHUNK_SIZE):
          end_idx = min(start_idx + ROW_CHUNK_SIZE, total_rows)
          
          # 按时间片段切出当前块的 Y (原始 Z-Score) 与 X (成交额对数)
          # 注意：在循环内部进行 log1p 计算，避免在循环外生成另一个 4.9GB 的巨型 X 矩阵
          X_chunk = np.log1p(dollar_volume.iloc[start_idx:end_idx]).astype(np.float32, copy=False)
          Y_chunk = raw_factor.iloc[start_idx:end_idx]

          # 计算当前时间块内的横截面均值 (axis=1)
          mean_x = X_chunk.mean(axis=1)
          mean_y = Y_chunk.mean(axis=1)

          # 获得横截面离差矩阵（小矩阵，计算完自动释放）
          dev_x = X_chunk.sub(mean_x, axis=0)
          dev_y = Y_chunk.sub(mean_y, axis=0)

          # 计算当前块各分钟截面的回归系数 beta
          cov_xy = (dev_x * dev_y).mean(axis=1)
          var_x = (dev_x ** 2).mean(axis=1).replace(0, np.nan)
          beta = cov_xy / var_x

          # 提取截面残差：Residual = dev_y - beta * dev_x
          res_chunk = dev_y.sub(dev_x.mul(beta, axis=0))

          # 替换可能因除以 0 产生的 inf，并应用你在末尾添加的负号修正反转方向
          res_chunk = -res_chunk.replace([np.inf, -np.inf], np.nan)
          
          # 直接写回对应的行片段
          neutralized_factor.iloc[start_idx:end_idx] = res_chunk.astype(np.float32, copy=False)

     return neutralized_factor