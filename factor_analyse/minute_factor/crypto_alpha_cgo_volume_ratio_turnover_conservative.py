"""crypto_alpha_cgo_volume_ratio_turnover_conservative — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_cgo_volume_ratio_turnover_conservative.py
      （原 1 分钟线版本，numba 核，原版内部已重采样到 5min，本版直接用 5m 原生 bar）。
公式: 5m bar 上的 CGO。每根 bar 用 volume / rolling_mean(volume, 60d=17280 bar,
      min 10d=2880 bar) 得 volume_ratio，映射日换手率（保守非对称 tanh）：
      ratio>=1: 0.03 + 0.22*tanh(0.38*(ratio-1))，否则 0.03 - 0.03*tanh(1.61*(1-ratio))，
      clip 到 [0.01, 0.25] 后除 288 得 per-bar 换手率，再经 2 日（576 bar）EMA；
      参考价递推 ref = ref_prev*(1-t_prev) + price_prev*t_prev，
      cgo = clip((price - ref)/(ref + eps), -1, 1)，要求窗口内有效 volume >= 2880 bar。
可得性: 逐 5m bar 连续计算（递推只用 <= 当前 bar 数据），取每日最后一根 bar
      （23:55）的值作为日 D 因子值；框架 D+1 开盘执行，无未来函数。原版无 shift 广播。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原版 FACTOR_CHUNK_SIZE/
      FACTOR_MAX_WORKING_MB 为纯性能开关，本版直接整表计算，未固化。
与原版的已知差异:
      - numba 核改写为 numpy：换手率链路（环形缓冲均值 + 非对称 tanh 映射 + EMA）
        用 rolling/ewm 向量化（ema 对应 ewm(adjust=False, ignore_na=True)，NaN 行
        不更新状态，与原版一致；EMA 之后不再二次 clip，与原版一致）；参考价递推
        为逐列纯 numpy 循环，语义逐行一致。
      - 原版 1m→5min 重采样为 right/right；5m 源分辨率下本版直接用原生 5m bar，
        聚合约定的墙钟区间一致（仅 bar 边界相位差），且保证日 D 末根 bar 不含
        日 D+1 数据。
      - 原版输入输出 float32，本版 float64，数值差在浮点容忍内。
warmup_bars 说明: 原 WARMUP_BARS=(60+2+2)*288 个 5m bar=64 自然日；最长回看链为
      60d 换手窗口 + 2d EMA，ceil(64)+2=66 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_cgo_volume_ratio_turnover_conservative",
    "author": "wesleywu",
    "level": "daily",
    "category": "behavior",
    "description": "CGO with conservative asymmetric-tanh volume-ratio turnover "
                   "(60d window, 2d EMA) on native 5m bars, end-of-day value",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 66,
    "preprocessing": "none",
    "params": {
        "bars_per_day": 288,
        "turnover_window_bars": 17280,
        "turnover_ema_bars": 576,
        "min_valid_bars": 2880,
        "daily_base_turnover": 0.03,
        "daily_turnover_floor": 0.01,
        "daily_turnover_cap": 0.25,
        "upside_tanh_scale": 0.38,
        "upside_tanh_span": 0.22,
        "downside_tanh_scale": 1.61,
        "downside_tanh_span": 0.03,
        "eps": 1e-12,
    },
    "factor_direction": 1,
}


def _map_daily_turnover_np(volume_ratio: np.ndarray, p: dict) -> np.ndarray:
    """Asymmetric conservative tanh map (verbatim semantics of the numba helper)."""
    up = p["daily_base_turnover"] + p["upside_tanh_span"] * np.tanh(
        p["upside_tanh_scale"] * (volume_ratio - 1.0))
    down = p["daily_base_turnover"] - p["downside_tanh_span"] * np.tanh(
        p["downside_tanh_scale"] * (1.0 - volume_ratio))
    daily_turnover = np.where(volume_ratio >= 1.0, up, down)
    daily_turnover = np.clip(
        daily_turnover, p["daily_turnover_floor"], p["daily_turnover_cap"])
    return daily_turnover / p["bars_per_day"]


def _adaptive_turnover(volume: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Vectorized ring-buffer mean + conservative map + EMA (matches the numba kernel)."""
    vol = volume.to_numpy(dtype=np.float64, copy=True)
    vol = np.where(np.isfinite(vol), np.maximum(vol, 0.0), np.nan)
    vol = pd.DataFrame(vol, index=volume.index, columns=volume.columns)

    avg_volume = vol.rolling(p["turnover_window_bars"], min_periods=p["min_valid_bars"]).mean()
    volume_ratio = vol / (avg_volume + p["eps"])
    raw_np = _map_daily_turnover_np(volume_ratio.to_numpy(dtype=np.float64), p)
    raw_turnover = pd.DataFrame(raw_np, index=vol.index, columns=vol.columns)
    raw_turnover = raw_turnover.where(vol.notna() & avg_volume.notna())

    # 原版 EMA 之后不再二次 clip（映射内部已 clip 到日频 [floor, cap]）。
    return raw_turnover.ewm(
        alpha=2.0 / (p["turnover_ema_bars"] + 1.0),
        adjust=False,
        ignore_na=True,
        min_periods=1,
    ).mean()


def _calc_cgo_np(
    close_np: np.ndarray,
    turnover_np: np.ndarray,
    count_np: np.ndarray,
    min_valid_bars: int,
    eps: float,
) -> np.ndarray:
    """Time-sequential, vectorized-across-symbols reference-price recursion.

    The recurrence is inherently sequential in time, but symbols are independent.
    Updating their state together avoids a Python loop for every bar *and* symbol.
    """
    n_rows, n_cols = close_np.shape
    out_np = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    prev_turnover = np.full(n_cols, np.nan, dtype=np.float64)
    prev_ref = np.full(n_cols, np.nan, dtype=np.float64)
    prev_price = np.full(n_cols, np.nan, dtype=np.float64)

    for row in range(n_rows):
        price = close_np[row].copy()
        price[(~np.isfinite(price)) | (price <= 0.0)] = np.nan
        turnover = turnover_np[row]

        if row == 0:
            ref_price = price.copy()
        else:
            applied_turnover = np.nan_to_num(prev_turnover, nan=0.0)
            applied_turnover = np.clip(applied_turnover, 0.0, 1.0)
            base_ref = np.where(np.isnan(prev_ref), prev_price, prev_ref)
            ref_price = base_ref * (1.0 - applied_turnover) + prev_price * applied_turnover
            ref_price = np.where(np.isnan(prev_price), base_ref, ref_price)

        valid = (np.isfinite(price) & np.isfinite(ref_price)
                 & (count_np[row] >= min_valid_bars))
        if valid.any():
            cgo = (price[valid] - ref_price[valid]) / (ref_price[valid] + eps)
            out_np[row, valid] = np.clip(cgo, -1.0, 1.0)

        prev_turnover = turnover
        prev_ref = ref_price
        prev_price = price

    return out_np


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64")

    turnover_np = _adaptive_turnover(volume, p).to_numpy(dtype=np.float64)
    # 环形缓冲内的有效 volume 计数（含当前 bar），与原版 volume_count 一致。
    count_np = (
        volume.notna()
        .rolling(p["turnover_window_bars"], min_periods=0)
        .sum()
        .to_numpy(dtype=np.float64)
    )
    close_np = close.to_numpy(dtype=np.float64)

    cgo_np = _calc_cgo_np(close_np, turnover_np, count_np, p["min_valid_bars"], p["eps"])
    cgo_bars = pd.DataFrame(cgo_np, index=close.index, columns=close.columns)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = cgo_bars.groupby(cgo_bars.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
