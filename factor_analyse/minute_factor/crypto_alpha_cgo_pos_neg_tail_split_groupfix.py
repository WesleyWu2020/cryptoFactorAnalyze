"""crypto_alpha_cgo_pos_neg_tail_split_groupfix — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_cgo_pos_neg_tail_split_groupfix.py（原 1 分钟
      线版本，numba 核；文件名虽含 pos_neg_tail_split，原版实现即朴素 CGO，如实复刻）。
公式: 15m bar（close last / volume sum）上的 CGO。每根 bar 用
      volume / rolling_mean(volume, 60d=5760 bar, min 10d=960 bar) 映射自适应换手率
      turnover = 0.03/96 + 0.08/96 * tanh((ratio-1)/2)，经 2 日（192 bar）EMA 后
      clip 到 [0.01/96, 0.25/96]；参考价递推 ref = ref_prev*(1-t_prev) + price_prev*t_prev，
      cgo = clip((price - ref)/(ref + eps), -1, 1)，要求窗口内有效 volume >= 960 bar。
可得性: 逐 15m bar 连续计算（递推只用 <= 当前 bar 数据），取每日最后一根 15m bar
      的值作为日 D 因子值；框架 D+1 开盘执行，无未来函数。原版无 shift 广播。
字段映射: close/volume 直接使用本地 5m klines 同名字段；原版 FACTOR_CHUNK_SIZE/
      FACTOR_MAX_WORKING_MB 为纯性能开关，本版直接整表计算，未固化。
与原版的已知差异:
      - numba 核改写为 numpy：换手率链路（环形缓冲均值 + EMA + clip）用
        rolling/ewm 向量化（ema 对应 ewm(adjust=False, ignore_na=True)，NaN 行
        不更新状态，与原版一致）；参考价递推为逐列纯 numpy 循环，语义逐行一致。
      - 重采样约定由 right/right 改为 left/left：5m 源分辨率下 left/left 的
        15m bin 聚合的墙钟区间与原版 1m right/right bin 相同（仅 bar 边界 1 分钟
        相位差），且保证日 D 的末根 bar 不含日 D+1 数据（right/right 会混入
        D+1 00:00 那根 5m bar，构成未来函数）。
      - 原版输入输出 float32，本版 float64，数值差在浮点容忍内。
warmup_bars 说明: 原 WARMUP_BARS=(60+2+2)*1440 分钟=64 自然日；最长回看链为
      60d 换手窗口 + 2d EMA，ceil(64)+2=66 自然日。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_cgo_pos_neg_tail_split_groupfix",
    "author": "wesleywu",
    "level": "daily",
    "category": "behavior",
    "description": "CGO with volume-ratio adaptive turnover (60d window, 2d EMA, "
                   "tanh map) on 15m bars resampled from 5m, end-of-day value",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 66,
    "preprocessing": "none",
    "params": {
        "agg_freq": "15min",
        "bars_per_day": 96,
        "turnover_window_bars": 5760,
        "turnover_ema_bars": 192,
        "min_valid_bars": 960,
        "base_rate_per_bar": 0.03 / 96,
        "sensitivity_per_bar": 0.08 / 96,
        "turnover_floor_per_bar": 0.01 / 96,
        "turnover_cap_per_bar": 0.25 / 96,
        "eps": 1e-12,
    },
    "factor_direction": 1,
}


def _resample_bars(df: pd.DataFrame, method: str, freq: str) -> pd.DataFrame:
    # left/left：5m 分辨率下与原版 1m right/right 聚合同一墙钟区间（见 docstring）。
    resampler = df.resample(freq, origin="epoch", label="left", closed="left")
    if method == "last":
        return resampler.last()
    if method == "sum":
        out = resampler.sum()
        counts = resampler.count()
        return out.where(counts > 0)
    raise ValueError("unsupported resample method: %s" % method)


def _adaptive_turnover(volume_15m: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Vectorized ring-buffer mean + tanh map + EMA + clip (matches the numba kernel)."""
    vol = volume_15m.to_numpy(dtype=np.float64, copy=True)
    vol = np.where(np.isfinite(vol), np.maximum(vol, 0.0), np.nan)
    vol = pd.DataFrame(vol, index=volume_15m.index, columns=volume_15m.columns)

    avg_volume = vol.rolling(p["turnover_window_bars"], min_periods=p["min_valid_bars"]).mean()
    volume_ratio = vol / (avg_volume + p["eps"])
    raw_turnover = p["base_rate_per_bar"] + p["sensitivity_per_bar"] * np.tanh(
        (volume_ratio - 1.0) / 2.0)
    raw_turnover = raw_turnover.where(vol.notna() & avg_volume.notna())

    ema = raw_turnover.ewm(
        alpha=2.0 / (p["turnover_ema_bars"] + 1.0),
        adjust=False,
        ignore_na=True,
        min_periods=1,
    ).mean()
    return ema.clip(lower=p["turnover_floor_per_bar"], upper=p["turnover_cap_per_bar"])


def _calc_cgo_np(
    close_np: np.ndarray,
    turnover_np: np.ndarray,
    count_np: np.ndarray,
    min_valid_bars: int,
    eps: float,
) -> np.ndarray:
    """Per-column sequential reference-price recursion (verbatim semantics of the kernel)."""
    n_rows, n_cols = close_np.shape
    out_np = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    for col in range(n_cols):
        prev_turnover = np.nan
        prev_ref = np.nan
        prev_price = np.nan

        for row in range(n_rows):
            price = close_np[row, col]
            if not np.isfinite(price) or price <= 0.0:
                price = np.nan

            turnover = turnover_np[row, col]

            if row == 0:
                ref_price = price
            else:
                applied_turnover = prev_turnover
                if np.isnan(applied_turnover):
                    applied_turnover = 0.0
                elif applied_turnover < 0.0:
                    applied_turnover = 0.0
                elif applied_turnover > 1.0:
                    applied_turnover = 1.0

                base_ref = prev_ref
                if np.isnan(base_ref):
                    base_ref = prev_price

                ref_price = base_ref * (1.0 - applied_turnover) + prev_price * applied_turnover
                if np.isnan(prev_price):
                    ref_price = base_ref

            if (np.isfinite(price) and np.isfinite(ref_price)
                    and count_np[row, col] >= min_valid_bars):
                cgo = (price - ref_price) / (ref_price + eps)
                if cgo < -1.0:
                    cgo = -1.0
                elif cgo > 1.0:
                    cgo = 1.0
                out_np[row, col] = cgo

            prev_turnover = turnover
            prev_ref = ref_price
            prev_price = price

    return out_np


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close_15m = _resample_bars(data_ctx["close"].astype("float64"), "last", p["agg_freq"])
    volume_15m = _resample_bars(data_ctx["volume"].astype("float64"), "sum", p["agg_freq"])

    turnover_np = _adaptive_turnover(volume_15m, p).to_numpy(dtype=np.float64)
    # 环形缓冲内的有效 volume 计数（含当前 bar），与原版 volume_count 一致。
    count_np = (
        volume_15m.notna()
        .rolling(p["turnover_window_bars"], min_periods=0)
        .sum()
        .to_numpy(dtype=np.float64)
    )
    close_np = close_15m.to_numpy(dtype=np.float64)

    cgo_np = _calc_cgo_np(close_np, turnover_np, count_np, p["min_valid_bars"], p["eps"])
    cgo_15m = pd.DataFrame(cgo_np, index=close_15m.index, columns=close_15m.columns)

    days = pd.DatetimeIndex(close_15m.index.normalize().unique(), name="date")
    factor = cgo_15m.groupby(cgo_15m.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
