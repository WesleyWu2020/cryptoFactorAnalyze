"""crypto_alpha_gp_quote_volume_decay_001 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_gp_quote_volume_decay_001.py（原 1 分钟线版本）。
公式: -(ts_decay(mean(A=quote_volume, w=60, sl=0.5, mask=open:none), w=10))：
      每个 UTC 日按 slice 0.5 居中取 60 分钟窗口（5m 口径 12 根 bar，约
      11:25–12:25）求 quote_volume 均值，再对日度序列做 alpha=2/11 的因果
      EMA（ts_decay），最后取负。
可得性: 日 D 指标只用日 D 窗口内数据，输出日 = D；框架 D+1 开盘执行。
      原版结尾的 daily_factor.shift(1) 广播到分钟是分钟级回测的可用性写法，
      按 README 规则 1 去除。
字段映射: quote_volume 直接使用本地 5m klines 同名字段；原版 data_needed 中的
      close/open 仅对应 mask=open:none，而原版实现并未实际启用掩码，故不再声明。
已知差异: 窗口按 5m 根数对齐（12 根覆盖 11:25–12:25，原 1m 为 60 根
      11:29–12:28）；全程 float64（原版 float32）；ts_decay 的 NaN 语义逐行
      复刻（NaN 输入沿用上一 EMA 状态，首个有效值重启）。
warmup: 原 warmup_bars=20*1440 分钟 = 20 自然日 -> ceil(20)+2 = 22 天
      （ts_decay 为 EMA 无硬性收敛窗口，最长链路即原版设定的 20 日缓冲）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_quote_volume_decay_001",
    "author": "wesleywu",
    "level": "daily",
    "category": "gp",
    "description": "negative ts_decay(10d) of mid-day (slice 0.5) 60min quote_volume "
                   "mean per UTC day, from 5m bars",
}

SETTING = {
    "data_needed": ["quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 22,
    "preprocessing": "none",
    "params": {
        "window_minutes": 60,
        "slice_value": 0.5,
        "decay_window": 10,
    },
    "factor_direction": 1,
}


def _window_bounds(n_rows: int, window: int, slice_value: float | None) -> tuple[int, int]:
    window = min(int(window), int(n_rows))
    if window <= 0:
        return 0, 0
    if slice_value is None:
        return n_rows - window, n_rows
    center = int(float(slice_value) * max(n_rows - 1, 0))
    half = window // 2
    start = max(0, center - half)
    end = min(n_rows, start + window)
    if end == n_rows:
        start = max(0, n_rows - window)
    return start, end


def _ts_decay(values: np.ndarray, window: int) -> np.ndarray:
    """Causal EMA with alpha=2/(w+1); NaN input carries the previous state and
    the first valid observation restarts it. Row-wise replica of the original."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if values.shape[0] == 0:
        return out
    alpha = 2.0 / (float(window) + 1.0)
    ema = values[0].astype(np.float64, copy=True)
    out[0] = ema
    for i in range(1, values.shape[0]):
        valid = np.isfinite(values[i])
        ema_valid = np.isfinite(ema)
        ema = np.where(
            valid,
            np.where(ema_valid, alpha * values[i] + (1.0 - alpha) * ema, values[i]),
            ema,
        )
        out[i] = ema
    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    qv = data_ctx["quote_volume"].astype("float64")
    columns = qv.columns
    days = pd.DatetimeIndex(qv.index.normalize().unique(), name="date")
    n_days = len(days)
    # ctx 网格为完整日历（每天 bars_per_day 根，框架已校验），可按天 reshape。
    bars_per_day = len(qv.index) // n_days

    window_bars = max(int(p["window_minutes"]) // 5, 1)
    start, end = _window_bounds(bars_per_day, window_bars, p["slice_value"])

    arr = qv.to_numpy(dtype=np.float64, copy=False).reshape(n_days, bars_per_day, len(columns))
    win = arr[:, start:end, :]
    count = np.isfinite(win).sum(axis=1)
    summed = np.where(np.isfinite(win), win, 0.0).sum(axis=1)
    daily_mean = np.where(count > 0, summed / np.maximum(count, 1), np.nan)

    daily_factor = -_ts_decay(daily_mean, int(p["decay_window"]))
    factor = pd.DataFrame(daily_factor, index=days, columns=columns)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
