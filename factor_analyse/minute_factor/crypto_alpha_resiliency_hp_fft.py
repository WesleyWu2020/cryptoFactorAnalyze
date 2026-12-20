"""crypto_alpha_resiliency_hp_fft — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_resiliency_hp_fft.py（原 1 分钟线版本）。
公式: 5m close 重采样为日收盘（UTC 自然日 last，close<=0 置 NaN），对 log 价格做
      240 个有效观测的滚动窗口（最少 90 个）HP 滤波（lambda=40000，分离周期项），
      对周期项做 FFT，resiliency = mean_{k=1..D/2} 2*|Z_k/D|*(k/D)，
      factor = -resiliency（OUTPUT_ALPHA_DIRECTION=long 默认口径：恢复速度慢=值大）。
可得性: 日 D 因子值只用 <= 日 D 的日收盘；原版 USE_PREVIOUS_DAY=1 的 shift(1) 是
      分钟级回测的可用性写法，日频框架 D+1 开盘执行已天然覆盖，故去除。
字段映射: close 直接使用本地 5m klines 同名字段；原环境变量 FACTOR_WINDOW_DAYS/
      FACTOR_MIN_OBS_DAYS/FACTOR_HP_LAMBDA/FACTOR_TARGET_TZ 等已固化进 params
      （取原版默认值，未调参）。
与原版的已知差异:
      - 原版按列分块（CHUNK_SIZE=8）调用，本版直接向量化逐列循环，语义一致。
      - 原版输出 float32 分钟广播矩阵；本版输出日频宽表（float64），数值口径一致。
      - HP 求解优先 scipy.linalg.solveh_banded（本环境 scipy 1.18.1 可用），
        保留原版的 dense numpy 兜底分支。
warmup_bars 说明: 原 WARMUP_BARS=(240+2)*1440 分钟=242 自然日；最长回看链为
      240 个有效日观测，ceil(242*1440/1440)+2=244 自然日，写足 244。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_resiliency_hp_fft",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "negative HP-filter FFT recovery-speed resiliency "
                   "(240d window, 90d min obs, lambda=40000) from daily closes "
                   "resampled from 5m bars",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 244,
    "preprocessing": "none",
    "params": {
        "window_days": 240,
        "min_obs_days": 90,
        "hp_lambda": 40000.0,
        "target_tz": "UTC",
        "output_alpha_direction": "long",
    },
    "factor_direction": 1,
}


def _safe_daily_close(close_tz: pd.DataFrame) -> pd.DataFrame:
    close = close_tz.replace([np.inf, -np.inf], np.nan)
    close = close.where(close > 0)
    return close.resample("1D", origin="epoch", label="left", closed="left").last()


def _hp_cycle(y: np.ndarray, lamb: float) -> np.ndarray:
    """Hodrick-Prescott temporary component z_t = p_t - q_t (verbatim from the original)."""
    y = np.asarray(y, dtype=np.float64)
    n = y.size

    if n == 0:
        return y
    if n < 3 or not np.isfinite(lamb) or lamb <= 0:
        return y - np.nanmean(y)

    if n == 3:
        diag0 = np.ones(n, dtype=np.float64) + lamb * np.array([1.0, 4.0, 1.0])
        off1 = lamb * np.array([-2.0, -2.0], dtype=np.float64)
    else:
        diag0 = np.ones(n, dtype=np.float64) + lamb * np.r_[
            1.0,
            5.0,
            np.repeat(6.0, n - 4),
            5.0,
            1.0,
        ]
        off1 = lamb * np.r_[
            -2.0,
            np.repeat(-4.0, n - 3),
            -2.0,
        ]

    off2 = lamb * np.ones(n - 2, dtype=np.float64)

    try:
        from scipy.linalg import solveh_banded

        ab = np.zeros((3, n), dtype=np.float64)
        ab[2, :] = diag0
        ab[1, 1:] = off1
        ab[0, 2:] = off2
        trend = solveh_banded(ab, y, lower=False, check_finite=False)
    except Exception:
        a = np.diag(diag0)
        a += np.diag(off1, k=1) + np.diag(off1, k=-1)
        a += np.diag(off2, k=2) + np.diag(off2, k=-2)
        trend = np.linalg.solve(a, y)

    return y - trend


def _resiliency_from_cycle(cycle: np.ndarray) -> float:
    """Raw resiliency: mean_{k=1..floor(D/2)} 2*|Z_k/D|*(k/D) (verbatim from the original)."""
    x = np.asarray(cycle, dtype=np.float64)
    x = x[np.isfinite(x)]

    d = x.size
    half = d // 2
    if half < 1:
        return np.nan

    x = x - np.mean(x)
    spectrum = np.fft.fft(x) / d
    k = np.arange(1, half + 1, dtype=np.float64)
    amplitude = np.abs(spectrum[1:half + 1])
    frequency = k / d

    return float(np.mean(2.0 * amplitude * frequency))


def _rolling_resiliency(log_price: pd.Series, p: dict) -> pd.Series:
    """Causal rolling resiliency: each day uses only prices available through that day."""
    out = pd.Series(np.nan, index=log_price.index, dtype=np.float64)

    s = log_price.replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty or len(s) < p["min_obs_days"]:
        return out

    values = s.to_numpy(dtype=np.float64)
    idx = s.index

    for end in range(p["min_obs_days"] - 1, len(values)):
        start = max(0, end + 1 - p["window_days"])
        if end - start + 1 < p["min_obs_days"]:
            continue

        window = values[start:end + 1]
        if not np.all(np.isfinite(window)):
            continue

        cycle = _hp_cycle(window, p["hp_lambda"])
        out.loc[idx[end]] = _resiliency_from_cycle(cycle)

    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")

    close_tz = close.copy()
    close_tz.index = close.index.tz_localize("UTC").tz_convert(p["target_tz"])
    daily_close = _safe_daily_close(close_tz)

    # 定日：每个 session 日（target_tz 自然日）的指标归属于其最后一根贡献 bar
    # 所在的 UTC 日；target_tz="UTC" 时即当日，无偏移。
    last_bar_utc = (
        close_tz.index.to_series().groupby(close_tz.index.normalize()).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    daily_close.index = pd.DatetimeIndex(daily_close.index.map(last_bar_utc))
    daily_close = daily_close.loc[daily_close.index.notna()]

    raw_daily = pd.DataFrame(
        index=daily_close.index,
        columns=daily_close.columns,
        dtype=np.float64,
    )
    for col in daily_close.columns:
        log_price = np.log(daily_close[col])
        raw_daily.loc[:, col] = _rolling_resiliency(log_price, p)

    if p["output_alpha_direction"].lower() == "raw":
        factor_daily = raw_daily
    else:
        factor_daily = -raw_daily

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
