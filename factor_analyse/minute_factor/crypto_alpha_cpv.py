"""crypto_alpha_cpv — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_cpv.py（原 1 分钟线版本；原
      META.factor_name 为 cpv_preemption_cdpdv_v，按规范改为文件名）。
公式: X = volume.diff(1).shift(1)，Y = close.diff(1)；在滚动 4800 分钟窗口内
      按 (dV+,dP+)/(dV-,dP-) 正贡献、(dV+,dP-)/(dV-,dP+) 负贡献四象限分别计算
      条件 Pearson 相关系数（min_obs=30，方差 <= 1e-12 视为无效），每个截面对
      各象限 corr 做横截面 z-score 后按符号累加得 cdpdv，最终输出 = -cdpdv。
可得性: 逐 5m bar 连续计算（rolling 窗口仅含 <= t 数据），取每日最后一根
      bar（23:55）的值作为日 D 因子值；框架 D+1 开盘执行，无未来函数。
字段映射: close / volume 直接使用本地 5m klines 同名字段；tradable_mask 删除
      （引擎后置做宇宙掩码）；原版无环境变量，window=4800 分钟折算为 960 根
      5m bar 固化进 params，min_obs=30 保持原计数口径（30 根 5m bar 内有效
      象限观测数）。
warmup: 原 4850 分钟 → ceil(4850/1440) = 4 → 4 + 2 = 6 自然日；公式最长链 =
      960 根 bar 窗口（3.33 日）+ diff/shift 2 根 bar。
与原版的已知差异: (1) 原版为内存做的时间轴分块（chunk_size=30000 + 前向多切
      window 初始化）去除，直接在完整矩阵上滚动计算，数值等价；(2) 原版 float32
      存储转换去除，全程 float64；(3) 横截面 z-score 基于 ctx 全部列（引擎随后
      再按宇宙掩码）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_cpv",
    "author": "root",
    "level": "daily",
    "category": "microstructure",
    "description": "CPV preemption: negative sum of signed cross-sectional z-scores "
                   "of quadrant-conditional rolling corr(dVolume_lag, dClose), "
                   "end-of-day value from 5m bars",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 6,
    "preprocessing": "none",
    "params": {
        "window_bars": 960,
        "min_obs": 30,
        "var_floor": 1e-12,
    },
    "factor_direction": 1,
}

_QUADRANT_MASKS = (
    (lambda x, y: (x >= 0) & (y > 0), 1.0),   # dV+ & dP+
    (lambda x, y: (x < 0) & (y < 0), 1.0),    # dV- & dP-
    (lambda x, y: (x >= 0) & (y < 0), -1.0),  # dV+ & dP-
    (lambda x, y: (x < 0) & (y > 0), -1.0),   # dV- & dP+
)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    volume = data_ctx["volume"].astype("float64")

    x = volume.diff(1).shift(1)
    y = close.diff(1)
    window = p["window_bars"]
    min_obs = p["min_obs"]
    var_floor = p["var_floor"]

    raw_cdpdv = pd.DataFrame(0.0, index=x.index, columns=x.columns)
    for mask_fn, sign in _QUADRANT_MASKS:
        valid_mask = mask_fn(x, y) & x.notna() & y.notna()

        n = valid_mask.astype("float64").rolling(window, min_periods=min_obs).sum()

        x_m = x.where(valid_mask)
        sum_x = x_m.rolling(window, min_periods=min_obs).sum()
        sum_x2 = (x_m ** 2).rolling(window, min_periods=min_obs).sum()
        var_x = sum_x2 - (sum_x ** 2) / n
        var_x = var_x.where(var_x > var_floor)

        y_m = y.where(valid_mask)
        sum_y = y_m.rolling(window, min_periods=min_obs).sum()
        sum_y2 = (y_m ** 2).rolling(window, min_periods=min_obs).sum()
        var_y = sum_y2 - (sum_y ** 2) / n
        var_y = var_y.where(var_y > var_floor)

        denom = np.sqrt(var_x * var_y)
        sum_xy = (x_m * y_m).rolling(window, min_periods=min_obs).sum()
        cov = sum_xy - (sum_x * sum_y) / n
        corr = (cov / denom).clip(-1.0, 1.0)

        mean = corr.mean(axis=1)
        std = corr.std(axis=1)
        std = std.where(std > var_floor)
        zscore = corr.sub(mean, axis=0).div(std, axis=0)

        if sign > 0:
            raw_cdpdv = raw_cdpdv + zscore
        else:
            raw_cdpdv = raw_cdpdv - zscore

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = (-raw_cdpdv).groupby(raw_cdpdv.index.normalize()).last().reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
