"""crypto_alpha_skewed_deviation_return — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_skewed_deviation_return.py（原 1 分钟线
      版本，"偏锋涨跌幅"反向因子）。
公式: 信号 bar 对数收益 r（5m 网格，跨日边界连续 diff）；每根 bar 截面上
      涨/跌币分别减去同方向均值得偏离度（r==0 记 0）；截面偏离度三阶矩
      m3>0（且 m2>0、有效币数>=5）的 bar 为"动量时刻"；动量时刻偏离度按
      美东日历日求和，取过去 30 个美东日的样本标准差（ddof=1），输出取负。
可得性: 原版将 std(values[i-30:i]) 赋给美东日 i（数据截至美东日 i-1 末），
      日频框架下按"信号日 = 最后数据日"重新定日：美东日 D 的日聚合最后一根
      bar 落在 UTC 日 D+1（23:55 ET ≈ 03:55/04:55 UTC），故美东日序列映射
      到 UTC 日历 +1 天后再做 30 日滚动 std，无额外 shift，无未来函数。
字段映射: close 直接使用本地 5m klines 同名字段；原版 close/closes/mark_close
      回退与 tradable_mask/tradables/listed_mask 掩码按改造规则删除（引擎后置
      掩码）；FACTOR_* 环境变量默认值固化进 params。
已知差异: 原版把 1m 重采样到 3min 信号 bar（默认 SIGNAL_FREQ=3min）；本地
      5m 网格无法忠实重采样出 3min bin，改用原生 5m bar 作信号 bar（与
      USE_SESSION_ONLY=0 默认一致，全天 bar 均参与）；float64 替代 float32。
warmup: 原 (30+2)*1440 分钟 = 32 自然日 → ceil(32)+2 = 34 天（30 个美东日
      聚合 + 边界缓冲，34 天充足）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_skewed_deviation_return",
    "author": "chatgpt",
    "level": "daily",
    "category": "intraday_reversal",
    "description": "negative 30d std of daily sums of cross-sectional "
                   "direction-deviation returns gated by positive skew bars, "
                   "ET-day aggregation re-dated to UTC, from 5m bars",
}

SETTING = {
    "data_needed": ["close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 34,
    "preprocessing": "none",
    "params": {
        "window_days": 30,
        "target_tz": "America/New_York",
        "min_cs_assets": 5,
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")

    log_close = np.log(close.where(close > 0))
    ret = log_close.diff()
    valid = ret.notna()

    pos_dev = ret.sub(ret.where(ret > 0).mean(axis=1), axis=0).where(ret > 0)
    neg_dev = ret.sub(ret.where(ret < 0).mean(axis=1), axis=0).where(ret < 0)
    deviation = pos_dev.combine_first(neg_dev)
    deviation = deviation.mask((ret == 0) & valid, 0.0)

    valid_count = deviation.notna().sum(axis=1)
    centered = deviation.sub(deviation.mean(axis=1), axis=0)
    m2 = (centered ** 2).mean(axis=1)
    m3 = (centered ** 3).mean(axis=1)
    momentum_bar = (valid_count >= p["min_cs_assets"]) & (m2 > 0) & (m3 > 0)

    bar_day_et = ret.index.tz_localize("UTC").tz_convert(p["target_tz"]).normalize()
    daily_et = deviation.where(momentum_bar, axis=0).fillna(0.0).groupby(bar_day_et).sum()

    # 重新定日：美东日 D 的最后一根 bar 落在 UTC 日 D+1
    utc_index = (
        daily_et.index.tz_convert("UTC").normalize() + pd.Timedelta(days=1)
    ).tz_localize(None)
    daily_utc = daily_et.set_axis(utc_index)

    factor_daily = -daily_utc.rolling(
        p["window_days"], min_periods=p["window_days"]).std()

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
