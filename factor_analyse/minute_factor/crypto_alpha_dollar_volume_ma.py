"""crypto_alpha_dollar_volume_ma — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_dollar_volume_ma.py（原 1 分钟线版本）。
公式: 美东 session(09:00–16:00 ET, 左闭) 内美元成交额日总量 → 20 session 日滚动
      均值 → 取负后做截面 pct rank → 5 session 日均值平滑。
可得性: session 最后一根 bar(15:55 ET) 落在同一 UTC 日，输出日 = 该 UTC 日；
      框架 D+1 开盘执行，无未来函数。原版末尾的 shift(1) 为分钟级回测可用性
      写法，由框架执行延迟覆盖，故去除。
字段映射: dollar_volume → quote_volume（同为美元成交额口径）；tradable_mask
      删除（引擎后置做宇宙掩码）；原环境变量 FACTOR_TARGET_TZ /
      FACTOR_SESSION_START / FACTOR_SESSION_END 默认值已固化进 params。
warmup: 原 (20+5)*1440 分钟 = 25 自然日 → 25 + 2 = 27；公式最少需
      20+5-1 = 24 个 session 日。
与原版的已知差异: 截面 rank / 平滑均在日频截面（axis=1）上进行（README 规则 5）；
      不再做 float32 存储转换（float64 精度为原版超集，无语义变化）。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_dollar_volume_ma",
    "author": "wesleywu",
    "level": "daily",
    "category": "liquidity",
    "description": "negative 20-session-day mean of US-session (09:00-16:00 ET) "
                   "dollar volume, cross-sectional pct rank smoothed over 5 days, "
                   "from 5m bars",
}

SETTING = {
    "data_needed": ["quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 27,
    "preprocessing": "none",
    "params": {
        "window_days": 20,
        "rank_smooth_days": 5,
        "target_tz": "America/New_York",
        "session_start": "09:00",
        "session_end": "16:00",
    },
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    qv = data_ctx["quote_volume"].astype("float64").clip(lower=0)
    qv_et = qv.copy()
    qv_et.index = qv.index.tz_localize("UTC").tz_convert(p["target_tz"])

    session = qv_et.between_time(p["session_start"], p["session_end"], inclusive="left")
    daily_qv = session.groupby(session.index.normalize()).sum()
    qv_ma = daily_qv.rolling(p["window_days"], min_periods=p["window_days"]).mean()
    factor_session = (-qv_ma).rank(axis=1, pct=True).rolling(
        p["rank_smooth_days"], min_periods=p["rank_smooth_days"]).mean()

    # 每个 ET session 日重新定日到其最后一根贡献 bar 所在的 UTC 日
    # （09:00-16:00 ET 落在同一 UTC 日）。
    last_bar_utc = (
        session.index.to_series().groupby(session.index.normalize()).max()
        .dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    factor_daily = factor_session.groupby(last_bar_utc).last()

    days = pd.DatetimeIndex(qv.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
