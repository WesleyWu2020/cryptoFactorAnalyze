import os

import numpy as np
import pandas as pd


ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "hypothesis": "40 日窗口过度平滑，|RankIC| 从 0.0135 掉到 0.0087，损失大于稳定性收益。20 日窗口已非常接近过门（|RankICIR|=1.869）。尝试更短的 10 日窗口，捕捉更及时的散户/机构结构变化，可能提升 IC 幅度并维持 IR。",
    "change": "WINDOW_DAYS 从 40 改为 10，其余构造不变。",
    "expected": "|RankIC|>0.01, |RankICIR|>2, ls_netir>1, ls_netret_ann>0.2, turnover<1, coverage>0.6, maxdd<0.25, 2022-2026 每年 ls_netret>0。",
    "parent_iter": 3,
    "parent_result": "REJECTED: |RankIC|=0.0087, |RankICIR|=1.17, ls_netir=1.51, ls_netret_ann=20.05%, maxdd=15.3%, turnover=0.024; 长窗口稀释信号，IC 跌破门槛。",
    "result": "ACCEPTED→改判 REDUNDANCY_REJECT (2026-08-11 补跑 prod-corr): 统计门槛全 PASS "
              "(|RankIC|=0.0174, |RankICIR|=2.44, ls_netir=1.60, ls_netret_ann=21.35%, turnover=0.063, "
              "coverage=0.764, maxdd=13.55%, 2022-2026 每年 ls_netret>0, 六图为 13 轮最健康形态), "
              "但 prod_corr max|rho|=0.9673 vs gp_auto_20260604_121002_seed384_r45 >= 0.85 直接拒——"
              "T2 单笔均额特征不是空白, GP 库已用同一信息源挖到同构因子, 有 alpha 但无 production 增量。"
              "教训: 提'T2 无人做'假设前先跑 prod-corr, GP 库的数据覆盖比名义分层(T1/T2/T3)更广。",
}

TYPE = "regular"

WINDOW_DAYS = 10
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = "15min"
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_avg_trade_size",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "avg_trade_size",
    "category": "liquidity",
}

SETTING = {
    "data_needed": ["quote_volume", "trade_count"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _calc_chunk(quote_volume: pd.DataFrame, trade_count: pd.DataFrame) -> pd.DataFrame:
    qv = quote_volume.clip(lower=0).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).sum()
    tc = trade_count.clip(lower=0).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).sum()

    avg_trade_size = qv / (tc + EPS)
    log_avg = np.log(avg_trade_size.where(avg_trade_size > 0))

    daily_signal = log_avg.groupby(log_avg.index.normalize()).mean()
    factor_daily = (-daily_signal).rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean().shift(1)

    factor = factor_daily.reindex(quote_volume.index.normalize())
    factor.index = quote_volume.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    qv = data_ctx["quote_volume"]
    tc = data_ctx["trade_count"]
    factor = pd.DataFrame(index=qv.index, columns=qv.columns, dtype=np.float32)

    for cols in _chunk_columns(list(qv.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(qv.loc[:, cols], tc.loc[:, cols])

    return factor
