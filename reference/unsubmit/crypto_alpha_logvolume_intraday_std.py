import os

import numpy as np
import pandas as pd


ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "hypothesis": "iter7 的 20 日 Amihud 已实现 maxdd<25%、换手极低（0.027），但 ls_netret 仅 2.5%、ls_netir 仅 0.17，年度收益不稳定。延长至 60 日，平滑流动性冲击的短期噪声，有望提升 IR、年化收益和年度一致性。",
    "change": "Amihud 滚动窗口从 20 日延长至 60 日。",
    "expected": "|RankIC|>0.01, |RankICIR|>2, ls_netir>1, ls_netret_ann>0.2, turnover<1, coverage>0.6, maxdd<0.25, 2022-2026 每年 ls_netret>0。",
    "parent_iter": 7,
    "parent_result": "REJECTED: |RankIC|=-0.0253, |RankICIR|=4.00, ls_netir=0.17, ls_netret_ann=2.5%, maxdd=24.9%, turnover=0.027; 2023/2024 为正，2022/2025/2026 为负。IC 和 maxdd 已达标，但收益幅度不足。",
    "result": "REJECTED: |RankIC|=-0.0178, |RankICIR|=2.80, ls_netir=0.02, ls_netret_ann=0.3%, maxdd=24.3%, turnover=0.012; 2023/2024 为正，2022/2025/2026 为负。长窗口进一步稀释收益，Amihud 路径无法达到接受门槛。",
}

TYPE = "regular"

WINDOW_DAYS = 60
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = "15min"
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_logvolume_intraday_std",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "logvolume_intraday_std",
    "category": "liquidity",
}

SETTING = {
    "data_needed": ["volume", "close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _calc_chunk(volume: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    signal_volume = volume.clip(lower=0).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).sum()

    signal_close = close.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()
    ret_15min = signal_close.pct_change(fill_method=None)

    # Amihud-like 价格冲击：单位成交量引起的价格变动
    amihud_15min = ret_15min.abs() / (signal_volume + EPS)
    amihud_daily = amihud_15min.groupby(amihud_15min.index.normalize()).mean()
    log_amihud_daily = np.log(amihud_daily.where(amihud_daily > 0))

    # 高 Amihud = 非流动性溢价 = 未来跑输；取负号使高因子对应低 Amihud（高收益资产）
    factor_daily = (-log_amihud_daily).rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean().shift(1)

    factor = factor_daily.reindex(volume.index.normalize())
    factor.index = volume.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volume = data_ctx["volume"]
    close = data_ctx["close"]
    factor = pd.DataFrame(index=volume.index, columns=volume.columns, dtype=np.float32)

    for cols in _chunk_columns(list(volume.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(volume.loc[:, cols], close.loc[:, cols])

    return factor
