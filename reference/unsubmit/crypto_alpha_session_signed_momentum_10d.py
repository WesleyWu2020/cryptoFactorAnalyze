import os

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "large_move", "statement": "日内价格位移本身，但按发生的 session 拆开记账"},
    "context":   {"id": "session", "statement": "亚洲时段(00-08 UTC) vs 美国时段(13-21 UTC)，知情资金集中在美盘"},
    "qualities": [
        {"id": "persistence", "statement": "10d 滚动累计 session 签名收益，滤掉单日噪声时段异动"},
    ],
    "direction": {"id": "continuation", "statement": "美盘驱动的位移延续（知情交易），亚盘驱动的位移反转（散户噪声）"},
    "output":    {"id": "rank", "statement": "截面 rank 打分"},
    "mechanism": "日频 close-to-close 把位移发生的时段压平了：同样 +3%，发生在美盘（机构/知情"
                 "参与高峰）与发生在亚盘（散户/流动性薄）信息含量完全不同。session 签名收益 "
                 "ret_us - ret_asia 把'知情资金驱动的位移'与'噪声时段位移'分开记账：前者延续、"
                 "后者均值回归，两者相减即同时做多知情延续、做空噪声脉冲。这是 factor-families.md"
                 "标注的'知情交易时段差异'族，库内 GP 日频因子无法表达（日内分布不可见）。",
    "fields":    ["close"],
    "expected_horizon": "1d",
    "invalidation": "(1) |RankIC| < 0.01（时段差异假说被否定）；"
                    "(2) prod_corr vs mom 族 GP >= 0.85（session 拆分退化为裸动量换皮）；"
                    "(3) turnover > 0.5（10d 滚动未压住房顶）；"
                    "(4) delay0/delay1 IC 衰减比 > 3x（session 信息半衰期 <1d，日频口径不可捕捉）",
    "search_mode": "explore",
    "semantic_key": "large_move|session|persistence|continuation|rank",
}

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "mom",
    "hypothesis": "用户指令下沉分钟级：前 10 轮全是日频聚合构造，日内分布信息（位移发生的时段）"
                  "被压平；session 词条 10 轮未用，factor-families.md 明标'知情交易时段差异'族。"
                  "机制与库内日频动量正交：同样是动量，按时段拆开后只保留知情时段分量、反转噪声"
                  "时段分量。延续方向站先验正确侧（尾部惯性），10d 滚动压换手绕成本墙。",
    "change": "新建分钟级因子：1m log return 按 session 掩码分组（亚盘 00-08 UTC / 美盘 13-21 UTC），"
              "每日 session 收益 = 时段内 log ret 求和；签名收益 = ret_us - ret_asia；10d 滚动求和，"
              "shift(1) 后广播到分钟。只用 close。",
    "expected": "|RankIC| 0.015~0.035, |RankICIR| > 2.5, turnover 0.15~0.35, coverage > 0.6, "
                "ls_netret_ann 0.05~0.20（诚实预期：毛 edge 上界 7~13%/yr 已六次复现，本轮赌的是"
                "时段拆分能扩大毛 edge 而非绕开它）, prod_corr vs mom 族预期 0.3~0.6，"
                ">= 0.85 按 REDUNDANCY_REJECT 记。",
    "result": "REJECTED (STATISTICAL_REJECT, 假说被杀死而非口径错配): RankIC=-0.0002(≈0), delay=0 也仅 "
              "0.0033——不是半衰期问题,是截面预测力不存在; prod_corr=0.217(确实是新信息维度,非动量"
              "换皮), coverage=0.99, turnover=0.449(高于设计预期但仍 PASS); ls_netret_ann=-8.0%, "
              "maxdd=0.51。IC CumSum 揭示本质: 2022~2023 稳定为正(+8), 2024 起持续反转回吐至 0——"
              "session 签名收益的截面方向是 regime 变量而非稳定规律。结论: 时段差异是真实存在的"
              "信息层(正交性确认), 但不承载稳定截面 alpha, 疑似为市场级时序现象(BTC 层面)而非"
              "个股截面现象; session 分支一轮关闭。",
}


TYPE = "regular"

ROLL_DAYS = 10
ASIA_HOURS = (0, 8)   # 00:00-08:00 UTC ≈ 08:00-16:00 CST
US_HOURS = (13, 21)   # 13:00-21:00 UTC ≈ 09:00-17:00 ET
MINUTES_PER_DAY = 1440
WARMUP_BARS = (ROLL_DAYS + 2) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))

META = {
    "factor_name": "crypto_alpha_session_signed_momentum_10d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "session_signed_momentum",
    "category": "mom",
}

SETTING = {
    "data_needed": ["close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _calc_chunk(close: pd.DataFrame) -> pd.DataFrame:
    logret = np.log(close).diff()

    # context session: 1m 收益按时段掩码拆开
    hour = close.index.hour
    asia_mask = (hour >= ASIA_HOURS[0]) & (hour < ASIA_HOURS[1])
    us_mask = (hour >= US_HOURS[0]) & (hour < US_HOURS[1])

    lr_asia = logret.loc[asia_mask]
    lr_us = logret.loc[us_mask]
    ret_asia = lr_asia.groupby(lr_asia.index.normalize()).sum()
    ret_us = lr_us.groupby(lr_us.index.normalize()).sum()

    # session 签名收益：美盘分量（延续）减亚盘分量（反转），10d 滚动累计
    days = ret_asia.index.union(ret_us.index)
    signed = ret_us.reindex(days).fillna(0.0) - ret_asia.reindex(days).fillna(0.0)
    factor_daily = signed.rolling(ROLL_DAYS, min_periods=ROLL_DAYS).sum().shift(1)

    day = close.index.normalize()
    factor = factor_daily.reindex(day)
    factor.index = close.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(close.loc[:, cols])

    return factor
