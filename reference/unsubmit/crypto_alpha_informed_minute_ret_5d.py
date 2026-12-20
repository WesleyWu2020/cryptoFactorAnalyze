import os

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "volume_surge", "statement": "日内分钟级放量：当日成交额 top 20% 的分钟为知情交易窗口"},
    "context":   None,
    "qualities": [
        {"id": "intraday_structure", "statement": "信号来自日内分钟结构（量在哪一分钟、价格怎么走），日频聚合会压平这层信息"},
        {"id": "persistence", "statement": "5d 滚动均值平滑，要求知情流向持续而非单日噪声，同时压换手"},
    ],
    "direction": {"id": "continuation", "statement": "知情分钟涨幅高 -> 做多，低 -> 做空（尾部惯性市先验 + 知情交易足迹）"},
    "output":    {"id": "rank", "statement": "截面 rank 打分（引擎层截面处理）"},
    "mechanism": "放量分钟是知情/主力 execution 的足迹：散户均匀交易、知情者集中交易。"
                 "日内 top 成交额分钟的净方向 = 知情资金当日净流向。前 10 轮失败全部发生在"
                 "日频聚合实现层（毛 edge 上界 7~13%/yr 六次复现），分钟结构是未被压平的信息维度。",
    "fields":    ["close", "turnover"],
    "expected_horizon": "1d",
    "invalidation": "(1) |RankIC| < 0.01（知情交易延续假说被否定，记 STATISTICAL_REJECT）；"
                    "(2) RankIC 显著为负（A 股式反转结构，direction 错误，单独记录不直接追翻号）；"
                    "(3) turnover > 0.5（5d 平滑压换手设计失败）；"
                    "(4) prod_corr >= 0.85（与库内 pvc/mom 族无增量，记 REDUNDANCY_REJECT）；"
                    "(5) delay0/delay1 |IC| 衰减比 > 3x（半衰期 <1d，日频口径不可捕捉）",
    "search_mode": "explore",
    "semantic_key": "volume_surge|-|intraday_structure+persistence|continuation|rank",
}

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "pvc",
    "hypothesis": "轨迹审查四问：前 10 轮 10/10 都是日频聚合实现层，毛 edge 上界 7~13%/yr "
                  "六次复现——问题在实现层不在信号有无。分钟结构是词表新维度（本轮新增 "
                  "intraday_structure 词条）。机制：知情交易集中在放量分钟，top-20% 成交额"
                  "分钟的净方向是知情资金净流向；continuation 方向有三源互证的尾部惯性先验。",
    "change": "新建因子：对每日每币，取当日 1440 分钟中成交额 top 20% 分钟的对数收益和 "
              "（smart_lr），5d 滚动均值，shift(1) 后广播到分钟 index。T1 数据（close+turnover），"
              "无外部字段。",
    "expected": "|RankIC| 0.012~0.035, |RankICIR| > 2, turnover 0.15~0.40（5d 平滑）, "
                "coverage > 0.6, ls_netret_ann 0.05~0.25（分钟结构若含新信息应接近日频上界"
                "或突破）, prod_corr < 0.6（日内结构与库内日频 GP 因子构造方式不同源）。",
    "search_mode": "explore",
    "result": "REJECTED (STATISTICAL_REJECT, 方向否定+第七次成本墙): RankIC=-0.0150 "
              "(invalidation#2 触发: continuation 方向在全截面被否定), |RankICIR|=2.25 PASS, "
              "coverage=0.994 PASS, prod_corr=0.399 PASS; 但 ls_netret_ann=-7.9%, maxdd=0.395, "
              "turnover=0.573 超设计目标 0.5 (invalidation#3 部分触发)。delay0/delay1 |IC| "
              "0.0252/0.0150=1.68x (invalidation#5 未触发, 分钟信号耐 delay, 与 taker FOMO 的 "
              "3x+ 衰减不同)。六图解剖: IC CumSum 全程单调下行=稳定的反向截面关系; 但 demeaned "
              "组9 +1.6 强正、组0 仅 -0.1、中段无序——负 IC 来自中段倒置, alpha 在顶部尾部延续, "
              "第七次复现'尾部延续+中段撕裂'结构; 翻号无用(翻号=做反尾部结构)。结论: 分钟级 "
              "知情流向信息真实且耐 delay, 但毛 edge ~8%/yr 仍落在日频上界内, 全截面 rank 表达 "
              "不可行; 该信息若再利用应作顶部尾部事件过滤而非全截面打分。",
}


TYPE = "regular"

MINUTES_PER_DAY = 1440
TOP_PCT = 80          # 成交额 top 20% 分钟 = 80 分位以上
SMOOTH_DAYS = 5
WARMUP_BARS = (SMOOTH_DAYS + 2) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))

META = {
    "factor_name": "crypto_alpha_informed_minute_ret_5d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "informed_minute_ret",
    "category": "pvc",
}

SETTING = {
    "data_needed": ["close", "turnover"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _calc_chunk(close: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    """日内 top-20% 成交额分钟的对数收益和（smart_lr），5d 平滑，shift(1) 广播。"""
    idx = close.index
    day = idx.normalize()
    # 只保留完整日（评估切片末日可能只有一根 bar，如 2026-07-01 00:00）
    counts = day.value_counts().sort_index()
    full_days = counts[counts == MINUTES_PER_DAY].index
    keep = day.isin(full_days)
    close = close.loc[keep]
    turnover = turnover.loc[keep]
    idx = close.index
    day = idx.normalize()
    day_index = full_days
    n_days = len(day_index)
    usable = n_days * MINUTES_PER_DAY

    C = close.values[:usable].reshape(n_days, MINUTES_PER_DAY, -1).astype(np.float32)
    A = turnover.values[:usable].reshape(n_days, MINUTES_PER_DAY, -1).astype(np.float32)

    # 日内分钟对数收益（分钟 1..1439；当日第一分钟无前收盘，丢弃）
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(C[:, 1:, :] / C[:, :-1, :]).astype(np.float32)
    a = A[:, 1:, :]

    a_valid = np.isfinite(a) & (a > 0)
    valid = np.isfinite(lr) & a_valid
    lr = np.where(valid, lr, 0.0)

    # 每（日, 币）成交额 80 分位阈值；全天无成交 -> NaN
    a_pos = np.where(a_valid, a, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            thr = np.nanpercentile(a_pos, TOP_PCT, axis=1)  # (D, N)
    a_sum = np.where(np.isfinite(a), a, 0.0).sum(axis=1)

    informed = valid & (a >= thr[:, None, :])
    smart = np.where(informed, lr, 0.0).sum(axis=1)  # (D, N)
    smart = np.where(a_sum > 0, smart, np.nan)

    daily = pd.DataFrame(smart, index=day_index, columns=close.columns)
    fac_daily = daily.rolling(SMOOTH_DAYS, min_periods=3).mean().shift(1)

    factor = fac_daily.reindex(day)
    factor.index = idx
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    turnover = data_ctx["turnover"]

    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(close.loc[:, cols], turnover.loc[:, cols])

    return factor
