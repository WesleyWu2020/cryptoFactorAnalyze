import os

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "chase_flow", "statement": "主动买盘美元额中成交于上涨分钟（returns_1m>0）的占比，20d 均值=追涨盘结构"},
    "context":   {"id": "-", "statement": "-"},
    "qualities": [
        {"id": "persistence", "statement": "20d 均值的慢变行为特征，非单日脉冲"},
    ],
    "direction": {"id": "premium", "statement": "动量追逐盘溢价：固定符号空高追涨占比（追逐盘拥挤=错误定价）多高逢跌买入占比（逆向盘），无方向预测"},
    "output":    {"id": "rank", "statement": "截面 rank 打分"},
    "mechanism": "C1 量的是买盘'多少'，本因子量'何时'：追涨盘（上涨分钟抢买）=动量追逐型散户，"
                 "其拥挤意味着价格被追逐性需求推高而非价值发现，未来截面跑输；"
                 "逢跌买入占比高=逆向/左侧资金，定价更有效。returns_1m 与 taker 流的分钟级时点对齐"
                 "是本轮新增字段带来的独有维度。目标兼修家族 2026 弱窗：震荡市里追逐盘被反复收割，"
                 "chase 空头应比水平热度空头更抗震荡（机制不依赖趋势 regime，非择时）。",
    "fields":    ["taker_buy_quote_volume", "returns_1m", "close"],
    "expected_horizon": "1d",
    "invalidation": "(1) 原始 RankIC > 0.01（高追涨占比未来跑赢，先验反，转翻转检验）；"
                    "(2) ls_netir < 0.5；"
                    "(3) prod_corr >= 0.6（与 C1/热度类 GP 同源）；"
                    "(4) turnover > 0.25；"
                    "(5) coverage < 0.9；"
                    "(6) 2026 ls_netret 仍明显为负（修 2026 弱窗的附带目标未达成，不单独判废但记录）",
    "search_mode": "explore",
    "semantic_key": "chase_flow|-|persistence|premium|rank",
}

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "orderflow",
    "parent_factor_id": None,
    "semantic_mutation": None,
    "hypothesis": "追涨盘占比高的币=动量追逐盘拥挤=错误定价，空之。与 C1 的正交性来源："
                  "C1 用买盘美元额的趋势（多少），chase 用买盘与价格方向的分钟级对齐（何时）——"
                  "一个币可以买盘放量但主要在跌时买（逆向），也可以量平但全在涨时追（追逐）。",
    "change": "新因子。chase_daily = sum(taker_buy_qv | returns_1m>0)/sum(taker_buy_qv) 日聚合；"
              "chase20 = rolling_mean(chase_daily,20)；factor=-(rank(chase20)-0.5)，shift(1) 广播。",
    "expected": "|RankIC| 0.01~0.02, ls_netir 0.5~1.1, turnover 0.05~0.15, coverage>0.9, "
                "prod_corr<0.6（与 C1 的互相关也是观察点）。",
    "result": "REJECTED (REDUNDANCY_REJECT): prod_corr=0.8355 vs gp_auto_20260608_080001_seed427_r23——"
              "流的时点维度('何时买')同样已被库内收割。且原始 RankIC=-0.0099 符号与先验相反"
              "(高追涨占比截面跑赢, 但 |IC|<0.01 很弱), ls_netir=0.54/净+7.4%, 2026 -12.9% "
              "是家族最差 2026——修 2026 弱窗的目标完全未达成。六图: IC 负但 ls 净正=组合/IC 背离; "
              "demeaned 组8 -1.8 独输且非单调, 无干净结构。结论: 流的'多少'(C1)库内一半、"
              "'结构'(C1c)库内大半、'何时'(E1 ρ0.84)库内几乎全有——taker 流信息面挖尽。"
              "2026 弱窗是该资产的 regime 属性, 按纪律属组合层问题, 因子层不可修。",
}


TYPE = "regular"

CHASE_DAYS = 20
MINUTES_PER_DAY = 1440
WARMUP_BARS = (CHASE_DAYS + 10) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_chase_flow_premium_20d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "chase_flow_premium",
    "category": "orderflow",
}

SETTING = {
    "data_needed": ["taker_buy_quote_volume", "close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    taker = data_ctx["taker_buy_quote_volume"]
    close = data_ctx["close"]
    ret1m = data_ctx.get("returns_1m")
    if ret1m is None:
        ret1m = close.pct_change(fill_method=None)
    day = close.index.normalize()

    # 分块做分钟级日聚合（内存控制）：追涨盘额与总买盘额
    chase_parts, taker_parts = [], []
    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        taker_c = taker.loc[:, cols].clip(lower=0)
        chase_parts.append(
            taker_c.where(ret1m.loc[:, cols] > 0, 0.0).groupby(day).sum()
        )
        taker_parts.append(taker_c.groupby(day).sum())

    chase_daily = pd.concat(chase_parts, axis=1)[close.columns]
    taker_daily = pd.concat(taker_parts, axis=1)[close.columns]
    del chase_parts, taker_parts

    # event chase_flow: 上涨分钟买盘占比，20d 均值（慢变行为特征）
    chase_ratio = chase_daily / (taker_daily + EPS)
    chase20 = chase_ratio.rolling(CHASE_DAYS, min_periods=CHASE_DAYS).mean()

    # direction premium: 空高追涨占比（追逐盘拥挤）多低追涨占比（逢跌逆向盘），固定符号
    factor_daily = -(chase20.rank(axis=1, pct=True) - 0.5)
    factor_daily = factor_daily.shift(1)  # 只用已完成交易日

    # 分块广播回分钟级
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        part = factor_daily[cols].reindex(day)
        part.index = close.index
        factor.loc[:, cols] = part.astype(np.float32)

    return factor.replace([np.inf, -np.inf], np.nan)
