# ITER_NOTE / SEMANTIC_PLAN 见下。本文件是字段替换派生的**新谱系** add_factor：
# 原公式内核 cov/corr(index_close, close)（价格联动轴，两条谱系均已按纪律关闭）的
# 设计意图是"提取系统性暴露、押注系统性风险溢价"；被否定的只是价格轴载体。
# 本轮唯一概念变化 = 联动载体从价格轴换成流动性轴：
# corr(个币分钟成交额, 市场聚合分钟成交额) = Pástor–Stambaugh 流动性 beta 的 crypto 日内版。

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "liq",
    "hypothesis": (
        "非流动桶内，个币交易活动与市场级活动波的同步程度是一个慢变 unsigned 特征："
        "高联动 = 市场活跃时该币在场被交易（被关注/做市在场/定价有效），"
        "低联动 = 市场波动时该币无成交响应（neglect/死币/定价失效）。"
        "两条独立证据同向支持正号（高联动做多）："
        "(1) Pástor–Stambaugh 流动性风险溢价：流动性随市场同步失血的资产要求正溢价补偿；"
        "(2) 姊妹实验 corr(index_close, close) 价格轴 IS 段证据：高联动币跑赢"
        "（符号与 neglect 先验相反=质量/关注溢价，rankic -0.0104 对应负号实现）。"
        "价格轴教训已吸收：用 corr 不用 cov（剥离 turnover 水平尺度伪影），"
        "再对 dollar_volume_rank 中性化剥离残余流动性水平轴。"
    ),
    "change": (
        "新建因子：A=index_close -> 市场聚合分钟成交额（全截面 sum，1 维序列）；"
        "B=close -> 个币分钟成交额；统计量=corr（GP m2_corr 语义，clip，n>=5）；"
        "去掉 lag=2（原 lag 是 index->perp 价格传导口径，成交额联动无传导故事）；"
        "符号取正（不再负号）。其余管线逐行继承 corr 谱系："
        "w=90 尾盘分钟窗口、amihud high_0.8 mask、dollar_volume_rank 截面中性化、ts_decay(20)。"
    ),
    "expected": (
        "rankic +0.008~+0.020（姊妹价格轴 |IC| 0.0104，流动性轴信息更厚故取偏宽区间）；"
        "rankicir 1.5~3.0；ls_netret 0~0.15（decile-LS 天花板风险已知，"
        "cov 谱系教训：毛收益 <25% 的信号算术上到不了 0.20 净门）；"
        "turnover 0.05~0.15（decay20 + 慢变特征）；coverage >= 0.95；"
        "prod_corr 预期 < 0.6（最接近的库内因子是 dollar_volume_var 类自身离散度因子，"
        "共变结构与方差结构不同质；若落在 0.6~0.85 按 WARN 论证）。"
    ),
    "parent_iter": "corr 谱系 round-4（factor_mine_log 2026-08-17 REJECTED 条目）",
    "reasoning": (
        "corr 谱系关闭结论：纯价格联动轴薄（|IC| 0.0104）且已被生产 seed147_r12 覆盖"
        "（rho 0.659）。但四轮制图证明了两件事：(a) 联动类统计量在非流动桶内确有截面信息"
        "（cov 版 IC 0.0164/ICIR 2.25 过门，只是混了 price^2/sigma 轴且 LS 薄）；"
        "(b) 高联动=正溢价方向有 IS 实证。字段替换把同一'系统性暴露溢价'设计意图移到"
        "未被探索的流动性轴（semantic log 全量检索：activity_comovement 区域零实验，"
        "volume_instability 是自身 CV 不是市场共变），新身份、新 semantic_key、新 OOS 预算，"
        "不违反价格轴两条谱系的冻结承诺。"
    ),
    "is_result": (
        "REJECTED (STATISTICAL_REJECT, IS 2022~2024, delay=1): "
        "rankic +0.0405 PASS / rankicir 6.2838 PASS（CumSum 三年近直线，全研究 log 并列最厚 IC 资产）/ "
        "ls_netir -0.9520 FAIL / ls_netret -0.1420 FAIL / maxdd 0.4333 FAIL / "
        "2022 -3.2% / 2023 -8.8% / 2024 -28.6% 三年全负 FAIL；"
        "turnover 0.237 PASS / coverage 0.974 PASS / prod_corr 0.5125 PASS (basis_carry seed42601)。"
        "判决：假设方向被证实（正号=高联动关注/流动性风险溢价，delay0/1 几乎无差=慢信号），"
        "但 IC/payoff 口径脱钩第 13 次复现且为最极端形态——demeaned 分组非单调"
        "（组7 最优 / 组3 最毒 / 组0 居中 = 极端桶双头错序），decile-LS 毛收益仅 ~-1%/yr"
        "（净 -14.2% = 毛 + 成本拖累 ~13%/yr），零成本也不过门、翻号双号皆死。"
        "结构性失败非参数失败：mid-section 梯度资产在固定十分位 LS 引擎下无可救表达"
        "（按 IS 桶序重塑分数 = 全样本选择过拟合反模式，明确不做）。"
        "预注册 invalidation (b) 触发（LS 净 < 0.10）：谱系一轮关闭归档，"
        "OOS 预算 0/3 未消耗。联动轴三轮制图完成：价格 cov（薄+尾错序）、"
        "价格 corr（薄+rho0.66 被覆盖）、流动性 corr（厚 IC+尾错序不可变现）。"
    ),
}

SEMANTIC_PLAN: dict = {
    "event": {
        "id": "activity_comovement",
        "statement": "个币分钟成交额与市场聚合分钟成交额在尾盘 90min 窗口的时序联动度"
                     "（高=参与市场级活动波，低=neglect/死币；turnover 为 H5 T1 字段）",
    },
    "context": {
        "id": "liquidity_bucket",
        "statement": "仅在 amihud_illiq 截面 top 80%（剔除最流动 20%）的非流动桶内激活",
    },
    "qualities": [
        {
            "id": "intraday_structure",
            "statement": "信息来自日内最后 90 分钟的分钟级成交额共变结构，非日频聚合",
        }
    ],
    "direction": {
        "id": "premium",
        "statement": "非流动桶内高联动 = 被关注/做市在场/流动性风险暴露 -> 做多"
                     "（流动性风险溢价 + 关注溢价，两证据同向，符号由先验固定为正），IS 验证",
    },
    "output": {
        "id": "residualized",
        "statement": "对 dollar_volume_rank 逐日截面 OLS 残差化（剥离流动性规模轴）",
    },
    "mechanism": (
        "非流动币的活动同步性 = 关注度/做市覆盖/流动性风险暴露的复合代理；"
        "市场级活动波来时仍无成交响应的币是定价失效的 neglect 币，应跑输"
    ),
    "fields": ["turnover", "close"],
    "expected_horizon": "1d",
    "invalidation": (
        "|RankIC| < 0.008（= 流动性联动轴无截面 alpha，活动共变语义区域盖棺）；"
        "或 IC 保住但 decile-LS 净仍 < 0.10（= 复现'IC 真实但组合层不可变现'，"
        "归档组合层素材不再迭代）；或 prod_corr max >= 0.85（换皮）"
    ),
    "search_mode": "explore",
    "semantic_key": "activity_comovement|liquidity_bucket|intraday_structure|premium|residualized",
}

import gc
import os
from typing import Dict

import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_corr_mktturnover_turnover_amihud_high08_liqneut_w90_decay20",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "gp_corr_mktturnover_turnover_amihud_high08_liqneut_w90_decay20",
    "category": "liq",
    "formula": "ts_decay(cs_neutralize_liquidity(corr(A=mkt_turnover, B=turnover, w=90, sl=None, mask=amihud_illiq:high_0.8)), w=20)",
}

SETTING = {
    "data_needed": ["close", "turnover"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 35 * 1440,
}

EPS = 1e-8
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "4"))
WINDOW_BARS = 90          # 每日最后 90 根分钟 bar（sl=None -> 22:30~23:59）
MASK_QUANTILE = 0.8       # amihud_illiq:high_0.8 -> 保留 illiq 截面 top 80%
DECAY_WINDOW = 20         # ts_decay w=20 -> EMA alpha=2/(20+1)
MIN_PAIRS = 5             # GP m2_corr 的 n>=5 门槛
MIN_NEUTRALIZE_OBS = 3    # GP cs_neutralize 的 count>=3 门槛


def _chunk_columns(columns: pd.Index, chunk_size: int = CHUNK_SIZE):
    size = max(int(chunk_size), 1)
    for start in range(0, len(columns), size):
        yield columns[start:start + size]


def _align_to_utc_frame(frame: pd.DataFrame) -> pd.DataFrame:
    aligned = frame.copy()
    aligned.index = pd.DatetimeIndex(
        pd.to_datetime(aligned.index, utc=True, errors="raise")
    ).tz_convert(None)
    return aligned


def _cs_neutralize_liquidity(
    factor: pd.DataFrame, control: pd.DataFrame
) -> pd.DataFrame:
    """逐日截面 OLS 残差：factor = alpha + beta * control（GP cs_neutralize 语义）。"""
    y = factor.to_numpy(dtype=np.float64, copy=False)
    x = control.reindex(index=factor.index, columns=factor.columns).to_numpy(
        dtype=np.float64, copy=False
    )
    valid = np.isfinite(y) & np.isfinite(x)
    count = valid.sum(axis=1, keepdims=True)
    x_valid = np.where(valid, x, 0.0)
    y_valid = np.where(valid, y, 0.0)
    x_mean = x_valid.sum(axis=1, keepdims=True) / np.maximum(count, 1)
    y_mean = y_valid.sum(axis=1, keepdims=True) / np.maximum(count, 1)
    x_centered = np.where(valid, x - x_mean, 0.0)
    y_centered = np.where(valid, y - y_mean, 0.0)
    denominator = np.sum(x_centered * x_centered, axis=1, keepdims=True)
    beta = np.divide(
        np.sum(x_centered * y_centered, axis=1, keepdims=True),
        denominator,
        out=np.full_like(denominator, np.nan),
        where=denominator > EPS,
    )
    residual = y - (y_mean + beta * (x - x_mean))
    residual = np.where(
        valid & (count >= MIN_NEUTRALIZE_OBS) & np.isfinite(residual), residual, np.nan
    )
    return pd.DataFrame(residual, index=factor.index, columns=factor.columns)


def _ts_decay(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    """GP _ts_decay 语义：EMA alpha=2/(w+1)，因果，NaN 输入不更新状态。"""
    alpha = 2.0 / (window + 1.0)
    return frame.ewm(alpha=alpha, adjust=False, ignore_na=True).mean()


def calc_factor(data_ctx: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    raw_turnover = data_ctx["turnover"]
    columns = raw_turnover.columns
    source_index = pd.DatetimeIndex(
        pd.to_datetime(raw_turnover.index, utc=True, errors="raise")
    ).tz_convert(None)
    day_labels = source_index.normalize()

    # 每根 bar 在其 UTC 日内的倒序位置（1 = 当日最后一根），用于取每日最后 WINDOW_BARS 根。
    row_pos = pd.Series(np.arange(len(source_index)), index=source_index)
    pos_from_end = row_pos.groupby(day_labels).rank(ascending=False, method="first")
    in_window = pd.Series((pos_from_end <= WINDOW_BARS).to_numpy(), index=source_index)

    # ---------- 第一遍：日频聚合 + 市场聚合分钟成交额（分块累计，避免整矩阵复制） ----------
    # 市场聚合 = 全截面分钟成交额 sum（含个币自身；非流动币占市场总量份额极小，污染可忽略）。
    # 原始 sum 被 BTC 等主力币主导 = "市场级活动波"的载体，这正是所要的市场因子。
    daily_close_parts = []
    daily_turnover_parts = []
    mkt_minute = np.zeros(len(source_index), dtype=np.float64)
    for cols in _chunk_columns(columns):
        close = _align_to_utc_frame(data_ctx["close"].loc[:, cols])
        turnover = _align_to_utc_frame(data_ctx["turnover"].loc[:, cols])
        daily_close_parts.append(close.groupby(day_labels).last())
        daily_turnover_parts.append(turnover.groupby(day_labels).sum(min_count=1))
        mkt_minute += np.nansum(turnover.to_numpy(dtype=np.float64), axis=1)
        del close, turnover
        gc.collect()
    daily_close = pd.concat(daily_close_parts, axis=1).loc[:, columns]
    daily_turnover = pd.concat(daily_turnover_parts, axis=1).loc[:, columns]
    del daily_close_parts, daily_turnover_parts
    gc.collect()

    # amihud_illiq（GP data_loader 口径）：|日收益| / 日成交额 * 1e6
    daily_ret = daily_close.pct_change()
    amihud = daily_ret.abs() / (daily_turnover.where(daily_turnover > 0.0)) * 1e6

    # mask=amihud_illiq:high_0.8（GP _build_mask 语义）：逐日截面 rank，
    # rank_norm >= 1 - 0.8 即保留 illiq top 80%（剔除最流动 20%），NaN 排除。
    amihud_valid = np.isfinite(amihud)
    amihud_ranks = amihud.rank(axis=1, method="first", na_option="bottom")
    amihud_n_valid = amihud_valid.sum(axis=1).replace(0, np.nan)
    amihud_rank_norm = amihud_ranks.sub(1.0).div(amihud_n_valid - 1.0 + EPS, axis=0)
    day_mask = (amihud_rank_norm >= (1.0 - MASK_QUANTILE)) & amihud_valid

    # dollar_volume_rank（GP/派生字段口径）：log1p(shift(1) 后 30d 滚动均值成交额) 截面 pct rank
    turnover_lookback = daily_turnover.shift(1).rolling(30, min_periods=1).mean()
    log_dollar = np.log1p(turnover_lookback.where(turnover_lookback > 0.0))
    dollar_volume_rank = log_dollar.rank(axis=1, pct=True, method="average")
    del daily_close, daily_ret, amihud, amihud_ranks, turnover_lookback, log_dollar
    gc.collect()

    # ---------- 第二遍：窗口内 corr(mkt_turnover, turnover)，逐 chunk ----------
    # 数值说明：先减去当日最后一根值作锚点再算二阶矩（corr 对加性常数不变，
    # 实数意义下统计量完全等价，仅改善浮点精度）。
    # A = 市场聚合分钟成交额（全 chunk 共享 1 维序列）；B = 个币分钟成交额（无 lag）。
    day_codes = pd.factorize(day_labels, sort=True)[0]
    day_index = daily_turnover.index
    a_anchor = pd.Series(mkt_minute, index=source_index).groupby(day_labels).last().to_numpy()[day_codes]
    a_win_np = np.where(in_window.to_numpy(), mkt_minute - a_anchor, np.nan)[:, None]
    del mkt_minute, a_anchor
    daily_corr = pd.DataFrame(np.nan, index=day_index, columns=columns, dtype=np.float64)
    for cols in _chunk_columns(columns):
        turnover = _align_to_utc_frame(data_ctx["turnover"].loc[:, cols])
        b_anchor = turnover.groupby(day_labels).last().to_numpy(dtype=np.float64)[day_codes]
        b_win = pd.DataFrame(
            turnover.to_numpy(dtype=np.float64) - b_anchor,
            index=turnover.index, columns=cols,
        ).where(in_window, np.nan)
        del turnover, b_anchor
        a_col = pd.DataFrame(
            np.broadcast_to(a_win_np, (len(source_index), len(cols))),
            index=b_win.index, columns=cols,
        )
        valid = np.isfinite(a_col) & np.isfinite(b_win)
        a_valid = a_col.where(valid)
        b_valid = b_win.where(valid)
        n = valid.astype(np.float64).groupby(day_labels).sum()
        sum_a = a_valid.groupby(day_labels).sum(min_count=1)
        sum_b = b_valid.groupby(day_labels).sum(min_count=1)
        sum_ab = (a_valid * b_valid).groupby(day_labels).sum(min_count=1)
        sum_a2 = (a_valid * a_valid).groupby(day_labels).sum(min_count=1)
        sum_b2 = (b_valid * b_valid).groupby(day_labels).sum(min_count=1)
        del a_col, b_win, valid, a_valid, b_valid
        mean_a = sum_a / (n + EPS)
        mean_b = sum_b / (n + EPS)
        cov = sum_ab / (n + EPS) - mean_a * mean_b
        var_a = sum_a2 / (n + EPS) - mean_a * mean_a
        var_b = sum_b2 / (n + EPS) - mean_b * mean_b
        # GP m2_corr 语义：clip(cov / (sqrt(var_a*var_b) + eps), -1, 1)，n>=5；
        # 窗口全零成交的死币 var_b=0 -> corr=0（"无联动"的合法取值，非 NaN）。
        corr = cov / (np.sqrt((var_a * var_b).clip(lower=0.0)) + EPS)
        corr = corr.clip(-1.0, 1.0)
        corr = corr.where(n >= MIN_PAIRS)
        daily_corr.loc[corr.index, cols] = corr
        del n, sum_a, sum_b, sum_ab, sum_a2, sum_b2, mean_a, mean_b, cov, var_a, var_b, corr
        gc.collect()
    del a_win_np

    # mask 过滤（GP：mask 不满足 -> NaN）
    daily_corr = daily_corr.where(day_mask.reindex(daily_corr.index).fillna(False))
    del day_mask
    gc.collect()

    # ---------- 截面流动性中性化 -> ts_decay(20)（正号：高联动做多） ----------
    neutralized = _cs_neutralize_liquidity(daily_corr, dollar_volume_rank)
    del daily_corr, dollar_volume_rank
    gc.collect()
    factor_daily = _ts_decay(neutralized, DECAY_WINDOW)

    # 稀疏日决策输出：index = 当日 23:59 UTC decision bar（只含 <= 该时刻的数据）
    factor_daily.index = factor_daily.index + pd.Timedelta(hours=23, minutes=59)
    factor_daily = factor_daily.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    factor_daily = factor_daily.loc[:, columns]
    return factor_daily
