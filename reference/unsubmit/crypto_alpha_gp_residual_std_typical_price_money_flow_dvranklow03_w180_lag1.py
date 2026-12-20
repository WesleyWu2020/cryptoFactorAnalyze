# ITER_NOTE / SEMANTIC_PLAN 见下。本文件是 round-1（add_factor 建档）：
# 目的不是直接挖矿迭代，而是对用户给定 GP 公式做相关性门控体检
# （cs_neutralize_liquidity(residual_std(typical_price, money_flow, w=180, mask=dollar_volume_rank:low_0.3, lag=1))）。
#
# GP 语义锚点（已与 common/gp/minute_gp_system/engines/unified_v2 源码核对，round-2 修正版）：
#   · 数据布局 (P, N_IND, M, S) = (日, 字段, 分钟, 币种)（evaluate_population_base, evaluator.py:821）
#   · money_flow = typical_price * volume（indicators.py，slot 19）
#   · residual_std(A,B)：窗口内被 mask 保留的分钟上对 A~B 做 OLS，取残差总体 std
#     （m2_residual_std, operators.py:209；无 n>=5 门槛，slope = cov/(var_b+eps)）
#   · w=180, sl=None：每日最后 180 根分钟 bar（20:59~23:59 UTC），按位置取窗口容忍缺 bar
#     （_compute_slice_bounds, evaluator.py:84）
#   · mask=dollar_volume_rank:low_0.3：GP _build_mask（evaluator.py:99）对 (P, W, S) 沿
#     **axis=1 = 窗口内分钟轴** 逐 (日, 币) rank，保留 rank_norm <= 0.3 的分钟 ——
#     即 mask 选的是"窗口内的分钟"，不是"截面上的币"！dollar_volume_rank 是日频字段
#     （CROSS_PERIOD_INDICATOR_NAMES，日内常数），并列时 argsort 保持位置序 ->
#     实际效果 = 保留每个窗口的前 ~30% 分钟（180 根中的前 54 根），所有币种都有值。
#     round-1 曾错误实现为"逐日截面只留流动性最低 30% 的币"（coverage 0.30），
#     与 GP 引擎原生重建（coverage ~0.90）不符，本轮修正。
#   · lag=1：B=money_flow 在窗口切片内 roll(+1)，窗口首根置 NaN（evaluator.py:932，
#     xp.roll(axis=1) + 首 bar NaN；与日内 shift(1) 的差别仅在窗口第一根）
#   · cs_neutralize_liquidity：逐日截面对 dollar_volume_rank（日频 pct rank）做 OLS 取残差（count>=3）

ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "factor_family": "vol",
    "hypothesis": (
        "round-1 的 Python 复现把 mask=dollar_volume_rank:low_0.3 误实现为截面币种过滤"
        "（coverage 0.30、|RankIC|=0.0003），与 GP 引擎原生重建（coverage 0.896、"
        "delay=0 RankIC 0.0376）不符。核对 evaluator.py 后确认 _build_mask 沿窗口分钟轴 rank："
        "mask 选分钟不选币。按 GP 真实语义修正后，因子应对齐 notebook 重建结果。"
    ),
    "change": (
        "两点实现修正（同一 op：对齐 GP 实现语义）："
        "1) mask 从'逐日截面留低流动 30% 币'改为'窗口内按 mask 字段 rank 分钟、留最低 30% 分钟'"
        "（日频常数字段并列 -> 位置序，等价保留窗口前 54 根分钟）；"
        "2) lag=1 从'日内 shift(1)'改为'窗口内 roll(+1) 且窗口首根置 NaN'。"
        "去掉截面币种过滤后不再有 day_mask 步骤；residual_std 去掉 MIN_PAIRS=2 门槛改 n>=1。"
    ),
    "expected": (
        "coverage 0.30 -> ~0.90；delay=0 RankIC 应接近 notebook 的 0.037（全样本口径）；"
        "delay=1（主评估）预计衰减。prod_corr 重新计算，预期仍 < 0.6。"
    ),
    "parent_iter": 1,
    "reasoning": (
        "round-1 的失败归类应从 STATISTICAL_REJECT 修正为 IMPLEMENTATION_INVALID："
        "实现口径偏离公式语义，不能算作对 hypothesis 的否定。本轮只做实现对齐，不改公式。"
    ),
    "old_param": "mask=截面币种过滤(low_0.3), lag=日内shift(1)",
    "new_param": "mask=窗口内分钟过滤(low_0.3), lag=窗口内roll(+1)首根NaN",
    "semantic_mutation": (
        "path_noisy|liquidity_bucket|intraday_structure|premium|residualized"
        " -> path_noisy|-|intraday_structure|premium|residualized"
        "（GP 语义下 mask 不做截面流动性分桶，context 维度不实存，属实现认知修正而非假设变更）"
    ),
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "path_noisy", "statement": "尾盘价格路径中存在资金流无法解释的残差噪声"},
    "context": {"id": "-", "statement": "无截面状态条件（mask 字段为日频常数，GP 语义下退化为窗口内位置过滤）"},
    "qualities": [{"id": "intraday_structure", "statement": "信息来自日内分钟级残差结构而非日频聚合"}],
    "direction": {"id": "premium", "statement": "残差噪声水平作为 unsigned 截面特征，符号由 IS RankIC 实证确定"},
    "output": {"id": "residualized", "statement": "对流动性（dollar_volume_rank）截面残差化后的分数"},
    "mechanism": (
        "尾盘窗口前段（约 20:59~21:52 UTC）价格噪声中不可被资金流解释的部分，"
        "剔除非流动性水平后，可能反映噪声交易/彩票需求的截面差异"
    ),
    "fields": ["high", "low", "close", "volume", "turnover"],
    "expected_horizon": "1d",
    "invalidation": "prod_corr max|rho| >= 0.85（与库内因子换皮）或 IS |RankIC| <= 0.01",
    "search_mode": "explore",
    "semantic_key": "path_noisy|-|intraday_structure|premium|residualized",
}

import gc
import os
from typing import Dict

import numpy as np
import pandas as pd


TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_residual_std_typical_price_money_flow_dvranklow03_w180_lag1",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "gp_residual_std_typical_price_money_flow_dvranklow03_w180_lag1_liqneut",
    "category": "gp",
    "formula": "cs_neutralize_liquidity(residual_std(A=typical_price, B=money_flow, w=180, sl=None, mask=dollar_volume_rank:low_0.3, lag=1))",
}

SETTING = {
    "data_needed": ["close", "high", "low", "volume", "turnover"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 35 * 1440,
}

EPS = 1e-8
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "4"))
WINDOW_BARS = 180         # 每日最后 180 根分钟 bar（sl=None -> 20:59~23:59 UTC）
B_LAG = 1                 # lag=1：B=money_flow 在窗口内 roll(+1)，窗口首根置 NaN
MASK_QUANTILE = 0.3       # dollar_volume_rank:low_0.3 -> 窗口内按 mask 字段 rank 最低 30% 的分钟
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


def calc_factor(data_ctx: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    raw_close = data_ctx["close"]
    columns = raw_close.columns
    source_index = pd.DatetimeIndex(
        pd.to_datetime(raw_close.index, utc=True, errors="raise")
    ).tz_convert(None)
    day_labels = source_index.normalize()

    # 每根 bar 在其 UTC 日内的倒序位置（1 = 当日最后一根），用于取每日最后 WINDOW_BARS 根。
    # 与 GP _compute_slice_bounds(sl=None) 一致：按位置取窗口（容忍缺 bar），不是按时刻切。
    row_pos = pd.Series(np.arange(len(source_index)), index=source_index)
    pos_from_end = row_pos.groupby(day_labels).rank(ascending=False, method="first")
    in_window = pd.Series((pos_from_end <= WINDOW_BARS).to_numpy(), index=source_index)
    # 窗口内的第一根 bar（用于 GP roll 语义：roll 后窗口首根置 NaN）
    first_window_bar = pd.Series((pos_from_end == WINDOW_BARS).to_numpy(), index=source_index)

    # ---------- 第一遍：日频成交额 -> dollar_volume_rank（mask 字段 + 中性化控制变量） ----------
    daily_turnover_parts = []
    for cols in _chunk_columns(columns):
        turnover = _align_to_utc_frame(data_ctx["turnover"].loc[:, cols])
        daily_turnover_parts.append(turnover.groupby(day_labels).sum(min_count=1))
        del turnover
        gc.collect()
    daily_turnover = pd.concat(daily_turnover_parts, axis=1).loc[:, columns]
    del daily_turnover_parts
    gc.collect()

    # dollar_volume_rank（GP/派生字段口径）：log1p(shift(1) 后 30d 滚动均值成交额) 截面 pct rank
    turnover_lookback = daily_turnover.shift(1).rolling(30, min_periods=1).mean()
    log_dollar = np.log1p(turnover_lookback.where(turnover_lookback > 0.0))
    dollar_volume_rank = log_dollar.rank(axis=1, pct=True, method="average")
    del daily_turnover, turnover_lookback, log_dollar
    gc.collect()

    # ---------- 第二遍：窗口内 residual_std(typical_price, roll(money_flow,1))，逐 chunk ----------
    daily_raw = pd.DataFrame(
        np.nan, index=dollar_volume_rank.index, columns=columns, dtype=np.float64
    )
    for cols in _chunk_columns(columns):
        high = _align_to_utc_frame(data_ctx["high"].loc[:, cols])
        low = _align_to_utc_frame(data_ctx["low"].loc[:, cols])
        close = _align_to_utc_frame(data_ctx["close"].loc[:, cols])
        volume = _align_to_utc_frame(data_ctx["volume"].loc[:, cols])
        typical_price = (high + low + close) / 3.0
        money_flow = typical_price * volume
        del high, low, close, volume
        gc.collect()

        # A = typical_price 窗口内值
        a_win = typical_price.where(in_window, np.nan)
        del typical_price
        # B = money_flow 窗口内 roll(+1)：日内 shift(1) 后把窗口首根置 NaN
        # （等价 GP 对窗口切片 xp.roll(+1, axis=1) 并置首根 NaN；窗口外 NaN 天然填补）
        b_win = money_flow.groupby(day_labels).shift(B_LAG)
        del money_flow
        b_win = b_win.where(~first_window_bar, np.nan).where(in_window, np.nan)
        gc.collect()

        # mask=dollar_volume_rank:low_0.3（GP _build_mask 语义）：逐 (日, 币) 对窗口内
        # 分钟按 mask 字段值 rank（method='first' 并列取位置序，对齐 argsort 并列行为），
        # rank_norm = rank0 / (n_valid - 1 + eps)，保留 rank_norm <= 0.3 的分钟，NaN 排除。
        dvr_min = dollar_volume_rank.loc[:, cols].reindex(day_labels)
        dvr_min.index = source_index
        mf_win = dvr_min.where(in_window, np.nan)
        del dvr_min
        ranks = mf_win.groupby(day_labels).rank(method="first", na_option="keep") - 1.0
        n_valid = mf_win.notna().groupby(day_labels).sum().reindex(day_labels)
        n_valid.index = source_index
        rank_norm = ranks.div(n_valid - 1.0 + EPS)
        mask_min = (rank_norm <= MASK_QUANTILE) & mf_win.notna()
        del mf_win, ranks, n_valid, rank_norm
        gc.collect()

        valid = mask_min & np.isfinite(a_win) & np.isfinite(b_win)
        del mask_min
        a_valid = a_win.where(valid)
        b_valid = b_win.where(valid)
        del a_win, b_win
        n = valid.astype(np.float64).groupby(day_labels).sum()
        sum_a = a_valid.groupby(day_labels).sum(min_count=1)
        sum_b = b_valid.groupby(day_labels).sum(min_count=1)
        sum_aa = (a_valid * a_valid).groupby(day_labels).sum(min_count=1)
        sum_ab = (a_valid * b_valid).groupby(day_labels).sum(min_count=1)
        sum_bb = (b_valid * b_valid).groupby(day_labels).sum(min_count=1)
        del valid, a_valid, b_valid
        gc.collect()

        mean_a = sum_a / (n + EPS)
        mean_b = sum_b / (n + EPS)
        var_a = sum_aa / (n + EPS) - mean_a * mean_a
        var_b = sum_bb / (n + EPS) - mean_b * mean_b
        cov = sum_ab / (n + EPS) - mean_a * mean_b
        del sum_a, sum_b, sum_aa, sum_ab, sum_bb, mean_a, mean_b
        # GP m2_residual_std：slope = cov/(var_b+eps)，残差总体 std（无 n>=5 门槛）。
        # OLS（含截距）总体矩恒等式：E[resid^2] = var_a - slope*cov
        slope = cov / (var_b + EPS)
        resid_var = (var_a - slope * cov).clip(lower=0.0)
        resid_std = np.sqrt(resid_var)
        resid_std = resid_std.where(n >= 1)
        daily_raw.loc[resid_std.index, cols] = resid_std
        del n, var_a, var_b, cov, slope, resid_var, resid_std
        gc.collect()

    # ---------- 截面流动性中性化 ----------
    neutralized = _cs_neutralize_liquidity(daily_raw, dollar_volume_rank)
    del daily_raw, dollar_volume_rank
    gc.collect()

    # 稀疏日决策输出：index = 当日 23:59 UTC decision bar（只含 <= 该时刻的数据）
    neutralized.index = neutralized.index + pd.Timedelta(hours=23, minutes=59)
    neutralized = neutralized.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return neutralized.loc[:, columns]
