"""Smart-money footprint accumulation gap (raw 5m -> daily, rb=3).

Batch batch_smartmoney_20261009. Economic idea: informed traders execute
when their information advantage is largest, leaving footprints on
high-information-intensity bars. Intensity per bar is proxied by
S_i = |r_i| / sqrt(q_i) (within-bar log return over sqrt quote volume):
large price move per unit liquidity consumed is the signature of
information-driven trading. Taking the day's top-20% S bars as the
smart-money subset, the relative execution price of informed activity
is Q = VWAP_smart / VWAP_all. When smart money transacted below the
day's volume-weighted average (gap = log(VWAP_all/VWAP_smart) > 0), it
is consistent with patient informed accumulation at relatively low
prices; pre-registered prediction: persistent accumulation-footprint
coins outperform over the next 3 days (direction=+1, 20d mean).

Competing explanation (pre-registered, not a sign-flip retest): gap>0
can also mark informed distribution into late-day weakness; the
A-share smart-money literature transfers the accumulation direction,
and this market's validity is exactly what the IS test decides.

Score = mean20(gap_D) with min_periods=15; a coin-day needs >=240 valid
bars (of 288) and >=10 smart bars. Signal available after D 23:59:59.999
UTC; executed D+1 00:00 open; held 3 days; 5 groups; IS 2024-2025.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "知情交易在高信息强度 bar（|r|/√q 大）上留下足迹；若这些 bar 的 VWAP 低于全日 "
                  "VWAP（gap>0），与低位吸筹一致，20d 持续的吸筹足迹币未来 3 日跑赢（direction=+1）。"
                  "竞争解释：gap>0 = 知情出货砸出低位 / 抛售尾声，方向相反或同号（尾声反弹）不可由本"
                  "候选区分，事前登记不翻号重测。",
    "change": "新建因子：raw 5m 全日矩阵；S_i=|log(close/open)|/sqrt(q_i)；每日取 S top 20% bar 为聪明钱"
              "子集（要求 ≥10 bar）；gap_D = log(VWAP_all) - log(VWAP_smart)；score = 20d rolling mean"
              "（min_periods=15）。币日需 ≥240 有效 bar。",
    "expected": "gap 20d 均值高的币（持续低位吸筹足迹）3 日 next-open 收益为正；gap 低（高位出货足迹）"
                "跑输。对照（DIAGNOSTIC_ONLY）：taker 家族相关性门控（零标签）、n_day_momentum 相关性门控。",
    "factor_family": "microstructure",
    "evidence_plan_ref": "outputs/factor_mine_smartmoney_20261009/evidence_plan.json#ep_smartmoney_rb3_20261009_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, wrong_sign) 2026-10-09: rb=3 IS RankIC -0.0342 (t=-3.28, "
                 "rank t=-4.90) 与事前 +1 显著相反；gross 年化 -23.6% 同为负（非成本磨损，磨损分支不触发）；"
                 "trading_net 年化 -31.8%/sharpe -1.94/maxdd 0.57/turnover 0.21。按规则不翻号、不跑 OOS；"
                 "反向裸翻号 gross maxdd≈0.478 亦超 0.25 硬门，本代理双向关闭。带符号足迹变体留作新批次事前登记。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "informed_execution",
              "statement": "高信息强度 bar（S=|r|/√q top 20%）上的成交，作为知情交易足迹的代理"},
    "context": {"id": "accumulation_vs_distribution",
                "statement": "知情 bar 的成交价位相对全日 VWAP 的位置（吸筹在低位 / 出货在高位）"},
    "qualities": [{"id": "persistence", "statement": "20d 持续出现的足迹才构成状态，单日足迹噪声大"}],
    "direction": {"id": "continuation",
                  "statement": "持续低位吸筹足迹 → 知情需求未兑现，未来 3 日延续（+）；高位出货足迹 → 跑输"},
    "output": {"id": "mean", "statement": "20d rolling mean of daily gap，连续分数，每日截面排序"},
    "mechanism": "知情交易者选择信息优势最大的时刻成交，其足迹 bar 的信息强度高；足迹成交价低于全日"
                 "VWAP 说明知情买单以被动/耐心方式在低位成交（吸筹未推价），未来价格向知情方向重估。"
                 "区别于 taker 家族（测流量方向与强度，不测知情成交的价位位置），区别于 vwap_basis 家族"
                 "（收盘价 vs VWAP 价差，无 bar 信息强度选择）。",
    "fields": ["open", "close", "quote_volume"],
    "expected_horizon": "3d",
    "invalidation": "gap 与未来收益负相关（wrong-sign）→ A 股先验不转移，本代理记拒，不翻号；"
                    "gap 与 taker 家族或 reversal 家族逐日 rank 相关 ≥0.85 → 冗余拒绝。",
    "search_mode": "explore",
    "semantic_key": "informed_execution|accumulation_vs_distribution|persistence|continuation|mean",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "informed_footprint_accumulation",
    "proxy_id": "smart_money_vwap_gap_topS20_mean20",
    "actors_and_constraint": "知情交易者（有信息优势的资金，无账户数据，身份为推测）在信息优势最大的"
                             "bar 成交；约束：执行会消耗流动性，信息优势随成交衰减，因此选择高 |r|/√q "
                             "时刻集中成交。",
    "payoff_channel": "知情吸筹未推升价格（被动低位成交）→ 价格低于知情估值，未来重估上行；知情出货"
                      "在高位成交 → 未来重估下行。补偿来自信息劣势方的反向交易。",
    "state_and_timing": "状态 = t 日已完成全日 5m bar 上可计算的足迹结构，20d 平滑；效应留到 D+1 开盘后"
                        "3 日：知情建仓分多日完成，重估在随后交易日逐步兑现。",
    "observable_mapping": "bar 级 |r|/√q → 信息强度代理；top-S bar 的 VWAP 相对全日 VWAP 的位置 → "
                          "吸筹/出货足迹。证据级别：proxy（无逐笔与账户身份，bar 内可能有噪声交易混入）。",
    "competing_explanation": "gap>0 也可能是知情出货尾声（杀跌低位的高信息 bar = 最后一跌），该解释"
                             "预测短期反弹（同号），与主解释在'随后是否二次探底'上可区分但本候选不测；"
                             "另一解释 gap>0 = 知情出货中（反弹后续跌），预测反号。IS wrong-sign 时后者"
                             "得分，按规则不翻号重测。",
    "novel_prediction": "相对全库已测家族新增：以 bar 信息强度选择知情足迹并测量其成交价位位置的截面"
                        "排序预测 3 日收益为正。",
    "minimal_test": {
        "batch_id": "batch_smartmoney_20261009",
        "candidates": ["smart_money_accumulation_factor"],
        "controls": ["taker 家族 + n_day_momentum 相关性门控（零标签，DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "币日 ≥240 有效 bar 且聪明钱 bar ≥10；覆盖率 ≥60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "聪明钱因子（S=|r|/√v，top-S bar VWAP / 全日 VWAP）为 A 股开源金工文献先验"
                           "（方向：低 Q=吸筹 → 未来收益高）；向 crypto 永续 24/7 市场转移的前提：bar "
                           "信息强度结构可比、无涨跌停与 T+1、知情者同样受流动性约束； crypto 无日内"
                           "收盘 Auction，UTC 日界为日历切分（已登记局限）。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), up to 288 bars; per-bar mask requires finite OHLC and q>0; coin-day needs >=240 valid bars and >=10 smart bars",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (within-bar log return, no cross-bar lookback)",
                     "smoothing": "20 calendar days rolling mean, min_periods=15"},
    "quality_policy": "explicit per-bar mask: finite open/close/q, q>0, open>0, close>0; no fill; smart subset chosen per day by S rank (day-local, no cross-day info); no cross-day normalization",
    "aggregation_version": "custom raw_5m smart-money-gap v1",
}

TYPE = "regular"

META = {"factor_name": "smart_money_accumulation_factor", "author": "local",
        "level": "daily", "category": "microstructure",
        "description": "Smart-money footprint VWAP gap (top |r|/sqrt(q) bars vs day VWAP), 20d mean, rb=3"}

SETTING = {"data_needed": ["open", "close", "quote_volume"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 0,
           "preprocessing": "none", "params": {"smart_frac": 0.2, "min_valid_bars": 240,
                                               "min_smart_bars": 10, "smooth_days": 20,
                                               "min_periods": 15},
           "factor_direction": 1}




def calc_factor(data_ctx):
    # float32 + in-place numpy to keep peak memory low on the full 5m grid.
    # The grid is complete: every UTC day contributes exactly 288 rows (gaps
    # are all-NaN days), so a 3-D reshape by day is exact. Aggregation is
    # strictly day-local; the only cross-day step is the trailing rolling mean.
    op_f = data_ctx.pop("open")
    cl_f = data_ctx.pop("close")
    q_f = data_ctx.pop("quote_volume")
    bar_index, columns = op_f.index, op_f.columns
    op = op_f.to_numpy(dtype=np.float32)
    cl = cl_f.to_numpy(dtype=np.float32)
    q = q_f.to_numpy(dtype=np.float32)
    del op_f, cl_f, q_f

    n_rows, n_cols = cl.shape
    B = 288
    if n_rows % B:
        raise ValueError("5m grid must be an exact multiple of 288 bars per day")
    n_days = n_rows // B
    days = bar_index[::B].normalize()

    valid = (np.isfinite(op) & np.isfinite(cl) & np.isfinite(q)
             & (q > 0) & (op > 0) & (cl > 0))
    n_valid = valid.reshape(n_days, B, n_cols).sum(axis=1)

    # within-bar log return r = log(close) - log(open); invalid bars NaN
    r = np.full(cl.shape, np.nan, dtype=np.float32)
    tmp = np.empty(cl.shape, dtype=np.float32)
    np.log(cl, out=r, where=valid)
    np.log(op, out=tmp, where=valid)
    r -= tmp
    del op, tmp

    # S = |r| / sqrt(q), computed in r's buffer; q kept for the VWAPs below
    sq = np.sqrt(q, out=np.empty(q.shape, dtype=np.float32), where=valid)
    S = np.divide(np.abs(r, out=r), sq, out=r, where=valid)
    del sq

    p = SETTING["params"]
    k = np.maximum(np.ceil(n_valid.astype(np.float64) * float(p["smart_frac"])), 1).astype(np.int64)

    # per-(day, col) threshold = k-th largest valid S (NaN sorts last ascending)
    S3 = S.reshape(n_days, B, n_cols)
    thr_idx = np.clip(B - k, 0, B - 1)
    sorted_S = np.sort(S3, axis=1)
    thr = np.take_along_axis(sorted_S, thr_idx[:, None, :], axis=1)[:, 0, :]
    smart = valid.reshape(n_days, B, n_cols) & (S3 >= thr[:, None, :])
    n_smart = smart.sum(axis=1)
    del sorted_S, S3

    # VWAPs with float64 accumulators (float32 products, higher-precision sums)
    qc = np.multiply(q, cl)
    q_sum = q.reshape(n_days, B, n_cols).sum(axis=1, dtype=np.float64)
    qc_sum = qc.reshape(n_days, B, n_cols).sum(axis=1, dtype=np.float64)
    vwap_all = np.divide(qc_sum, q_sum, out=np.full_like(q_sum, np.nan), where=q_sum > 0)

    smart_q = np.where(smart, q.reshape(n_days, B, n_cols), 0.0)
    smart_qc = np.where(smart, qc.reshape(n_days, B, n_cols), 0.0)
    del q, cl, qc, smart
    sq_sum = smart_q.sum(axis=1, dtype=np.float64)
    sqc_sum = smart_qc.sum(axis=1, dtype=np.float64)
    vwap_smart = np.divide(sqc_sum, sq_sum, out=np.full_like(sq_sum, np.nan), where=sq_sum > 0)

    gap = np.log(vwap_all) - np.log(vwap_smart)
    ok = (n_valid >= p["min_valid_bars"]) & (n_smart >= p["min_smart_bars"])
    gap = np.where(ok, gap, np.nan)

    gap_df = pd.DataFrame(gap, index=days, columns=columns)
    factor = gap_df.rolling(p["smooth_days"], min_periods=p["min_periods"]).mean()
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
