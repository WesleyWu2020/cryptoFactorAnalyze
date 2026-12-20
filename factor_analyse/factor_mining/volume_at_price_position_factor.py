"""Volume-at-price position (raw 5m -> daily, rb=3).

Batch batch_vwpp_20261009. Zero-coverage dimension: WHERE in the day's
price range the day's volume transacted. Related-but-tested neighbors:
close_location (one point — the close), vwap_basis (close vs VWAP gap),
smart-money gap (VWAP of a top-S bar subset). None measures the
volume-weighted distribution of the whole day's activity across the
day's range.

Economic mechanism (direction=+1, pre-registered): persistent volume at
the top of the daily range means aggressive, conviction-driven flow set
the marginal price at highs — informed continuation rather than retail
chase exhaustion — so coins whose volume keeps printing near daily highs
should keep outperforming over the next 3 days. This follows the
consistent lesson of today's three wrong-sign batches: in this universe
the informed / strength side earns the premium, the comfortable /
accumulation side gets sold.

Pre-registered competing explanations:
- wrong sign: high VWPP is retail chasing into overheat and reverts
  (if so, that explanation scores; no sign-flip retest);
- redundancy: VWPP is a positional expression of momentum (the
  zero-label correlation gate vs cached momentum family arbitrates).

Measurement: per UTC day and symbol, pos_i = (close_i - low_D) /
(high_D - low_D) per 5m bar (day range from valid bars; flat bars with
high == low are dropped). VWPP_D = sum(q_i * pos_i) / sum(q_i) over
valid bars, requiring >=240 valid bars and high_D > low_D. Score =
mean20(VWPP_D), min_periods=15. Signal available after D 23:59:59.999
UTC; executed D+1 00:00 open; held 3 days; 5 groups; IS 2024-2025.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "全天成交量在当日价格区间中的加权位置（VWPP）显示 conviction 的定价位置；量能持续集中"
                  "于当日高位的币=知情资金在高点设定边际价格（延续而非过热），未来 3 日跑赢"
                  "（direction=+1）。今日三批 wrong-sign 一致模式：知情/强势侧获得溢价。",
    "change": "新建因子：raw 5m 全日矩阵；pos_i=(close_i−low_D)/(high_D−low_D)；VWPP_D=Σq_i·pos_i/Σq_i"
              "（high==low bar 剔除；币日 ≥240 有效 bar 且 high_D>low_D）；score=20d rolling mean"
              "（min_periods=15）。",
    "expected": "VWPP 20d 均值高的币（量能持续在高位）3 日 next-open 收益为正；VWPP 低（量能持续在"
                "低位=弱势承接）跑输。对照（DIAGNOSTIC_ONLY）：动量族相关性门控（零标签）。",
    "factor_family": "volume",
    "evidence_plan_ref": "outputs/factor_mine_vwpp_20261009/evidence_plan.json#ep_vwpp_rb3_20261009_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, no_signal) 2026-10-09: rb=3 IS rankIC +0.0055/t=0.84——"
                 "信号不存在（连 wrong-sign 都不显著），gross +6.5%/sharpe 0.42 无毛 alpha，net -5.8% "
                 "FAIL。volume-at-price 维度关闭。今日 4 批完结，日内慢变单因子边际空间收敛结论见 "
                 "outputs/factor_mine_vwpp_20261009/SEARCH_REVIEW.md。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "volume_at_price",
              "statement": "全天 5m 成交量在当日价格区间中的加权分布位置"},
    "context": {"id": "conviction_vs_chase",
                "statement": "高位量能=知情 conviction 定价 / 低位量能=弱势承接，两种归属由方向检验裁决"},
    "qualities": [{"id": "persistence", "statement": "20d 持续的位置偏移才构成状态"}],
    "direction": {"id": "continuation",
                  "statement": "量能持续在高位 → 知情 conviction 延续（+）；持续在低位 → 弱势延续（−）"},
    "output": {"id": "mean", "statement": "20d rolling mean of VWPP_D，连续截面排序"},
    "mechanism": "量的位置比量的方向更接近知情者的约束：知情买单为最小化冲击会分拆，但其出现的价格区域"
                 "反映其估值锚。持续高位量能=知情估值高于现价（愿意在高点买）。区别于 close_location"
                 "（收盘单点）、vwap_basis（价差）、taker 家族（方向非位置）。",
    "fields": ["high", "low", "close", "quote_volume"],
    "expected_horizon": "3d",
    "invalidation": "wrong-sign → 散户追高热解释得分，不翻号；vs 动量族 rank 相关 ≥0.85 → 冗余拒绝。",
    "search_mode": "explore",
    "semantic_key": "volume_at_price|conviction_vs_chase|persistence|continuation|mean",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "volume_at_price_conviction_continuation",
    "proxy_id": "vwpp_20d_mean",
    "actors_and_constraint": "知情资金（身份推测，无账户数据）分拆执行但价格区域反映其估值锚；散户噪声"
                             "成交近似均匀分布在对称区间，20d 平滑后系统偏移指向有方向的资金。",
    "payoff_channel": "知情估值高于现价的币被持续买入至区间高位；信息逐步公开后价格向其估值收敛。",
    "state_and_timing": "状态 = t 日已完成全日的量价分布，20d 平滑；知情建仓分多日完成，收敛在随后 3 个"
                        "交易日逐步兑现。",
    "observable_mapping": "bar 收盘价在当日区间的位置、按 quote_volume 加权 → 量能分布位置（proxy；"
                          "bar 内路径不可见，已登记局限）。",
    "competing_explanation": "①散户追高热：高位量能=过热，应反转（wrong-sign 时得分）；②VWPP 是动量的"
                             "价位表达（动量族缓存零标签门控裁决）。",
    "novel_prediction": "volume-at-price 维度零记录；全天量能的区间位置（非方向、非单点、非子集）对 3 日"
                        "收益的截面排序为正。",
    "minimal_test": {
        "batch_id": "batch_vwpp_20261009",
        "candidates": ["volume_at_price_position_factor"],
        "controls": ["动量族相关性门控（零标签，DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "币日 ≥240 有效 bar 且 high_D>low_D；覆盖率 ≥60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "先验来自本日三批 wrong-sign 的一致模式（知情/强势侧溢价），非外部文献；"
                           "crypto 24/7 无开收盘不对称，UTC 日历切分已登记。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), up to 288 bars; per-bar mask requires finite OHLC and q>0; high==low bars excluded from position weighting; coin-day needs >=240 valid bars and day high > day low",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (day-local range, day-local position)",
                     "smoothing": "20 calendar days rolling mean, min_periods=15"},
    "quality_policy": "no fill; day-local statistics only; no cross-day normalization",
    "aggregation_version": "custom raw_5m vwpp v1",
}

TYPE = "regular"

META = {"factor_name": "volume_at_price_position_factor", "author": "local",
        "level": "daily", "category": "volume",
        "description": "Volume-at-price position within daily range, 20d mean, direction +1, rb=3"}

SETTING = {"data_needed": ["high", "low", "close", "quote_volume"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 0,
           "preprocessing": "none", "params": {"min_valid_bars": 240,
                                               "smooth_days": 20, "min_periods": 15},
           "factor_direction": 1}


def calc_factor(data_ctx):
    # float32 + in-place numpy to keep peak memory low on the full 5m grid.
    # The grid is complete: every UTC day contributes exactly 288 rows (gaps
    # are all-NaN days), so a 3-D reshape by day is exact. Aggregation is
    # strictly day-local; the only cross-day step is the trailing rolling mean.
    hi_f = data_ctx.pop("high")
    lo_f = data_ctx.pop("low")
    cl_f = data_ctx.pop("close")
    q_f = data_ctx.pop("quote_volume")
    bar_index, columns = hi_f.index, hi_f.columns
    hi = hi_f.to_numpy(dtype=np.float32)
    lo = lo_f.to_numpy(dtype=np.float32)
    cl = cl_f.to_numpy(dtype=np.float32)
    q = q_f.to_numpy(dtype=np.float32)
    del hi_f, lo_f, cl_f, q_f

    n_rows, n_cols = cl.shape
    B = 288
    if n_rows % B:
        raise ValueError("5m grid must be an exact multiple of 288 bars per day")
    n_days = n_rows // B
    days = bar_index[::B].normalize()

    valid = (np.isfinite(hi) & np.isfinite(lo) & np.isfinite(cl) & np.isfinite(q)
             & (q > 0) & (hi > 0) & (lo > 0) & (cl > 0))
    n_valid = valid.reshape(n_days, B, n_cols).sum(axis=1)

    hi3 = np.where(valid.reshape(n_days, B, n_cols), hi.reshape(n_days, B, n_cols), np.nan)
    lo3 = np.where(valid.reshape(n_days, B, n_cols), lo.reshape(n_days, B, n_cols), np.nan)
    day_hi = np.nanmax(hi3, axis=1)
    day_lo = np.nanmin(lo3, axis=1)
    del hi3, lo3

    rng = day_hi - day_lo
    rng_ok = np.isfinite(rng) & (rng > 0)

    # per-bar position within the day's range, weighted by quote volume
    valid3 = valid.reshape(n_days, B, n_cols)
    cl3 = np.where(valid3, cl.reshape(n_days, B, n_cols), np.nan)
    q3 = np.where(valid3, q.reshape(n_days, B, n_cols), 0.0)
    del hi, lo, cl, q, valid, valid3
    pos3 = (cl3 - day_lo[:, None, :]) / rng[:, None, :]
    pos3 = np.where(np.isfinite(pos3), pos3, 0.0)
    qp = q3 * pos3
    num = qp.sum(axis=1, dtype=np.float64)
    den = q3.sum(axis=1, dtype=np.float64)
    vwpp = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    p = SETTING["params"]
    ok = (n_valid >= p["min_valid_bars"]) & rng_ok
    vwpp = np.where(ok, vwpp, np.nan)

    vwpp_df = pd.DataFrame(vwpp, index=days, columns=columns)
    factor = vwpp_df.rolling(p["smooth_days"], min_periods=p["min_periods"]).mean()
    factor.index.name, factor.columns.name = "date", None
    return factor
