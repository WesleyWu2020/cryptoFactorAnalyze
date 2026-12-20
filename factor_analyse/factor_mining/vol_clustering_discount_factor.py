"""Volatility clustering discount (raw 5m -> daily, rb=3).

Batch batch_volcluster_20261009. The vol family's last untested natural
dimension: the SERIAL STRUCTURE of volatility, not its level (IVOL), its
day-to-day variability (VoV), its co-movement with returns (vol feedback)
or its multi-horizon variance ratio (variance_ratio — all tested and
rejected; IVOL direction -1 was accepted locally).

Economic mechanism: persistent intraday volatility clustering — high
lag-1 autocorrelation of squared 5m returns — means the coin's order
flow contains large autocorrelated (informed/algorithmic) execution.
Such flow is toxic to liquidity providers; uninformed holders who
cannot distinguish flows demand an adverse-selection discount to hold
the coin, and the discount cannot be arbitraged away inside top50
(shorting costs, tail risk). Pre-registered prediction: high clustering
coins UNDERPERFORM over the next 3 days (direction=-1), consistent
with the locally validated pattern that "uncomfortable to hold"
characteristics are discounted (IVOL -1 accepted; every vol-flavored
rejection leaned the same way).

Measurement: per UTC day and symbol, r_i = log(close_i/open_i) on each
5m bar; x_i = r_i^2; ac_D = lag-1 autocorrelation of the day's x series
(bars 0..286 vs 1..287), requiring >=240 valid bars and var(x) > 0.
Score = mean20(ac_D), min_periods=15. Signal available after D
23:59:59.999 UTC; executed D+1 00:00 open; held 3 days; 5 groups; IS
2024-2025.

Pre-registered competing explanations:
- redundancy: clustering is a re-scaled volatility level (the zero-label
  correlation gate vs cached IVOL/VoV arbitrates);
- wrong sign: dense algorithmic execution means better liquidity, which
  should command a premium (wrong-sign would support this).
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "日内波动聚集（5m r² 高自相关）= 订单流含大规模自相关知情/算法执行，对做市商为 toxic "
                  "flow；非知情持有人要求逆向选择补偿，高聚集币被折价（direction=-1）。本地先验：IVOL -1 "
                  "ACCEPTED，'持有不舒适'特征整体被折价。",
    "change": "新建因子：raw 5m 全日矩阵；r=log(close/open)；x=r²；ac_D = lag-1 自相关（bars 0..286 vs "
              "1..287，要求 ≥240 有效 bar 且 var(x)>1e-12）；score = 20d rolling mean（min_periods=15）。",
    "expected": "聚集度 20d 均值高的币（持续 toxic 订单流）3 日 next-open 收益更低；低聚集币溢价。"
                "对照（DIAGNOSTIC_ONLY）：IVOL/VoV 相关性门控（零标签）。",
    "factor_family": "volatility",
    "evidence_plan_ref": "outputs/factor_mine_volcluster_20261009/evidence_plan.json#ep_volcluster_rb3_20261009_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, wrong_sign) 2026-10-09: rb=3 IS rankIC +0.0442/rankICIR 0.2603/"
                 "t=+6.18（rank t +6.97）与事前 -1 显著相反——本会话最强 IC 信号；注册方向 net 年化 -30.8%/"
                 "sharpe -2.05/maxdd 0.55 FAIL，gross -23.2% 说明反向毛 alpha 真实（+23.2%/yr, sharpe 1.45）。"
                 "不翻号；反向 net sharpe 估计 ~0.85<1 大概率不可交易。机制归属=事前登记竞争解释（状态依赖"
                 "风险溢价）；vol 序列结构维度按 -1 先验关闭。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "volatility_clustering",
              "statement": "5m r² 序列的高自相关，作为 toxic/自相关订单流环境的代理"},
    "context": {"id": "adverse_selection_environment",
                "statement": "持续聚集 = 持有人持续暴露在知情对手方的逆向选择中"},
    "qualities": [{"id": "persistence", "statement": "20d 持续聚集才构成状态，单日聚集为噪声"}],
    "direction": {"id": "discount",
                  "statement": "高聚集币被折价（-）；低聚集币溢价"},
    "output": {"id": "mean", "statement": "20d rolling mean of daily lag-1 autocorr(r²)，连续截面排序"},
    "mechanism": "波动聚集是订单流自相关的可观测后果：知情/算法执行使大波动 bar 成群出现。持有人"
                 "作为不知情方要求补偿。区别于 IVOL（水平）、VoV（日间变异系数）、vol_feedback"
                 "（ret×Δrv 协动）、variance_ratio（多期方差比）——均为已测已拒的 vol 维度。",
    "fields": ["open", "close"],
    "expected_horizon": "3d",
    "invalidation": "wrong-sign（高聚集溢价）→ 流动性解释得分，不翻号；与 IVOL/VoV 缓存 rank 相关 "
                    "≥0.85 → 冗余拒绝。",
    "search_mode": "explore",
    "semantic_key": "volatility_clustering|adverse_selection_environment|persistence|discount|mean",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "adverse_selection_vol_clustering_discount",
    "proxy_id": "lag1_autocorr_5m_r2_20d_mean",
    "actors_and_constraint": "知情/算法交易者大单拆分执行（自相关订单流，身份推测无账户数据）；做市商"
                             "面对 toxic flow 扩大报价；非知情持有人被动承担逆向选择。",
    "payoff_channel": "持有人要求逆向选择补偿（折价）才愿在知情对手方活跃的市场持仓；top50 内做空"
                      "成本与尾部风险使折价无法被套利消除。",
    "state_and_timing": "状态 = t 日已完成全日 5m bar 的 r² 自相关结构，20d 平滑；聚集度慢变，折价在"
                        "随后 3 个交易日逐步体现。",
    "observable_mapping": "5m r² 序列 lag-1 自相关 → 订单流自相关/执行拆单的代理（proxy，bar 内聚合"
                          "会衰减测量强度，已登记局限）。",
    "competing_explanation": "①高聚集只是高波动水平换皮（冗余，零标签门控裁决）；②高聚集=算法执行密集="
                             "流动性更好应溢价（wrong-sign 时得分）。",
    "novel_prediction": "vol 家族唯一未测维度：波动的序列自相关结构对 3 日收益的截面排序为负。",
    "minimal_test": {
        "batch_id": "batch_volcluster_20261009",
        "candidates": ["vol_clustering_discount_factor"],
        "controls": ["IVOL/VoV 相关性门控（零标签，DIAGNOSTIC_ONLY）"],
        "direction": -1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "币日 ≥240 有效 bar 且 var(r²)>1e-12；覆盖率 ≥60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "方向先验为本地转移：IVOL -1 ACCEPTED 的'不舒适特征折价'模式；文献无波动"
                           "聚集的标准定价结论（如实登记）；crypto 24/7 无收盘结构差异，UTC 日历切分。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), up to 288 bars; per-bar mask requires finite positive OHLC; coin-day needs >=240 valid bars and var(r^2) > 1e-12",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (within-bar return, day-local autocorrelation)",
                     "smoothing": "20 calendar days rolling mean, min_periods=15"},
    "quality_policy": "no fill; day-local statistics only; no cross-day normalization; var guard 1e-12",
    "aggregation_version": "custom raw_5m vol-clustering v1",
}

TYPE = "regular"

META = {"factor_name": "vol_clustering_discount_factor", "author": "local",
        "level": "daily", "category": "volatility",
        "description": "Intraday volatility clustering (lag-1 autocorr of 5m r^2), 20d mean, direction -1, rb=3"}

SETTING = {"data_needed": ["open", "close"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 0,
           "preprocessing": "none", "params": {"min_valid_bars": 240,
                                               "var_guard": 1e-12,
                                               "smooth_days": 20, "min_periods": 15},
           "factor_direction": -1}


def calc_factor(data_ctx):
    # float32 + in-place numpy to keep peak memory low on the full 5m grid.
    # The grid is complete: every UTC day contributes exactly 288 rows (gaps
    # are all-NaN days), so a 3-D reshape by day is exact. Aggregation is
    # strictly day-local; the only cross-day step is the trailing rolling mean.
    op_f = data_ctx.pop("open")
    cl_f = data_ctx.pop("close")
    bar_index, columns = op_f.index, op_f.columns
    op = op_f.to_numpy(dtype=np.float32)
    cl = cl_f.to_numpy(dtype=np.float32)
    del op_f, cl_f

    n_rows, n_cols = cl.shape
    B = 288
    if n_rows % B:
        raise ValueError("5m grid must be an exact multiple of 288 bars per day")
    n_days = n_rows // B
    days = bar_index[::B].normalize()

    valid = np.isfinite(op) & np.isfinite(cl) & (op > 0) & (cl > 0)
    n_valid = valid.reshape(n_days, B, n_cols).sum(axis=1)

    # within-bar log return r = log(close) - log(open); invalid bars NaN
    r = np.full(cl.shape, np.nan, dtype=np.float32)
    tmp = np.empty(cl.shape, dtype=np.float32)
    np.log(cl, out=r, where=valid)
    np.log(op, out=tmp, where=valid)
    r -= tmp
    del op, tmp

    # x = r^2 (float32 products; float64 accumulation in the autocorr step)
    x = np.square(np.abs(r, out=r), out=r)
    x3 = x.reshape(n_days, B, n_cols)

    # lag-1 autocorrelation of each day's x series: bars 0..B-2 vs 1..B-1,
    # pairwise on jointly valid bars only
    xa = x3[:, :-1, :]
    xb = x3[:, 1:, :]
    both = np.isfinite(xa) & np.isfinite(xb)
    cnt = both.sum(axis=1)
    xa0 = np.where(both, xa, 0.0)
    xb0 = np.where(both, xb, 0.0)
    mean_a = xa0.sum(axis=1, dtype=np.float64) / np.maximum(cnt, 1)
    mean_b = xb0.sum(axis=1, dtype=np.float64) / np.maximum(cnt, 1)
    ca = xa0 - mean_a[:, None, :]
    cb = xb0 - mean_b[:, None, :]
    ca = np.where(both, ca, 0.0)
    cb = np.where(both, cb, 0.0)
    cov = (ca * cb).sum(axis=1, dtype=np.float64)
    var_a = np.square(ca).sum(axis=1, dtype=np.float64)
    var_b = np.square(cb).sum(axis=1, dtype=np.float64)
    denom = np.sqrt(var_a * var_b)
    ac = np.divide(cov, denom, out=np.full_like(denom, np.nan), where=denom > 1e-12)

    p = SETTING["params"]
    ok = (n_valid >= p["min_valid_bars"]) & (cnt >= p["min_valid_bars"] - 1)
    ac = np.where(ok, ac, np.nan)

    ac_df = pd.DataFrame(ac, index=days, columns=columns)
    factor = ac_df.rolling(p["smooth_days"], min_periods=p["min_periods"]).mean()
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
