"""Signed smart-money footprint flow (raw 5m -> daily, rb=3).

Batch batch_signedfoot_20261009, the pre-registered NEXT_HYPOTHESIS of
batch_smartmoney_20261009 (whose unsigned VWAP-gap proxy failed
wrong-sign with real signal: rankIC -0.0342, t=-3.28, and whose bare
flip is untradeable, gross maxdd ~0.48 > 0.25). The signed footprint
changes the proxy, not the sign: it asks whether informed activity was
net BUYING or SELLING, instead of asking where in the day's range it
transacted.

Per UTC day and symbol, the smart subset is the top-20% bars by
information intensity S_i = |r_i| / sqrt(q_i) (same construction as the
parent batch). Each smart bar is signed by its taker imbalance
f_i = 2*b_i/q_i - 1 in [-1,1]. The daily signed footprint is the
S-weighted mean imbalance over smart bars:

    SF_D = sum(S_i * f_i) / sum(S_i)   over smart, flow-valid bars

Score = mean20(SF_D) with min_periods=15, direction=+1: persistent net
informed buying on a coin's own highest-information bars means private
demand that has not fully moved the price, predicting positive 3-day
forward returns from next open.

Pre-registered competing explanations:
- redundancy: SF is a re-weighted taker imbalance; the zero-label
  correlation gate vs the cached taker family arbitrates this;
- noise amplification: high-S bars may be dominated by retail lottery
  trading, in which case weighting amplifies noise (near-zero or
  wrong-sign signal).

Coin-day needs >=240 valid bars, >=10 smart bars and >=10 flow-valid
smart bars. Signal available after D 23:59:59.999 UTC; executed D+1
00:00 open; held 3 days; 5 groups; IS 2024-2025.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "在币自身最高信息强度 bar（S=|r|/√q top20%）上，知情成交的净方向（taker 失衡签名 "
                  "f=2b/q−1，S 加权）构成知情净需求；20d 持续的净知情买入说明私有需求未完全定价，未来 3 日"
                  "延续（direction=+1）。",
    "change": "新建因子（继承 batch_smartmoney_20261009 的 smart bar 选择）：SF_D = Σ_smart S_i·f_i / "
              "Σ_smart S_i，f_i = 2·taker_buy_quote/quote_volume − 1（限 flow_valid bar）；score = 20d "
              "rolling mean（min_periods=15）。币日需 ≥240 有效 bar、smart ≥10、flow_valid smart ≥10。",
    "expected": "SF 20d 均值高的币（持续知情净买入）3 日 next-open 收益为正；SF 低（持续知情净卖出）"
                "跑输。对照（DIAGNOSTIC_ONLY）：taker 家族 + 上批 gap 因子相关性门控（零标签）。",
    "factor_family": "taker",
    "evidence_plan_ref": "outputs/factor_mine_signedfoot_20261009/evidence_plan.json#ep_signedfoot_rb3_20261009_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT, tail_driven) 2026-10-09: rb=3 IS rankIC +0.0079<0.02（同号），"
                 "Pearson IC +0.0191/t=+3.30 显著但 rank t=1.38——尾部驱动 artifact；net 年化 +13.4%/sharpe "
                 "0.82<1/maxdd 0.14/turnover 0.19。非 wrong-sign 不翻号；磨损分支不触发。谱系维度关闭。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "informed_execution",
              "statement": "高信息强度 bar（S=|r|/√q top 20%）上的成交，作为知情交易足迹的代理"},
    "context": {"id": "signed_net_demand",
                "statement": "足迹 bar 上的 taker 失衡签名（净买入 vs 净卖出）"},
    "qualities": [{"id": "persistence", "statement": "20d 持续出现的净足迹才构成状态"}],
    "direction": {"id": "continuation",
                  "statement": "持续净知情买入 → 信息未完全定价，未来 3 日延续（+）；净知情卖出 → 跑输"},
    "output": {"id": "mean", "statement": "20d rolling mean of SF_D，连续分数，每日截面排序"},
    "mechanism": "知情者的净方向在其自身足迹 bar 上可测：S 加权签名流是知情净需求的代理（等权日度 taker "
                 "失衡已被证伪，可区分性来自信息强度加权是否改变排序）。区别于上一批 unsigned gap（测价位"
                 "位置，已 wrong-sign 拒），区别于 absorbed_taker_buy（f̄>0 掩码+rank 乘积，功效不足拒）。",
    "fields": ["open", "close", "quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "3d",
    "invalidation": "SF 与未来收益负相关（wrong-sign）→ 知情足迹流反转（与 taker leads price 反转一致），"
                    "不翻号；与 taker 家族缓存逐日 rank 相关 ≥0.85 → 冗余拒绝。",
    "search_mode": "explore",
    "semantic_key": "informed_execution|signed_net_demand|persistence|continuation|mean",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "informed_net_demand_continuation",
    "proxy_id": "S_weighted_signed_smart_flow_mean20",
    "actors_and_constraint": "知情交易者（身份推测，无账户数据）在其信息优势最大的 bar 成交；约束：执行"
                             "消耗流动性，信息优势随成交衰减。",
    "payoff_channel": "持续净知情买入 = 私有需求未完全进入价格，后续重估上行；净知情卖出 = 私有供给，"
                      "后续重估下行。补偿来自信息劣势对手方。",
    "state_and_timing": "状态 = t 日已完成的 bar 级足迹结构（S 排序 + taker 签名），20d 平滑；知情建仓分"
                        "多日完成，重估在随后 3 个交易日逐步兑现。",
    "observable_mapping": "S=|r|/√q → bar 信息强度代理；top-S bar 上的 (2b−q)/q → 知情净方向代理；S 加权"
                          "→ 按信息强度加权而非按成交额。证据级别：proxy。",
    "competing_explanation": "① SF 只是平滑 taker 失衡换皮（冗余，零标签门控裁决）；② 高 S bar 由零售"
                             "噪声/彩票交易主导，加权放大噪声（wrong-sign 或近零）；③ 知情流快速反转"
                             "（taker leads price 族已发现的反转结构），预测 wrong-sign。",
    "novel_prediction": "相对 taker 家族（等权/趋势/CV 全拒）：信息强度加权改变截面排序且预测 3 日收益"
                        "为正；相对上一批 unsigned gap：签名维度区分吸筹/出货。",
    "minimal_test": {
        "batch_id": "batch_signedfoot_20261009",
        "candidates": ["signed_smart_flow_factor"],
        "controls": ["taker 家族 + smart_money gap 相关性门控（零标签，DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "币日 ≥240 有效 bar、smart ≥10、flow_valid smart ≥10；覆盖率 ≥60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "继承 batch_smartmoney_20261009 机制卡；S=|r|/√v bar 选择与 A 股聪明钱文献一致，"
                           "签名维度为本地构造（24/7 永续无开收盘结构差异，UTC 日历切分已登记局限）。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check)",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), up to 288 bars; per-bar mask requires finite OHLC, q>0, b in [0,q]; coin-day needs >=240 valid bars, >=10 smart bars, >=10 flow-valid smart bars",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (within-bar return, day-local S rank)",
                     "smoothing": "20 calendar days rolling mean, min_periods=15"},
    "quality_policy": "no fill; smart subset chosen per day by S rank (day-local); f=2b/q-1 only on flow-valid bars (finite b, 0<=b<=q*(1+1e-6)); no cross-day normalization",
    "aggregation_version": "custom raw_5m signed-smart-flow v1",
}

TYPE = "regular"

META = {"factor_name": "signed_smart_flow_factor", "author": "local",
        "level": "daily", "category": "taker",
        "description": "S-weighted signed taker imbalance on top-information 5m bars, 20d mean, rb=3"}

SETTING = {"data_needed": ["open", "close", "quote_volume", "taker_buy_quote_volume"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 0,
           "preprocessing": "none", "params": {"smart_frac": 0.2, "min_valid_bars": 240,
                                               "min_smart_bars": 10, "min_flow_smart": 10,
                                               "smooth_days": 20, "min_periods": 15},
           "factor_direction": 1}


def calc_factor(data_ctx):
    # float32 + in-place numpy to keep peak memory low on the full 5m grid.
    # The grid is complete: every UTC day contributes exactly 288 rows (gaps
    # are all-NaN days), so a 3-D reshape by day is exact. Aggregation is
    # strictly day-local; the only cross-day step is the trailing rolling mean.
    op_f = data_ctx.pop("open")
    cl_f = data_ctx.pop("close")
    q_f = data_ctx.pop("quote_volume")
    b_f = data_ctx.pop("taker_buy_quote_volume")
    bar_index, columns = op_f.index, op_f.columns
    op = op_f.to_numpy(dtype=np.float32)
    cl = cl_f.to_numpy(dtype=np.float32)
    q = q_f.to_numpy(dtype=np.float32)
    b = b_f.to_numpy(dtype=np.float32)
    del op_f, cl_f, q_f, b_f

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

    # S = |r| / sqrt(q), computed in r's buffer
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
    del sorted_S, S3, valid

    # signed footprint: SF = sum(S*f) / sum(S) over smart flow-valid bars
    flow_ok = np.isfinite(b) & (b >= 0) & (b <= q * (1 + 1e-6))
    f = np.divide(2.0 * b, q, out=np.empty(q.shape, dtype=np.float32), where=flow_ok) - 1.0
    del b
    use = smart & flow_ok.reshape(n_days, B, n_cols)
    n_flow = use.sum(axis=1)
    S3 = S.reshape(n_days, B, n_cols)
    f3 = np.where(use, f.reshape(n_days, B, n_cols), 0.0)
    w3 = np.where(use, S3, 0.0)
    del S, f, smart, use, flow_ok
    num = (w3 * f3).sum(axis=1, dtype=np.float64)
    den = w3.sum(axis=1, dtype=np.float64)
    SF = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    ok = ((n_valid >= p["min_valid_bars"]) & (n_smart >= p["min_smart_bars"])
          & (n_flow >= p["min_flow_smart"]))
    SF = np.where(ok, SF, np.nan)

    sf_df = pd.DataFrame(SF, index=days, columns=columns)
    factor = sf_df.rolling(p["smooth_days"], min_periods=p["min_periods"]).mean()
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
