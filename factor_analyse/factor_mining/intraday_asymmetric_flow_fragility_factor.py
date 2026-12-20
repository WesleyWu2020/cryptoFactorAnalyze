"""Estimate directional impact within closed UTC days, then persist daily asymmetry."""
from copy import deepcopy

import numpy as np
import pandas as pd

from factor_analyse.factor_mining.asymmetric_flow_fragility_factor import SEMANTIC_PLAN as DAILY_PLAN

TYPE = "regular"
META = {"factor_name": "intraday_asymmetric_flow_fragility_factor", "author": "local",
        "level": "daily", "category": "order_flow",
        "description": "20-day persistent sell-buy impact asymmetry estimated from each day's 5-minute bars"}
SETTING = {"data_needed": ["open", "high", "low", "close", "volume", "quote_volume",
                           "trade_count", "taker_buy_quote_volume"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 20,
           "preprocessing": "mad_rank", "factor_direction": -1,
           "params": {"smoothing": 20, "min_side_bars": 30, "variance_floor": 1e-12,
                      "vwap_tolerance": 1e-6}}
SEMANTIC_PLAN = deepcopy(DAILY_PLAN)
SEMANTIC_PLAN["fields"] = SETTING["data_needed"]
SEMANTIC_PLAN["MECHANISM_CARD"].update(
    proxy_id="closed_day_5m_two_sided_flow_slopes_relative_gap_mean20",
    novel_prediction="Minute-level sell-buy response asymmetry predicts next-open underperformance beyond symmetric impact; daily net-flow sign was data-limited",
    minimal_test="outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence")
ITER_NOTE = {
    "op_type": "add_factor",
    "hypothesis": "Daily 60-day sign-conditioned measurement had only 44% no-label coverage; intraday two-sided observations can identify the same asymmetry without relaxing support",
    "change": "Per closed UTC day, OLS 5m close/open return on positive/negative flow; normalize sell-buy slope gap and average 20 days",
    "expected": "Higher sell-buy gap predicts lower next-open return; symmetric intraday slope is the primary control; no sign/window search",
    "evidence_plan_ref": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#evidence",
}
DATA_PLAN = {
    "input_mode": "raw_5m_to_daily", "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "outputs/factor_mine_asymmetric_impact_20261021/plan.json#snapshot",
    "source_bar_frequency": "5m", "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), all 288 closed bars",
    "signal_available_at": "after D 23:59:59.999 UTC", "execution": "D+1 open, rb1",
    "window_units": {"regression": "within-day 5m bars", "smoothing": "20 calendar days"},
    "quality_policy": "288 finite consistent OHLC, positive activity, valid taker/VWAP; >=30 bars per flow sign; provider exclusions retained; no imputation",
    "aggregation_version": "directional_daily_ols_v1",
}


def _daily_impacts(data_ctx):
    p = SETTING["params"]
    opening, high, low, close, volume, amount, count, buy = (
        data_ctx[k].astype(float) for k in SETTING["data_needed"])
    valid = np.isfinite(opening) & np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
    valid &= np.isfinite(volume) & np.isfinite(amount) & np.isfinite(count) & np.isfinite(buy)
    valid &= (low > 0) & (high >= low) & (opening >= low) & (opening <= high)
    valid &= (close >= low) & (close <= high) & (volume > 0) & (amount > 0) & (count > 0)
    valid &= (buy >= 0) & (buy <= amount)
    vwap = amount / volume.where(volume > 0)
    valid &= (vwap >= low * (1 - p["vwap_tolerance"])) & (vwap <= high * (1 + p["vwap_tolerance"]))
    day = opening.index.normalize()
    q = (2 * buy / amount.where(amount > 0) - 1).where(valid)
    ret = (close / opening - 1).where(valid)
    positive, negative = q.clip(lower=0), q.clip(upper=0)

    def mean(frame):
        return frame.groupby(day).mean()

    mp, mn, mr, mq = (mean(v) for v in (positive, negative, ret, q))
    vp = mean(positive * positive) - mp * mp
    vn = mean(negative * negative) - mn * mn
    cross = mean(positive * negative) - mp * mn
    cp, cn = mean(positive * ret) - mp * mr, mean(negative * ret) - mn * mr
    determinant = vp * vn - cross * cross
    supported = valid.groupby(day).sum().eq(288)
    supported &= (q > 0).groupby(day).sum() >= p["min_side_bars"]
    supported &= (q < 0).groupby(day).sum() >= p["min_side_bars"]
    determinant = determinant.where(supported & (determinant > p["variance_floor"]))
    bp = (cp * vn - cn * cross) / determinant
    bn = (cn * vp - cp * cross) / determinant
    scale = bp.abs() + bn.abs()
    gap = (bn - bp) / scale.where(scale > p["variance_floor"])
    vq = mean(q * q) - mq * mq
    symmetric = ((mean(q * ret) - mq * mr) / vq.where(vq > p["variance_floor"])).where(supported)
    days = pd.date_range(day.min(), day.max(), name="date")
    return gap.reindex(days), symmetric.reindex(days)


def calc_factor(data_ctx):
    gap, _ = _daily_impacts(data_ctx)
    window = SETTING["params"]["smoothing"]
    return gap.rolling(window, min_periods=window).mean()
