"""Per-field quality for five-minute snapshots, with causal outage handling."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from Reinforcement_Learning.mining.features_5m import FEATURE_NAMES, day_features

CADENCE = pd.Timedelta(minutes=5)
PRICE_FIELDS = ["open", "high", "low", "close"]
ZERO_FIELDS = ["volume", "trade_count", "taker_buy_quote_volume", "taker_buy_base_volume"]


@dataclass
class SymbolQuality:
    values: pd.DataFrame
    checks: pd.DataFrame
    zero_stamps: pd.DatetimeIndex


def _daily(days, valid, start, end):
    dates = pd.date_range(start, end, name="date")
    daily = pd.DataFrame(index=dates)
    total = days.groupby(days).size()
    daily["rows"] = total.reindex(dates, fill_value=0)
    daily["grid_ok"] = (total.eq(288) & valid.groupby(days).all()).reindex(dates, fill_value=False)
    return daily


def assess(bars, excluded_days, start, end):
    """Apply per-symbol checks independently of the synchronized-event policy."""
    dates = pd.date_range(start, end, name="date")
    if bars.empty:
        return SymbolQuality(pd.DataFrame(np.nan, index=dates, columns=FEATURE_NAMES),
                             pd.DataFrame(index=dates), pd.DatetimeIndex([]))
    bars = bars.sort_values("date").copy()
    timestamp = pd.to_datetime(bars.date, utc=True).dt.tz_localize(None)
    days = timestamp.dt.normalize()
    keep = days.between(start, end)
    bars = bars.loc[keep].copy()
    timestamp, days = timestamp.loc[keep], days.loc[keep]
    if bars.empty:
        return assess(bars, excluded_days, start, end)
    bars["date"] = timestamp
    closing = pd.to_datetime(bars.close_time, utc=True).dt.tz_localize(None)
    grid_valid = (~timestamp.duplicated(keep=False) & timestamp.eq(timestamp.dt.floor("5min"))
                  & closing.eq(timestamp + CADENCE - pd.Timedelta(milliseconds=1)))
    checks = _daily(days, grid_valid, start, end)
    checks["source_excluded"] = checks.index.isin(excluded_days)
    px = bars[PRICE_FIELDS]
    price_ok = (np.isfinite(px).all(axis=1) & px.gt(0).all(axis=1)
                & px.low.le(px[["open", "close"]].min(axis=1))
                & px.high.ge(px[["open", "close"]].max(axis=1)))
    zero = bars.quote_volume.eq(0)
    zero_ok = zero & bars[ZERO_FIELDS].eq(0).all(axis=1) & px.eq(px.open, axis=0).all(axis=1) & price_ok
    contradiction = zero & ~zero_ok
    prev_close = bars.close.shift()
    checks["zero_bars"] = zero.groupby(days).sum().reindex(dates, fill_value=0)
    checks["zero_price_changes"] = (zero_ok & timestamp.diff().eq(CADENCE)
                                    & bars.open.ne(prev_close)).groupby(days).sum().reindex(dates, fill_value=0)
    checks["zero_contradiction"] = contradiction.groupby(days).any().reindex(dates, fill_value=False)
    checks["day_ok"] = checks.grid_ok & ~checks.source_excluded & ~checks.zero_contradiction
    checks["price_samples"] = price_ok.groupby(days).sum().reindex(dates, fill_value=0)
    quote_ok = np.isfinite(bars.quote_volume) & bars.quote_volume.ge(0)
    share_ok = (quote_ok & bars.quote_volume.gt(0) & np.isfinite(bars.taker_buy_quote_volume)
                & bars.taker_buy_quote_volume.between(0, bars.quote_volume))
    pair_ok = share_ok & share_ok.shift(fill_value=False) & days.eq(days.shift()) & timestamp.diff().eq(CADENCE)
    checks["quote_samples"] = quote_ok.groupby(days).sum().reindex(dates, fill_value=0)
    checks["amihud_samples"] = (quote_ok & bars.quote_volume.gt(0) & price_ok).groupby(days).sum().reindex(dates, fill_value=0)
    checks["share_samples"] = share_ok.groupby(days).sum().reindex(dates, fill_value=0)
    checks["share_pairs"] = pair_ok.groupby(days).sum().reindex(dates, fill_value=0)

    checked = bars.copy()
    checked.loc[~price_ok, ["open", "close"]] = np.nan
    checked.loc[~quote_ok, "quote_volume"] = np.nan
    checked.loc[~share_ok, "taker_buy_quote_volume"] = np.nan
    # Keep original timestamps at every calculation. Invalid grids are suppressed below.
    values = day_features(checked).reindex(dates)
    # Restrict each leg's variance, independently guarding against floating-point
    # noise in the raw-moment autocorrelation for constant share.
    share = (checked.taker_buy_quote_volume / checked.quote_volume).where(share_ok)
    lagged_share = share.shift()
    both_vary = (share.where(pair_ok).groupby(days).nunique().gt(1)
                 & lagged_share.where(pair_ok).groupby(days).nunique().gt(1))
    checks["share_varies"] = both_vary.reindex(dates, fill_value=False)
    checks["first_open"] = checked.loc[timestamp.eq(days), "open"].groupby(days).first().reindex(dates)
    checks["last_close"] = checked.loc[timestamp.eq(days + CADENCE * 287), "close"].groupby(days).first().reindex(dates)
    return SymbolQuality(values, checks, pd.DatetimeIndex(timestamp[zero_ok & days.isin(checks.index[checks.day_ok])]))


def synchronize(symbols, *, minimum_coins=20, threshold=.80):
    """Flag synchronous zeros using only the corresponding closed UTC day."""
    complete = [item.checks.grid_ok for item in symbols.values() if "grid_ok" in item.checks]
    all_zeros = [stamp for item in symbols.values() for stamp in item.zero_stamps]
    if not complete or not all_zeros:
        return pd.DataFrame(columns=["zero_coins", "complete_coins", "fraction"])
    denominator = pd.concat(complete, axis=1).sum(axis=1)
    counts = pd.DatetimeIndex(all_zeros).value_counts(sort=False).sort_index()
    events = counts.rename("zero_coins").to_frame()
    events["complete_coins"] = denominator.reindex(events.index.normalize()).to_numpy()
    events["fraction"] = events.zero_coins / events.complete_coins
    return events.loc[events.complete_coins.ge(minimum_coins) & events.fraction.ge(threshold)]


def resolve(item, events, *, allow_synchronous):
    """Reapply the event policy, including the cross-day endpoint constraint."""
    checks = item.checks.copy()
    values = item.values.copy()
    if "grid_ok" not in checks:
        for name in FEATURE_NAMES:
            checks[name] = "no_data"
        return values, checks
    affected_days = item.zero_stamps.intersection(events.index).normalize()
    checks["synchronous_zero"] = checks.index.isin(affected_days)
    isolated = checks.synchronous_zero & (not allow_synchronous)
    common_ok = checks.day_ok & ~isolated
    no_zero_excess = checks.zero_bars.le(14)
    price = checks.price_samples.eq(288)
    price_names = ("rv_5m", "bpv_ratio", "jump_count", "intraday_skew", "intraday_drawdown")
    masks = dict.fromkeys(price_names, price)
    masks["vol_concentration"] = checks.quote_samples.eq(288)
    masks["amihud_intraday"] = price & checks.amihud_samples.ge(274)
    masks["taker_imbalance_autocorr"] = checks.share_pairs.ge(273) & checks.share_varies
    previous_close = checks.last_close.where(common_ok).shift()
    values["overnight_gap"] = np.log(checks.first_open / previous_close).abs()
    masks["overnight_gap"] = checks.first_open.notna() & previous_close.notna()
    for name, mask in masks.items():
        limited = no_zero_excess if name != "overnight_gap" else pd.Series(True, index=checks.index)
        valid = common_ok & limited & mask & np.isfinite(values[name])
        values[name] = values[name].where(valid)
        checks[name] = np.select(
            [checks.rows.eq(0), ~checks.grid_ok, checks.source_excluded, checks.zero_contradiction,
             isolated, ~limited, ~mask, ~valid],
            ["no_bars", "bad_grid", "source_exclusion", "contradictory_zero",
             "synchronous_zero", "excess_zero", "insufficient_field_data", "undefined_statistic"],
            default="valid",
        )
    return values, checks
