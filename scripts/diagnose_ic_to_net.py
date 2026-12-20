"""IC -> net PnL conversion diagnosis for frozen scheme E on 2026 Q1-Q3.

Development diagnostic only: reuses the same 2026 Q1-Q3 window that the frozen
scheme-E evaluation already used. No retraining of the model, no change to the
protocol, no new data. Every counterfactual row (funding tilt, liquidity
filter, leg split) is a diagnostic on a reused window, not a deployable
strategy test.

What it answers:
1. Where does the positive Rank IC (t~5) leak out before reaching the account?
   - 5-day block spread implied by IC vs realised top-minus-bottom quintile spread
   - long-leg vs short-leg contribution (price / funding / fee / slippage)
   - monthly attribution and tail-day concentration
2. How much is funding drag worth, and is the model systematically long
   high-funding coins?
3. What small ex-ante overlays on the *same* predictions move net bp?
   - funding tilt: score' = z(score) - lambda * z(trailing 7d mean funding)
   - liquidity filter: drop the least-liquid share of the eligible cross-section
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from factor_common.backtest import run_target_backtest
from factor_common.grouping import target_weights
from Reinforcement_Learning.dfq_improvements import (
    ceiling,
    ml_nested,
    ml_rolling,
    net_eval,
    source_panels,
    source_v4,
)
from Reinforcement_Learning.dfq_improvements import ml_objective_monthly_2026_eval as e
from Reinforcement_Learning.dfq_robustness import common
from Reinforcement_Learning.pool import normalize

ROOT = common.ROOT
OUT = ROOT / "reports/ic_to_net_20261217"
ARCHIVE_DAILY = ROOT / "outputs/cmc100_expansion/e_baseline_replay/daily_2026Q1Q3.parquet"
TILT_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
LIQUIDITY_CUTS = (0.0, 0.2, 0.4)
TRADING_DAYS = 5


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------- inputs
def load_market():
    market = source_panels.data_market("test")
    panel = ceiling.PanelData(market)
    regimes = ml_nested.causal_regimes(market.open)
    shortlist = e.runner.load(source_panels.RUN / "shortlist.json")
    base = shortlist["base"]
    magnitude = float((shortlist.get("magnitude") or net_eval.magnitude_stats(base))["new"])
    base_scores = source_v4.base_scores(market, base)
    return market, panel, regimes, base_scores, magnitude


def get_predictions(market, panel, regimes, out: Path):
    path = out / "predictions_2026Q1Q3.parquet"
    if path.exists():
        frame = pd.read_parquet(path)
        frame.index = pd.to_datetime(frame.index)
        frame.columns = [str(c) for c in frame.columns]
        return frame.to_numpy(dtype=float)
    log("fitting frozen scheme E predictions (monthly refit, ~5 min)")
    predictions, _, _, _ = e.fit_predictions(panel, regimes)
    frame = pd.DataFrame(predictions[e.MODEL_NAME], index=market.open.index,
                         columns=market.open.columns)
    frame.to_parquet(path)
    return frame.to_numpy(dtype=float)


# --------------------------------------------------------------------- engine
def ledger_for(account, targets):
    panel = targets.reindex(account.opens.index)
    panel.loc[account.last] = 0.0
    result = run_target_backtest(
        panel, account.opens, account.events, account.quality, account.profile,
        signal_start=account.days[0], signal_end=account.days[-1],
        scenario_names=("all_costs",), force_exit_on_missing_open=True)
    if result["status"] != "complete":
        raise RuntimeError(result["scenarios"]["all_costs"]["diagnostics"])
    return result["scenarios"]["all_costs"]["ledger"]


def equity_info(ledger, initial=1.0):
    prior = ledger.equity.shift().fillna(initial)
    info = pd.DataFrame({
        "net_bp": ledger["return"] * 1e4,
        "price_bp": ledger.price_pnl / prior * 1e4,
        "funding_bp": ledger.funding_cashflow / prior * 1e4,
        "fee_bp": ledger.fee / prior * 1e4,
        "slip_bp": ledger.slippage / prior * 1e4,
        "turnover": ledger.trade_notional.abs() / prior,
    })
    info.index.name = "date"
    return info


def stats(series: pd.Series) -> dict:
    values = pd.Series(series).dropna()
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    equity = (1 + values / 1e4).cumprod()
    drawdown = float((equity / equity.cummax() - 1).min() * 100)
    return {
        "days": int(len(values)),
        "mean_bp": mean,
        "std_bp": std,
        "t": float(mean / std * np.sqrt(len(values))) if std > 0 else float("nan"),
        "sharpe": float(np.sqrt(365) * mean / std) if std > 0 else float("nan"),
        "cum_pct": float((equity.iloc[-1] - 1) * 100) if len(values) else float("nan"),
        "maxdd_pct": drawdown,
        "hit": float((values > 0).mean()) if len(values) else float("nan"),
    }


def block_series(account, values: pd.Series) -> pd.DataFrame:
    """Aggregate a daily ledger series into the 5-day holding blocks.

    Ledger rows for signal day ``s`` are dated ``(s + 1, s + 6]`` (execution at
    open s+1, exit at open s+6); correlation with the analytic block spread is
    1.0 under this alignment.
    """
    rows = []
    for day in account.days:
        lo, hi = day + pd.Timedelta(days=1), day + pd.Timedelta(days=TRADING_DAYS + 1)
        window = values.loc[(values.index > lo) & (values.index <= hi)]
        if len(window) == 0:
            continue
        rows.append({"signal_date": day, "block_end": hi, "sum_bp": float(window.sum()),
                     "mean_bp": float(window.mean()), "days": int(len(window))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- market panels
def market_panels(market):
    opens = market.open
    eligible = market.eligible.reindex_like(opens).fillna(False).astype(bool)
    ret1 = opens.shift(-1) / opens.where(opens > 0) - 1.0
    fwd5 = opens.shift(-(TRADING_DAYS + 1)) / opens.shift(-1).where(opens.shift(-1) > 0) - 1.0
    panels = {
        "eligible": eligible,
        "ret1": ret1,
        "fwd5": fwd5,
        "ew_ret_bp": ret1.where(eligible).mean(axis=1) * 1e4,
        "disp1_bp": ret1.where(eligible).std(axis=1) * 1e4,
        "ew_fwd5_bp": fwd5.where(eligible).mean(axis=1) * 1e4,
        "disp5_bp": fwd5.where(eligible).std(axis=1) * 1e4,
        "breadth5": (fwd5.where(eligible) > 0).sum(axis=1) / eligible.sum(axis=1).replace(0, np.nan),
        "n_eligible": eligible.sum(axis=1).astype(float),
    }
    return panels


# --------------------------------------------------------------------- analysis
def main(out: Path = OUT) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log("loading test market")
    market, panel, regimes, base_scores, magnitude = load_market()
    prediction = get_predictions(market, panel, regimes, out)
    log(f"market ready in {time.time() - started:.0f}s")

    # 1. replicate the archived frozen-E evaluation
    result, daily, daily_ic = e.evaluate(market, panel, {e.MODEL_NAME: prediction},
                                         base_scores, magnitude)
    archived = pd.read_parquet(ARCHIVE_DAILY)
    merged = (daily.merge(archived, on=["date", "model"], suffixes=("", "_arch"))
              .assign(date=lambda d: pd.to_datetime(d.date)))
    check_cols = ["standalone_net_bp", "price_bp", "funding_bp", "fee_bp", "slip_bp", "turnover"]
    replication = {c: float((merged[c] - merged[c + "_arch"]).abs().max()) for c in check_cols}
    log(f"replication max abs diff: {replication}")

    account = common.Account(market, e.TEST_START, e.TEST_END)
    opens = market.open
    eligible = market.eligible.reindex_like(opens).fillna(False).astype(bool)
    eligible_np = eligible.to_numpy()
    raw = pd.DataFrame(np.where(eligible_np, prediction, np.nan),
                       index=opens.index, columns=opens.columns)
    targets_ls = account.targets(raw)
    base_info = equity_info(ledger_for(account, targets_ls))
    ledger_check = {c: float((base_info[c] - daily.set_index("date")[c.replace("net_bp", "standalone_net_bp")]).abs().max())
                    for c in ("net_bp", "price_bp", "funding_bp", "fee_bp", "slip_bp", "turnover")}
    log(f"ledger check: {ledger_check}")

    # 2. leg decomposition through the same engine
    own = {
        "long": equity_info(ledger_for(account, targets_ls.clip(lower=0.0))),
        "short": equity_info(ledger_for(account, targets_ls.clip(upper=0.0))),
    }
    leg_sum_rows = []
    for leg, info in [("long", own["long"]), ("short", own["short"]),
                      ("total", base_info)]:
        s = stats(info.net_bp)
        leg_sum_rows.append({
            "leg": leg, **{f"net_{k}": v for k, v in s.items()},
            "price_bp": float(info.price_bp.mean()),
            "funding_bp": float(info.funding_bp.mean()),
            "fee_bp": float(info.fee_bp.mean()),
            "slip_bp": float(info.slip_bp.mean()),
            "turnover": float(info.turnover.mean()),
        })
    leg_summary = pd.DataFrame(leg_sum_rows)
    leg_summary.to_csv(out / "leg_summary.csv", index=False)
    leg_daily = pd.concat([
        own["long"].add_prefix("long_"),
        own["short"].add_prefix("short_"),
        base_info.add_prefix("total_"),
    ], axis=1)
    leg_daily.to_csv(out / "leg_daily.csv")
    log("leg summary:\n" + leg_summary.round(2).to_string(index=False))

    # 3. market panels and daily merge
    mkt = market_panels(market)
    daily_frame = (daily.assign(date=pd.to_datetime(daily.date)).set_index("date")
                   .join(daily_ic.assign(date=pd.to_datetime(daily_ic.date)).set_index("date")[["ic", "base_ic"]]))
    daily_frame = daily_frame.join(pd.DataFrame({
        "ew_ret_bp": mkt["ew_ret_bp"], "ew_fwd5_bp": mkt["ew_fwd5_bp"],
        "disp1_bp": mkt["disp1_bp"], "disp5_bp": mkt["disp5_bp"],
        "breadth5": mkt["breadth5"], "n_eligible": mkt["n_eligible"],
    }))
    daily_frame = daily_frame.join(leg_daily[["long_price_bp", "short_price_bp",
                                              "long_funding_bp", "short_funding_bp",
                                              "long_fee_bp", "long_slip_bp",
                                              "short_fee_bp", "short_slip_bp",
                                              "long_turnover", "short_turnover"]])
    daily_frame.to_csv(out / "daily_diagnostics.csv")

    # 4. monthly attribution
    month_key = daily_frame.index.to_period("M").rename("month")
    monthly = daily_frame.groupby(month_key).agg(
        days=("ic", "size"), ic=("ic", "mean"), base_ic=("base_ic", "mean"),
        price_bp=("price_bp", "mean"), funding_bp=("funding_bp", "mean"),
        fee_bp=("fee_bp", "mean"), slip_bp=("slip_bp", "mean"),
        net_bp=("standalone_net_bp", "mean"), turnover=("turnover", "mean"),
        long_price_bp=("long_price_bp", "mean"), short_price_bp=("short_price_bp", "mean"),
        long_funding_bp=("long_funding_bp", "mean"), short_funding_bp=("short_funding_bp", "mean"),
        ew_ret_bp=("ew_ret_bp", "mean"), ew_fwd5_bp=("ew_fwd5_bp", "mean"),
        disp1_bp=("disp1_bp", "mean"), disp5_bp=("disp5_bp", "mean"),
    ).reset_index().rename(columns={"index": "month"})
    monthly["month"] = monthly["month"].astype(str)
    monthly["net_sum_bp"] = monthly.net_bp * monthly.days
    monthly.to_csv(out / "monthly_attribution.csv", index=False)

    # 5. block-level quintile spread vs IC-implied spread
    weight_panel = target_weights(raw, account.profile)
    days = account.days
    fwd5 = mkt["fwd5"]
    block_rows, contrib_frames = [], []
    for i, day in enumerate(days):
        next_day = days[i + 1] if i + 1 < len(days) else account.last
        weights = targets_ls.loc[day]
        if weights.abs().sum() < 1e-12:
            continue
        r5 = fwd5.loc[day].reindex(weights.index).fillna(0.0)
        contrib = (weights * r5)
        contrib_frames.append(contrib.rename(day))
        row = {"signal_date": day, "block_end": next_day,
               "portfolio_5d_bp": float(contrib.sum() * 1e4),
               "n_long": int((weights > 0).sum()), "n_short": int((weights < 0).sum()),
               "ic": float(daily_frame.ic.get(day, np.nan))}
        for g in range(1, account.profile.n_groups + 1):
            w_g = weight_panel[f"group_{g}"].loc[day]
            row[f"q{g}_bp"] = float((w_g * r5.reindex(w_g.index)).sum() * 1e4)
        row["q_spread_bp"] = row[f"q{account.profile.n_groups}_bp"] - row["q1_bp"]
        ic_row = daily_frame.ic.get(day, np.nan)
        row["ic_implied_spread_bp"] = float(
            2.79 * (2 * np.sin(np.pi * ic_row / 6)) * mkt["disp5_bp"].get(day, np.nan)
        ) if np.isfinite(ic_row) else np.nan
        block_rows.append(row)
    block = pd.DataFrame(block_rows)
    block.to_csv(out / "block_spread.csv", index=False)
    contrib = pd.concat(contrib_frames, axis=1).T if contrib_frames else pd.DataFrame()
    if not contrib.empty:
        contrib.to_parquet(out / "block_name_contrib.parquet")
        exposure = contrib.abs().sum(axis=0).sort_values(ascending=False)
        exposure.to_csv(out / "name_exposure.csv")

    # engine-implied per-block price vs analytic block spread
    block_engine = block_series(account, base_info.price_bp)
    block_price = block.merge(block_engine, on="signal_date", suffixes=("", "_engine"))
    block_price["engine_vs_analytic_bp"] = block_price.sum_bp - block_price.portfolio_5d_bp
    block_price.to_csv(out / "block_price_check.csv", index=False)

    quintile_summary = {
        "blocks": int(len(block)),
        "mean_ic": float(block.ic.mean()),
        "mean_q_bp": {f"q{g}": float(block[f"q{g}_bp"].mean())
                      for g in range(1, account.profile.n_groups + 1)},
        "mean_full_q_spread_bp_100pct_gross": float(block.q_spread_bp.mean()),
        "mean_portfolio_5d_bp_50_50": float(block.portfolio_5d_bp.mean()),
        "mean_ic_implied_spread_bp_100pct_gross": float(block.ic_implied_spread_bp.mean()),
        "ic_implied_realisation_full_spread": float(
            block.q_spread_bp.mean() / block.ic_implied_spread_bp.mean())
        if block.ic_implied_spread_bp.mean() else float("nan"),
        "engine_block_price_mean_bp": float(block_price.sum_bp.mean()),
        "analytic_portfolio_5d_mean_bp": float(block_price.portfolio_5d_bp.mean()),
        "engine_vs_analytic_mean_bp": float(block_price.engine_vs_analytic_bp.mean()),
        "engine_vs_analytic_corr": float(block_price[["sum_bp", "portfolio_5d_bp"]].corr().iloc[0, 1]),
    }

    # 6. tail attribution: worst engine days and worst blocks, top names
    name_rows = []
    worst_days = base_info.nsmallest(8, "price_bp")
    for day, row in worst_days.iterrows():
        day_contrib = None
        for s in days:
            if s < day <= s + pd.Timedelta(days=5):
                weights = targets_ls.loc[s]
                r1 = mkt["ret1"].loc[day].reindex(weights.index).fillna(0.0)
                day_contrib = (weights * r1).rename(day)
                break
        if day_contrib is None:
            continue
        top = day_contrib.abs().nlargest(5)
        for inst in top.index:
            name_rows.append({"date": day, "scope": "day", "instrument": inst,
                              "contrib_bp": float(day_contrib[inst] * 1e4),
                              "price_bp": float(row.price_bp), "ic": float(daily_frame.ic.get(day, np.nan)),
                              "ew_ret_bp": float(mkt["ew_ret_bp"].get(day, np.nan))})
    worst_blocks = block_price.nsmallest(5, "sum_bp")
    for row in worst_blocks.itertuples():
        c = contrib.loc[row.signal_date]
        for inst in c.abs().nlargest(5).index:
            name_rows.append({"date": row.signal_date, "scope": "block", "instrument": inst,
                              "contrib_bp": float(c[inst] * 1e4),
                              "price_bp": float(row.sum_bp), "ic": float(row.ic),
                              "ew_ret_bp": float(mkt["ew_fwd5_bp"].get(row.signal_date, np.nan))})
    tail = pd.DataFrame(name_rows)
    tail.to_csv(out / "tail_attribution.csv", index=False)

    # 7. regime splits: dispersion terciles & market direction
    frame = daily_frame.copy()
    valid = frame.dropna(subset=["disp5_bp", "ic"])
    terc = pd.qcut(valid.disp5_bp.rank(method="first"), 3, labels=["low_disp", "mid_disp", "high_disp"])
    regime_rows = []
    for label, part in valid.groupby(terc, observed=True):
        regime_rows.append({
            "split": "disp5_tercile", "bucket": str(label), "days": len(part),
            "ic": float(part.ic.mean()), "price_bp": float(part.price_bp.mean()),
            "funding_bp": float(part.funding_bp.mean()), "net_bp": float(part.standalone_net_bp.mean()),
            "ew_fwd5_bp": float(part.ew_fwd5_bp.mean()), "disp5_bp": float(part.disp5_bp.mean()),
            "hit": float((part.standalone_net_bp > 0).mean()),
        })
    valid["mkt_bucket"] = np.where(valid.ew_fwd5_bp >= 0, "alt_up", "alt_down")
    for label, part in valid.groupby("mkt_bucket"):
        regime_rows.append({
            "split": "alt_5d_direction", "bucket": label, "days": len(part),
            "ic": float(part.ic.mean()), "price_bp": float(part.price_bp.mean()),
            "funding_bp": float(part.funding_bp.mean()), "net_bp": float(part.standalone_net_bp.mean()),
            "ew_fwd5_bp": float(part.ew_fwd5_bp.mean()), "disp5_bp": float(part.disp5_bp.mean()),
            "hit": float((part.standalone_net_bp > 0).mean()),
        })
    regime = pd.DataFrame(regime_rows)
    regime.to_csv(out / "regime_terciles.csv", index=False)

    # 8. IC -> net link
    ic_to_net = {
        "corr_daily_ic_net": float(frame[["ic", "standalone_net_bp"]].corr().iloc[0, 1]),
        "corr_daily_ic_price": float(frame[["ic", "price_bp"]].corr().iloc[0, 1]),
        "corr_monthly_ic_net": float(monthly[["ic", "net_bp"]].corr().iloc[0, 1]),
        "mean_ic": float(frame.ic.mean()),
        "mean_net_bp": float(frame.standalone_net_bp.mean()),
        "mean_price_bp": float(frame.price_bp.mean()),
        "mean_funding_bp": float(frame.funding_bp.mean()),
        "mean_fee_bp": float(frame.fee_bp.mean()),
        "mean_slip_bp": float(frame.slip_bp.mean()),
        "net_t": stats(frame.standalone_net_bp)["t"],
        "price_t": stats(frame.price_bp)["t"],
        "net_if_zero_funding": stats(frame.price_bp - frame.fee_bp - frame.slip_bp),
        "net_if_zero_costs": stats(frame.price_bp),
        "base_net": stats(frame.base_net_bp),
        "net_by_year": {},
    }
    # trimmed mean and tail concentration
    worst_sum = float(frame.standalone_net_bp.nsmallest(5).sum())
    total_sum = float(frame.standalone_net_bp.sum())
    ic_to_net["top5_worst_days_sum_bp"] = worst_sum
    ic_to_net["total_sum_bp"] = total_sum
    ic_to_net["worst5_days_share_of_total"] = worst_sum / total_sum if total_sum else float("nan")
    ic_to_net["trimmed_mean_removing_5_worst_bp"] = float(
        frame.standalone_net_bp.drop(frame.standalone_net_bp.nsmallest(5).index).mean())
    ex_june = frame[frame.index.to_period("M").astype(str) != "2026-06"]
    ic_to_net["ex_june"] = {
        "net": stats(ex_june.standalone_net_bp),
        "funding_bp": float(ex_june.funding_bp.mean()),
        "price_bp": float(ex_june.price_bp.mean()),
        "ic": float(ex_june.ic.mean()),
    }
    ic_to_net["net_skew"] = float(frame.standalone_net_bp.skew())
    ic_to_net["net_excess_kurtosis"] = float(frame.standalone_net_bp.kurt())
    ic_to_net["days_abs_net_gt_300bp"] = int((frame.standalone_net_bp.abs() > 300).sum())
    ic_to_net["sum_abs_net_gt_300bp"] = float(
        frame.standalone_net_bp[frame.standalone_net_bp.abs() > 300].sum())

    # 9. funding diagnostics
    funding = market.context["funding"].reindex(index=opens.index, columns=opens.columns)
    trailing = funding.rolling(7, min_periods=3).mean()
    events = market.events().copy()
    stamp = pd.to_datetime(events["funding_time"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    events["day"] = stamp.dt.normalize()
    counts = (events.groupby(["day", "instrument"]).size().unstack()
              .reindex(index=opens.index, columns=opens.columns).fillna(0.0))
    events_per_symbol_day = float(counts.where(counts > 0).stack().mean())
    trailing_sum = (funding * counts).rolling(7, min_periods=3).mean()
    fd = pd.DataFrame(index=days)
    fd["long_avg_funding_bp"] = np.nan
    fd["short_avg_funding_bp"] = np.nan
    fd["universe_avg_funding_bp"] = trailing.where(eligible).mean(axis=1).reindex(days) * 1e4
    fd["expected_daily_funding_bp"] = np.nan
    ranks = {}
    for day in days:
        w = targets_ls.loc[day]
        if w.abs().sum() < 1e-12:
            continue
        tr = trailing.loc[day].reindex(w.index)
        long_w = w[w > 0]
        short_w = w[w < 0]
        long_rate = float(np.nansum(tr.reindex(long_w.index) * long_w) / long_w.sum() * 1e4)
        short_rate = float(np.nansum(tr.reindex(short_w.index) * short_w) / short_w.sum() * 1e4)
        fd.loc[day, "long_avg_funding_bp"] = long_rate
        fd.loc[day, "short_avg_funding_bp"] = short_rate
        fd.loc[day, "expected_daily_funding_bp"] = float(
            -np.nansum(w * trailing_sum.loc[day].reindex(w.index)) * 1e4)
        row = raw.loc[day]
        both = pd.concat([row, tr], axis=1).dropna()
        if len(both) >= 8:
            ranks[day] = both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank())
    fd["realized_funding_decision_day_bp"] = base_info.funding_bp.reindex(fd.index)
    fd["signal_funding_rank_corr"] = pd.Series(ranks)
    fd.reset_index().rename(columns={"index": "date"}).to_csv(out / "funding_diagnostics.csv", index=False)
    rank_values = np.array(list(ranks.values()))
    june = base_info.funding_bp.loc["2026-06-01":"2026-06-30"]
    total_funding = base_info.funding_bp.sum()
    funding_summary = {
        "mean_daily_funding_drag_bp": float(base_info.funding_bp.mean()),
        "annualised_drag_pct": float(base_info.funding_bp.mean() * 365 / 100),
        "events_per_symbol_day": events_per_symbol_day,
        "mean_long_basket_trailing_funding_bp": float(fd.long_avg_funding_bp.mean()),
        "mean_short_basket_trailing_funding_bp": float(fd.short_avg_funding_bp.mean()),
        "mean_universe_trailing_funding_bp": float(fd.universe_avg_funding_bp.mean()),
        "mean_expected_daily_funding_bp": float(fd.expected_daily_funding_bp.mean()),
        "mean_realized_daily_funding_bp": float(base_info.funding_bp.mean()),
        "mean_signal_vs_trailing_funding_rank_corr": float(rank_values.mean()) if len(rank_values) else float("nan"),
        "share_days_signal_corr_negative": float((rank_values < 0).mean()) if len(rank_values) else float("nan"),
        "funding_drag_share_of_gross": float(base_info.funding_bp.mean() / base_info.price_bp.mean()),
        "june_funding_bp": float(june.mean()),
        "june_funding_sum_bp": float(june.sum()),
        "june_share_of_total_funding_drag": float(june.sum() / total_funding),
        "ex_june_funding_bp": float(
            base_info.funding_bp.drop(june.index).mean()),
        "ex_june_short_leg_funding_bp": float(
            own["short"].funding_bp.drop(june.index).mean()),
    }

    # 10. counterfactual overlays (development diagnostics on the same window)
    zpred = normalize(prediction, eligible_np, fill=True)
    zfund = normalize(trailing.to_numpy(dtype=float), eligible_np, fill=True)
    overlay_rows = []

    def record(kind, param, scores):
        targets = account.targets(scores)
        info = equity_info(ledger_for(account, targets))
        ic_series = ml_rolling._ic_series(market, scores.to_numpy(dtype=float),
                                          e.TEST_START, e.TEST_END)
        row = {"kind": kind, "param": param, **stats(info.net_bp),
               "ic": float(ic_series.mean()), "price_bp": float(info.price_bp.mean()),
               "funding_bp": float(info.funding_bp.mean()), "fee_bp": float(info.fee_bp.mean()),
               "slip_bp": float(info.slip_bp.mean()), "turnover": float(info.turnover.mean())}
        overlay_rows.append(row)
        log(f"overlay {kind} {param}: net={row['mean_bp']:.2f}bp t={row['t']:.2f} "
            f"funding={row['funding_bp']:.2f} ic={row['ic']:.4f}")

    for lam in TILT_GRID:
        scores = pd.DataFrame(zpred - lam * zfund, index=opens.index, columns=opens.columns)
        record("funding_tilt", lam, scores)

    quote = market.context["quote_volume"].reindex(index=opens.index, columns=opens.columns)
    liquidity = quote.rolling(7, min_periods=3).mean()
    rank_pct = liquidity.rank(axis=1, pct=True)
    for cut in LIQUIDITY_CUTS:
        keep = eligible & (rank_pct > cut)
        scores = raw.where(keep)
        record("liquidity_filter", cut, scores)

    overlays = pd.DataFrame(overlay_rows)
    overlays.to_csv(out / "overlay_grid.csv", index=False)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": "development diagnostic on reused 2026-01-01..2026-09-30 window; no retraining",
        "replication_max_abs_diff": replication,
        "ledger_check_max_abs_diff": ledger_check,
        "headline": stats(base_info.net_bp),
        "ic_to_net": ic_to_net,
        "quintile": quintile_summary,
        "funding": funding_summary,
        "elapsed_seconds": time.time() - started,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                 default=float) + "\n", encoding="utf-8")
    log(f"done in {time.time() - started:.0f}s -> {out}")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.out)


if __name__ == "__main__":
    cli()
