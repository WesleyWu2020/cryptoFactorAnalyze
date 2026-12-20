"""Variance audit on archived cash flows and bounded daily closing prices."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.crypto_quant.reader import load_membership_history
from .dfq_v4.power import block_se, mde
from .dfq_v6 import common, flow, inference
from .dfq_v6_diagnose import ARMS, BP, LEDGER, OUTPUT, Resampling, account_components


def market_returns(close, membership):
    """Compute close-to-close returns on the UTC calendar using day-t membership."""
    calendar = pd.date_range(close.index.min(), close.index.max(), freq="D", name=close.index.name)
    close = close.reindex(calendar)
    prices = close.where(np.isfinite(close) & close.gt(0))
    returns = prices.div(prices.shift(1)).sub(1)
    alt = returns.drop(columns="BTCUSDT")
    active = pd.DataFrame.from_dict(
        {day: dict.fromkeys(names, True) for day, names in membership.items()}, orient="index",
    ).reindex(index=calendar, columns=alt.columns).eq(True)
    eligible = alt.where(active)
    return pd.DataFrame({"btc": returns["BTCUSDT"], "alt": eligible.mean(axis=1)}), eligible.count(axis=1)


def _read_market():
    start, end = map(pd.Timestamp, common.WINDOW)
    first_close = start - pd.Timedelta(days=1)
    with pd.HDFStore(common.DATA, mode="r") as store:
        raw = store.select("klines_daily", columns=["date", "symbol", "close"], where=[
            f"date >= '{first_close.date()}'", f"date <= '{end.date()}'",
        ])
    raw["date"] = pd.to_datetime(raw["date"], utc=True).dt.tz_localize(None).dt.normalize()
    if not raw["date"].between(first_close, end).all():
        raise ValueError("market close read exceeded its registered window")
    close = raw.pivot(index="date", columns="symbol", values="close")
    membership = load_membership_history(common.DATA, start, end, as_of=end)
    returns, alt_counts = market_returns(close, membership)
    return returns.loc[start:end], alt_counts.loc[start:end]


def market_fit(series_bp, market):
    """Fit one market regression with an intercept on matched account dates."""
    matched = series_bp.rename("return").to_frame().join(market).dropna()
    y = matched["return"].to_numpy()
    design = np.column_stack([np.ones(len(y)), matched[["btc", "alt"]].to_numpy() * BP])
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1] or len(y) < 4 or np.var(y) == 0:
        raise ValueError("market regression needs full rank and varying returns")
    residual = y - design @ coefficients
    return {"n": len(y), "intercept_bp_per_day": float(coefficients[0]),
            "beta_btc": float(coefficients[1]), "beta_alt": float(coefficients[2]),
            "r_squared": float(1 - residual.var() / y.var()),
            "residual_sigma_daily_bp": float(residual.std(ddof=1))}


def _turnover_draws(plan, data):
    """Reuse the gross-return bootstrap positions for ratio-of-means intervals."""
    draws, weights = [], []
    for window, indices in plan.plans:
        sample = data.reindex(window["calendar"])
        by_column = [inference._draw_means(column, indices) for column in sample.to_numpy().T]
        draws.append(np.column_stack(by_column))
        weights.append(int(sample.iloc[:, 0].count()))
    return np.average(np.stack(draws), weights=weights, axis=0)


def _interval(draws, alpha):
    return np.quantile(draws[np.isfinite(draws)], [alpha, 1 - alpha]).tolist()


def run():
    archived = common.load(LEDGER / "ledger.json")
    diagnostic_registration = common.load(OUTPUT / "registration.json")
    spec = diagnostic_registration["inference"]
    segments = spec["segments"]
    alpha = spec["alpha_per_tail"]
    start, end = map(pd.Timestamp, common.WINDOW)
    daily = pd.read_csv(LEDGER / "daily_all_costs.csv", index_col="date", parse_dates=["date"])
    spread = (daily[flow.CANDIDATE] - daily[archived["strongest_control"]]).dropna()
    primary = archived["primary"]
    n = len(spread)
    if not spread.index.to_series().between(start, end).all() or n != primary["valid_days"]:
        raise ValueError("archived account dates differ from the frozen sample")
    plan = Resampling(daily, diagnostic_registration)
    market, alt_counts = _read_market()

    def series_stats(values):
        values = values.reindex(spread.index)
        if not np.isfinite(values).all():
            raise ValueError("missing account data within the archived paired sample")
        values_bp = values * BP
        fit = market_fit(values_bp, market)
        if fit["n"] != n:
            raise ValueError("market inputs do not cover all archived paired account days")
        sigma = float(values_bp.std(ddof=1))
        iid = sigma / np.sqrt(n)
        blocked = plan.summary(values_bp)
        plug = block_se(inference.segment_parts(values, segments), segments, block=plan.block)
        block_se_bp = plug["se_bp"]
        projected_se = block_se_bp * fit["residual_sigma_daily_bp"] / sigma
        return {**fit, "sigma_daily_bp": sigma, "se_iid_bp": float(iid),
                "mean_bp_per_day": blocked["mean"], "fold_mean_bp_per_day": blocked["fold_coverage_mean"],
                "fold_days": blocked["fold_coverage_days"], "ci90_bp": blocked["ci90"],
                "se_block_bootstrap_bp": blocked["bootstrap_se"], "se_block_plugin_bp": block_se_bp,
                "plugin_blocks": plug["blocks"], "bootstrap_draws": blocked["draws_used"],
                "se_iid_over_own_bootstrap": float(iid / blocked["bootstrap_se"]),
                "se_iid_over_own_plugin": float(iid / block_se_bp),
                "se_iid_over_historical_primary_plugin": float(iid / primary["se_block_bp"]),
                "mde80_plugin_bp": mde(block_se_bp, alpha=alpha)["mde_bp"],
                "projected_mde80_residual_plugin_bp": mde(projected_se, alpha=alpha)["mde_bp"]}

    arms, drawn_ratios, gross_series = {}, {}, {}
    for arm in ARMS:
        path = LEDGER / f"{common.STAGE}_{arm}_long_short_all_costs.csv"
        account = pd.read_csv(path, index_col="date", parse_dates=["date"], usecols=[
            "date", "equity", "return", "price_pnl", "fee", "slippage", "funding_cashflow", "trade_notional",
        ])
        if not account.index.to_series().between(start, end).all():
            raise ValueError(f"{arm} account exceeded the frozen window")
        components = account_components(account).reindex(spread.index)
        np.testing.assert_allclose(components.net, daily[arm].reindex(spread.index), atol=1e-10, rtol=0)
        stats = series_stats(components.gross)
        gross_series[arm] = components.gross
        gross_draws, turnover_draws = _turnover_draws(plan, components[["gross", "turnover"]]).T
        turnover = float(components.turnover.mean())
        drawn_ratios[arm] = BP * gross_draws / turnover_draws
        stats.update(turnover_mean_daily=turnover,
                     gross_bp_per_unit_turnover=stats["mean_bp_per_day"] / turnover,
                     gross_bp_per_unit_turnover_ci90=_interval(drawn_ratios[arm], alpha),
                     d1_r2_ge_0_6=stats["r_squared"] >= 0.6,
                     d1_r2_lt_0_3=stats["r_squared"] < 0.3)
        arms[arm] = stats

    matched_spread = series_stats(spread)
    np.testing.assert_allclose([matched_spread["se_block_plugin_bp"], matched_spread["se_block_bootstrap_bp"]],
                               [primary["se_block_bp"], primary["se_boot_bp"]], atol=1e-10, rtol=0)
    np.testing.assert_allclose(matched_spread["ci90_bp"], [primary["low_bp"], primary["high_bp"]],
                               atol=1e-10, rtol=0)
    gross_difference = plan.summary(BP * (gross_series[flow.CANDIDATE] - gross_series[flow.PLACEBO]))
    matched_spread.update(strongest_control=archived["strongest_control"],
                          d2_iid_over_historical_plugin_gt_0_9=bool(
                              matched_spread["se_iid_over_historical_primary_plugin"] > 0.9))
    count = alt_counts.reindex(spread.index)
    return {
        "labels_read": 0,
        "window": list(common.WINDOW),
        "paired_days": n,
        "market_inputs": {
            "file": "data/crypto_quant.h5", "price_table": "klines_daily", "price_field": "close",
            "membership_table": "universe_monthly", "btc_symbol": "BTCUSDT",
            "return": "UTC close(t)/close(t-1)-1, neither fill nor bridge missing days",
            "alt": "equal mean of finite returns for day-t PIT members excluding BTCUSDT",
            "alt_names_per_paired_day": {"min": int(count.min()), "median": float(count.median()),
                                         "max": int(count.max())},
        },
        "inference": {"block_days": plan.block, "segments": segments, "seed": spec["seed"],
                      "draws": spec["draws"], "alpha_per_tail": alpha,
                      "sample_note": "Full paired window for point estimates, regression and daily SD; "
                                     "the four historical 2024 folds for percentile intervals and block SEs.",
                      "ratios_note": "SE ratios describe relative scale; they do not identify additive "
                                     "shares of sampling variance or an overlap effect."},
        "arms": arms,
        "candidate_minus_placebo_gross": {
            "bp_per_day": gross_difference["mean"], "ci90_bp": gross_difference["ci90"],
            "bp_per_unit_turnover": (arms[flow.CANDIDATE]["gross_bp_per_unit_turnover"]
                                     - arms[flow.PLACEBO]["gross_bp_per_unit_turnover"]),
            "bp_per_unit_turnover_ci90": _interval(drawn_ratios[flow.CANDIDATE] - drawn_ratios[flow.PLACEBO], alpha),
        },
        "historical_primary_net_spread": matched_spread,
        "projection": {"power": 0.8, "one_sided_alpha": alpha,
                       "method": "historical plug-in SE times the residual-to-original daily sigma ratio",
                       "assumption": "hedging removes the fitted variance while preserving the mean, "
                                     "sample size and SE-to-sigma multiplier",
                       "assumption_verified": False},
    }
