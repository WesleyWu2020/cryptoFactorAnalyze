"""Read the fixed DFQ v6 evidence and build development-only diagnostics."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from inspect import signature
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .dfq_v6 import common, flow, inference, lookahead

SCOPE = "2024–2025 开发诊断"
OUTPUT = common.FIX_AUDITS.parent / "dfq_v6_diag_2026-12-10"
LEDGER = common.FIX_RUNS / "improve2" / "ledger"
ARMS = (flow.CANDIDATE, flow.PLACEBO, flow.CONTROL_SAME_FORMULA, flow.CONTROL_SIMPLE)
EXTRA_ARMS = ("day_only", "intraday_residual", "day_only_shuffle")
HORIZONS = (1, 2, 3, 5, 10, 20)
SHUFFLE_SEED = 20261211
MIN_NAMES = 10
TOL = 1e-10
BP = inference.BP
UNAVAILABLE = "固定账本无逐币前向收益、逐笔成交或其他持有期账户；零新增标签查询。"


def write_result(name, result):
    names = {"cost_attribution.json", "decomposition.json", "horizon.json", "breadth.json"}
    if name not in names or OUTPUT.resolve() != OUTPUT:
        raise ValueError("invalid diagnostic output path")
    path = OUTPUT / name
    if path.is_symlink():
        raise ValueError("diagnostic output cannot be a symlink")

    def reject_decision_fields(value):
        if isinstance(value, dict):
            if {"advanced", "verdict_kind", "decision"} & value.keys():
                raise ValueError("diagnostics cannot contain a decision")
            for child in value.values():
                reject_decision_fields(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                reject_decision_fields(child)

    reject_decision_fields(result)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(encoded + "\n", encoding="utf-8")


def account_components(ledger):
    previous = ledger["equity"].shift(1, fill_value=1.0)
    gross = ledger["price_pnl"] / previous
    fee = ledger["fee"] / previous
    slippage = ledger["slippage"] / previous
    funding = ledger["funding_cashflow"] / previous
    cost_signed = funding - fee - slippage
    net = ledger["return"]
    np.testing.assert_allclose(gross + cost_signed, net, atol=TOL, rtol=0)
    return pd.DataFrame(dict(gross=gross, fee=fee, slippage=slippage, funding=funding,
                             cost_signed=cost_signed, net=net,
                             turnover=ledger["trade_notional"] / previous))


def forward_open(opens, signals, hold, maturity):
    """Evaluation-only helper. The zero-query runner uses it with synthetic inputs."""
    from factor_common.labels import label_dates

    maturity = pd.Timestamp(maturity)
    signals = pd.DatetimeIndex(signals)
    if not len(signals):
        return opens.iloc[:0].reindex(signals)
    if not signals.equals(signals.normalize()) or signals.has_duplicates:
        raise ValueError("signals must be unique UTC days")
    calendar = pd.date_range(signals.min(), signals.max(), freq="D")
    entries, exits = label_dates(calendar, hold)
    if exits[-1] > maturity:
        raise ValueError("requested exit exceeds maturity")
    valid = opens.where(np.isfinite(opens) & (opens > 0))
    start = valid.reindex(entries).set_axis(calendar)
    end = valid.reindex(exits).set_axis(calendar)
    complete = start.notna() & end.notna()
    for elapsed in range(1, hold):
        complete &= valid.reindex(entries + pd.Timedelta(days=elapsed)).set_axis(calendar).notna()
    return (end / start - 1).where(complete).reindex(signals)


def rank_ic(scores, labels, min_names=MIN_NAMES):
    keep = np.isfinite(scores) & np.isfinite(labels)
    left = scores.where(keep).rank(axis=1)
    right = labels.where(keep).rank(axis=1)
    return left.corrwith(right, axis=1).where(keep.sum(axis=1) >= min_names)


def orthogonalize(candidate, day):
    keep = np.isfinite(candidate) & np.isfinite(day)
    n = keep.sum(axis=1)
    left = candidate.where(keep).rank(axis=1, pct=True)
    right = day.where(keep).rank(axis=1, pct=True)
    y = left.sub(left.mean(axis=1), axis=0)
    x = right.sub(right.mean(axis=1), axis=0)
    x_ss = x.pow(2).sum(axis=1, min_count=1)
    y_ss = y.pow(2).sum(axis=1, min_count=1)
    valid = (n >= MIN_NAMES) & (x_ss > 0) & (y_ss > 0)
    slope = (x * y).sum(axis=1, min_count=1).div(x_ss).where(valid)
    residual = y - x.mul(slope, axis=0)
    return residual, residual.pow(2).sum(axis=1, min_count=1).div(y_ss)


def shuffle_scores(scores, *, seed=SHUFFLE_SEED, draw=0):
    columns = scores.columns.sort_values()
    ordered = scores.reindex(columns=columns)
    output = ordered.to_numpy(dtype=float, copy=True)
    utc_days = (pd.DatetimeIndex(ordered.index).as_unit("ns").asi8 // 86_400_000_000_000)
    for row, day in zip(output, utc_days, strict=True):
        mask = np.isfinite(row)
        values = row[mask]
        row[~mask] = np.nan
        if len(values) < MIN_NAMES or np.ptp(values) == 0:
            row[:] = np.nan
        else:
            rng = np.random.default_rng([seed, int(day), draw])
            row[mask] = rng.permutation(values)
    return pd.DataFrame(output, index=scores.index, columns=columns).reindex(columns=scores.columns)


def dependence(series, hold):
    calendar = pd.date_range(series.index.min(), series.index.max(), freq="D")
    values = series.reindex(calendar)
    n = int(values.count())
    acf, integrated = {}, 1.0
    accumulating = True
    for lag in range(1, hold + 1):
        previous = values.shift(lag)
        paired = values.notna() & previous.notna()
        sample = values[paired]
        old = previous[paired]
        rho = float(sample.corr(old)) if len(sample) > 2 and sample.std() > 0 and old.std() > 0 else None
        acf[str(lag)] = rho
        accumulating = accumulating and rho is not None and rho > 0
        if accumulating:
            integrated += 2 * rho
    return dict(acf=acf, valid_days=n, valid_days_over_h=n / hold,
                autocorrelation_effective_n=n / integrated)


class Resampling:
    """One shared v6 calendar plan with a separate estimation scope for the point."""

    def __init__(self, anchor, registration):
        spec = registration["inference"]
        self.segments = spec["segments"]
        self.block = spec["block_days"]
        self.alpha = spec["alpha_per_tail"]
        windows = inference._segment_windows(anchor, self.segments)
        self.plans = inference._plan(windows, self.block, spec["draws"],
                                     np.random.default_rng(spec["seed"]))

    def summary(self, series, *, paired=None):
        values = series.where(paired) if paired is not None else series
        payload = {}
        covered = []
        for window, indices in self.plans:
            sample = values.reindex(window["calendar"]).to_numpy(dtype=float)
            observed = sample[np.isfinite(sample)]
            if not len(observed):
                continue
            draws = inference._draw_means(sample, indices)
            # The concurrent v6 refactor removed a second, unused count array.
            if isinstance(draws, tuple):
                draws = draws[0]
            payload[id(window)] = {"draws": draws, "days": len(observed)}
            covered.extend(observed)
        pooled = np.array([])
        blocks = 0
        if len(payload) == len(self.segments) and min(k["days"] for k in payload.values()) >= 2:
            if len(signature(inference._pool).parameters) == 2:
                pooled = inference._pool([k["draws"] for k in payload.values()],
                                         [k["days"] for k in payload.values()])
                blocks = sum(len(window["calendar"]) // self.block for window, _ in self.plans)
            else:
                pooled, meta = inference._pool(self.plans, payload, self.block)
                blocks = meta["blocks"]
        return {
            "mean": number(values.mean()), "valid_days": int(values.count()),
            "fold_coverage_mean": float(np.mean(covered)) if covered else None,
            "fold_coverage_days": len(covered), "blocks": blocks,
            "ci90": [quantile(pooled, self.alpha), quantile(pooled, 1 - self.alpha)],
            "bootstrap_se": number(pooled.std(ddof=1)) if len(pooled) > 1 else None,
            "draws_used": len(pooled),
        }


def number(value):
    return float(value) if np.isfinite(value) else None


def quantile(values, q):
    return float(np.quantile(values, q)) if len(values) else None


def distribution(values):
    data = np.asarray(values, dtype=float).ravel()
    data = data[np.isfinite(data)]
    return {"n": len(data), "mean": number(data.mean()) if len(data) else None,
            "std": number(data.std()) if len(data) else None,
            **{key: quantile(data, q) for key, q in
               (("min", 0), ("p05", .05), ("p25", .25), ("median", .5),
                ("p75", .75), ("p95", .95), ("max", 1))}}


BAR_COLUMNS = ("open", "high", "low", "close", "volume", "quote_volume",
               "trade_count", "taker_buy_quote_volume")
DAILY_FIELDS = ("buy", "sell", "quote", "vwap", "bar_count", "high", "low",
                "trades", "max_quote")


def aggregate_partition(path, first, last):
    """Return same-day sufficient statistics with the v6 bar validity rules."""
    bars = pd.read_parquet(path, columns=["date", "close_time", *BAR_COLUMNS],
                           filters=[("date", ">=", first),
                                    ("date", "<", last + pd.Timedelta(days=1))])
    if bars.empty:
        return pd.DataFrame(columns=DAILY_FIELDS, index=pd.DatetimeIndex([]))
    bars = bars.sort_values("date")
    stamp = pd.DatetimeIndex(pd.to_datetime(bars.date, utc=True)).as_unit("ns")
    close_stamp = pd.DatetimeIndex(pd.to_datetime(bars.close_time, utc=True)).as_unit("ns")
    if stamp.has_duplicates:
        raise ValueError(f"duplicate five-minute timestamp: {path}")
    day_ns = 86_400_000_000_000
    bar_ns = 300_000_000_000
    dates = stamp.asi8 // day_ns
    uniques, starts, counts = np.unique(dates, return_index=True, return_counts=True)
    complete = counts == 288
    indices = starts[complete, None] + np.arange(288)
    day_starts = uniques[complete] * day_ns
    expected = day_starts[:, None] + np.arange(288) * bar_ns
    o, high, low, c, base, quote, trades, buy = bars[list(BAR_COLUMNS)].to_numpy(float)[indices].transpose(2, 0, 1)
    active = (base > 0) & (quote > 0) & (trades > 0)
    idle = ((base == 0) & (quote == 0) & (trades == 0) & (buy == 0)
            & (o == high) & (high == low) & (low == c))
    vwap = np.divide(quote, base, out=np.zeros_like(base), where=active)
    valid = ((stamp.asi8[indices] == expected)
             & (close_stamp.asi8[indices] == expected + bar_ns - 1_000_000)
             & (active | idle) & (o > 0) & (c > 0) & (low > 0) & (high > 0)
             & (buy >= 0) & (buy <= quote * (1 + 1e-10))
             & (low <= np.minimum(o, c)) & (high >= np.maximum(o, c))
             & (~active | ((vwap >= low * (1 - 1e-8)) & (vwap <= high * (1 + 1e-8)))))
    valid &= np.isfinite(np.stack([o, high, low, c, base, quote, trades, buy])).all(axis=0)
    q = quote.sum(axis=1)
    b = base.sum(axis=1)
    keep = valid.all(axis=1) & (q > 0) & (b > 0)
    take = buy.sum(axis=1)[keep]
    return pd.DataFrame({
        "buy": take, "sell": q[keep] - take, "quote": q[keep],
        "vwap": q[keep] / b[keep], "bar_count": 288,
        "high": high.max(axis=1)[keep], "low": low.min(axis=1)[keep],
        "trades": trades.sum(axis=1)[keep], "max_quote": quote.max(axis=1)[keep],
    }, index=pd.DatetimeIndex(day_starts[keep].astype("datetime64[ns]")))


def day_aggregates(stage):
    first, last = stage.open.index[[0, -1]]
    last = min(last, pd.Timestamp(common.WINDOW[1]))
    axes = {"index": stage.open.index, "columns": stage.open.columns, "dtype": float}
    result = {field: pd.DataFrame(**axes) for field in DAILY_FIELDS}
    for path in stage.dp.intraday_source_paths(start=first, end=last):
        if path.suffix != ".parquet":
            continue
        daily = aggregate_partition(path, first, last)
        symbol = path.parent.name
        for field in result:
            result[field].loc[daily.index, symbol] = daily[field].to_numpy()
    exclusions = stage.dp.intraday_dir / "quality_exclusions.json"
    if exclusions.is_file():
        for row in common.load(exclusions):
            day, symbol = pd.Timestamp(row["date"]), row["symbol"]
            if first <= day <= last and symbol in stage.open.columns:
                for frame in result.values():
                    frame.loc[day, symbol] = np.nan
    return result


def score_days(daily, eligible):
    quote = daily["quote"]
    vwap = daily["vwap"]
    parts = (
        (.5, (daily["buy"] - daily["sell"]) / quote),
        (.25, (daily["high"] + daily["low"]) / (2 * vwap) - 1),
        (.125, daily["trades"] / quote),
        (-.125, daily["max_quote"] / quote),
    )
    valid = eligible & daily["bar_count"].eq(288)
    raw = sum(weight * frame.where(valid).rank(axis=1, pct=True) for weight, frame in parts)
    return flow._smooth(raw, eligible)


def signal_state(cutoff=None):
    stage = flow.stage(with_labels=False, cutoff=cutoff)
    built = flow.panels(stage)
    support = flow.common_support(built)
    daily = day_aggregates(stage)
    day = score_days(daily, built["eligible"]).where(support)
    candidate = built["smoothed"][flow.CANDIDATE].where(support)
    residual, fraction = orthogonalize(candidate, day)
    shuffle = shuffle_scores(day)
    return dict(day=day, candidate=candidate, residual=residual, fraction=fraction,
                shuffle=shuffle, support=support, eligible=built["eligible"], daily=daily)


def read_cache():
    ledger = common.load(LEDGER / "ledger.json")
    daily = pd.read_csv(LEDGER / "daily_all_costs.csv", index_col="date", parse_dates=["date"])
    accounts, gross_accounts, cached_ic = {}, {}, {}
    start, end = map(pd.Timestamp, common.WINDOW)
    for arm in ARMS:
        prefix = LEDGER / f"{common.STAGE}_{arm}"
        read = lambda suffix: pd.read_csv(f"{prefix}_{suffix}.csv", index_col="date", parse_dates=["date"])
        account = read("long_short_all_costs")
        gross = read("long_short_gross")
        ic = read("ic")["rank_ic"]
        if (not account.index.to_series().between(start, end).all()
                or not gross.index.to_series().between(start, end).all()
                or not ic.index.to_series().between(start, end - pd.Timedelta(days=4)).all()):
            raise ValueError("cached account or IC extends outside the frozen maturity")
        accounts[arm] = account_components(account)
        gross_accounts[arm] = gross["return"]
        cached_ic[arm] = ic
        np.testing.assert_allclose(daily[arm], accounts[arm].net.reindex(daily.index),
                                   rtol=0, atol=TOL)
        np.testing.assert_allclose(accounts[arm].net.mean() * BP, ledger["means_bp"][arm],
                                   rtol=0, atol=TOL)
    return ledger, daily, accounts, gross_accounts, cached_ic


def cost_attribution(accounts, gross_accounts, resampling, paired):
    result = {}
    for arm, account in accounts.items():
        gross = account.gross.mean()
        cost = -account.cost_signed.mean()
        ratio = cost / gross if gross != 0 else np.nan
        result[arm] = {
            "gross_bp_per_day": float(gross * BP), "cost_bp_per_day": float(cost * BP),
            "net_bp_per_day": float(account.net.mean() * BP), "cost_over_gross": number(ratio),
            "fee_bp_per_day": float(account.fee.mean() * BP),
            "slippage_bp_per_day": float(account.slippage.mean() * BP),
            "funding_drag_bp_per_day": float(-account.funding.mean() * BP),
            "turnover_mean_daily": float(account.turnover.mean()),
            "gross_paired": resampling.summary(account.gross * BP, paired=paired),
            "archived_gross_scenario": resampling.summary(gross_accounts[arm] * BP, paired=paired),
            "max_daily_reconciliation_error_return": float(
                (account.gross + account.cost_signed - account.net).abs().max()),
            "cost_exceeds_positive_gross": bool(gross > 0 and ratio > 1),
        }
    return result


def support_disagreement(full, truncated, days):
    columns = full.columns.union(truncated.columns)
    left = full.reindex(index=days, columns=columns, fill_value=False)
    right = truncated.reindex(index=days, columns=columns, fill_value=False)
    return int(left.ne(right).to_numpy().sum())


def signal_checks(full, truncated_states, registration):
    paths = (Path(__file__), *sorted((OUTPUT / "scripts").glob("*.py")))
    hits = [{"file": str(path.relative_to(common.ROOT)), "line": i, "pattern": key}
            for path in paths for i, line in enumerate(path.read_text().splitlines(), 1)
            for key, pattern in lookahead.PATTERNS if pattern.search(line)]
    dynamic = {}
    for cutoff, truncated in truncated_states.items():
        print(f"  cutoff {cutoff}", flush=True)
        days = full["day"].loc[:cutoff].index
        dynamic[cutoff] = {
            key: lookahead._diff_pair(full[key], truncated[key], days,
                                      tol=registration["tolerances"]["cutoff"])
            for key in ("day", "candidate", "residual", "shuffle")
        }
        dynamic[cutoff]["daily_inputs"] = {
            key: lookahead._diff_pair(full["daily"][key].where(full["eligible"]),
                                      truncated["daily"][key].where(truncated["eligible"]), days,
                                      tol=registration["tolerances"]["cutoff"])
            for key in DAILY_FIELDS
        }
        dynamic[cutoff]["support_mask_diff"] = support_disagreement(
            full["support"], truncated["support"], days)
        dynamic[cutoff]["rank_variance_fraction"] = lookahead._diff_pair(
            full["fraction"].to_frame(), truncated["fraction"].to_frame(), days, tol=TOL)
        if (dynamic[cutoff]["support_mask_diff"]
                or any(not dynamic[cutoff][key]["clean"]
                       for key in ("day", "candidate", "residual", "shuffle", "rank_variance_fraction"))
                or any(not row["clean"] for row in dynamic[cutoff]["daily_inputs"].values())):
            raise ValueError(f"signal cutoff invariance failed at {cutoff}: {dynamic[cutoff]}")
    if hits:
        raise ValueError(f"static look-ahead patterns: {hits}")
    return {"static": {"hits": hits, "files": [str(path.relative_to(common.ROOT)) for path in paths]},
            "dynamic": dynamic, "evaluation_only":
            "forward_open 未在真实数据调用；合成验证同时检查开盘缺口、期限越界和 IC 截断不变性。"}


def decomposition(state, resampling, signal_ic):
    start = common.WINDOW[0]
    candidate = state["candidate"].loc[start:]
    day = state["day"].loc[start:]
    intersection = candidate.where(day.notna()).notna()
    residual = state["residual"].loc[start:]
    rank_x = day.where(intersection).rank(axis=1, pct=True)
    rank_y = candidate.where(intersection).rank(axis=1, pct=True)
    rho = rank_ic(candidate, day)
    fractions = state["fraction"].loc[start:]
    used = residual.notna()
    variance_in = rank_y.where(used).var(axis=1, ddof=0).mul(used.sum(axis=1)).sum()
    variance_out = residual.pow(2).sum().sum()
    null_at_draw = []
    shuffled_ic = None
    for draw in range(256):
        shuffled = state["shuffle"].loc[start:] if draw == 0 else shuffle_scores(day, draw=draw)
        sample = rank_ic(candidate, shuffled)
        null_at_draw.append(number(sample.mean()))
        if draw == 0:
            shuffled_ic = resampling.summary(sample)
    all_ic = {name: resampling.summary(series) for name, series in signal_ic.items()}
    all_ic.update({name: {"status": "unavailable", "ci90": [None, None], "reason": UNAVAILABLE}
                   for name in EXTRA_ARMS})
    return {
        "spearman_candidate_vs_day_only": resampling.summary(rho),
        "residual_distribution": distribution(residual),
        "residual_variance_fraction_daily": distribution(fractions),
        "residual_variance_fraction_pooled_sums_of_squares": number(variance_out / variance_in),
        "residual_max_abs_pearson_vs_day_rank": number(residual.corrwith(rank_x, axis=1).abs().max()),
        "shuffle_null": {"metric": "time mean of daily candidate-vs-shuffle Spearman, not forward IC",
                         "draw_count": len(null_at_draw), "empirical": distribution(null_at_draw),
                         "draw_means": null_at_draw, "draw_zero": shuffled_ic,
                         "undefined_days": int((~state["shuffle"].loc[start:].notna().any(axis=1)).sum()),
                         "forward_rank_ic_null": None},
        "rank_ic_h3": all_ic,
        "residual_ci_contains_zero": None,
        "residual_ci_within_equivalence_band": None,
    }


def liquidity_regime(state):
    previous = state["daily"]["quote"].where(state["support"]).median(axis=1).shift(1)
    percentile = previous.rolling(90, min_periods=30).rank(pct=True)
    return pd.cut(percentile, [0, 1 / 3, 2 / 3, 1], labels=["low", "mid", "high"])


def sensitivity(account, resampling, regime):
    levels = {}
    for cost in (15, 8, 5):
        net = (account.gross + account.funding) * BP - cost * account.turnover
        if cost == 15:
            np.testing.assert_allclose(net, account.net * BP, atol=TOL * BP, rtol=0)
        strata = {str(level): resampling.summary(net.where(regime.eq(level)))
                  for level in regime.cat.categories}
        levels[str(cost)] = {"all": resampling.summary(net), "liquidity_date_strata": strata}
    return levels


def overlap_stats(series, resampling, hold):
    days = series.index.as_unit("ns").asi8 // 86_400_000_000_000
    full = resampling.summary(series)
    phases = {str(phase): resampling.summary(series.where(days % hold == phase))
              for phase in range(hold)}
    return {"dependence": dependence(series, hold), "all_dates_block_bootstrap": full,
            "nonoverlapping_phases": phases}


def horizon_diagnostics(state, accounts, cache_ic, account_plan, signal_plan, ledger):
    regime = liquidity_regime(state)
    arm_stats = {}
    for arm in (*ARMS, *EXTRA_ARMS):
        entries = {str(h): {"rank_ic": None, "mean_net_bp_per_day": None, "gross_bp_per_day": None,
                            "reason": UNAVAILABLE} for h in HORIZONS}
        arm_stats[arm] = {"horizons": entries, "gross_half_life_days": None,
                         "peak_net_h": None, "peak_minus_h3_bp_per_day": None}
        if arm not in accounts:
            continue
        account = accounts[arm]
        entries["3"] = {
            "rank_ic": signal_plan.summary(cache_ic[arm]),
            "mean_net_bp_per_day": float(account.net.mean() * BP),
            "gross_bp_per_day": float(account.gross.mean() * BP),
            "turnover_mean_daily": float(account.turnover.mean()),
            "turnover_dependence": dependence(account.turnover, 3),
            "net_dependence": dependence(account.net, 3),
            "rank_ic_overlap": overlap_stats(cache_ic[arm], signal_plan, 3),
            "sensitivity": sensitivity(account, account_plan, regime),
        }
    spread = (accounts[flow.CANDIDATE].net - accounts[flow.CONTROL_SIMPLE].net) * BP
    return {"arms": arm_stats, "h3_primary_account_spread": overlap_stats(spread, account_plan, 3),
            "archived_plugin_se_bp_per_day": ledger["primary"]["se_block_bp"],
            "share_of_archived_se_due_to_horizon_overlap": None,
            "overlap_limitation": "原账户为单锚点 3 日调仓。相位抽薄改变样本量和日期组成，SE 差异无法因果归因于重叠。",
            "sensitivity_notice": "采用任一情景需另起预注册轮次"}


def breadth_diagnostics(state, cache_ic):
    start, end = common.WINDOW
    support = state["support"].loc[start:end]
    eligible = state["eligible"].loc[start:end]
    valid_daily = state["daily"]["quote"].notna()
    historical_depth = {
        str(symbol): {"first": str(dates[0].date()), "last": str(dates[-1].date()),
                      "observed_valid_days": len(dates), "calendar_span_days": (dates[-1] - dates[0]).days + 1,
                      "valid_days_in_window": int(valid_daily.loc[start:end, symbol].sum())}
        for symbol in valid_daily if len(dates := valid_daily.index[valid_daily[symbol]])
    }
    archive_start = "2023-07"
    archive_end = "2025-12"
    months = pd.period_range(archive_start, archive_end, freq="M").astype(str)
    archive_depth = {}
    for symbol_path in sorted((common.FIVE_MIN / "klines").iterdir()):
        present = [month for month in months if (symbol_path / f"{month}.parquet").is_file()]
        if present:
            archive_depth[symbol_path.name] = {"first_month": present[0], "last_month": present[-1],
                                               "partitions": len(present),
                                               "window_partitions": sum(m >= "2024-01" for m in present)}
    multiplier = (18.98 / 2) ** 2
    median_names = float(support.sum(axis=1).median())
    symbols = sum(d["valid_days_in_window"] > 0 for d in historical_depth.values())
    archive_window_symbols = sum(d["window_partitions"] > 0 for d in archive_depth.values())
    required = float(median_names * multiplier)
    return {
        "common_support_daily": distribution(support.sum(axis=1)),
        "eligible_daily": distribution(eligible.sum(axis=1)),
        "common_support_unique_symbols": int(support.any(axis=0).sum()),
        "valid_5m_symbols_in_frozen_axes": symbols,
        "valid_depth_by_symbol": historical_depth,
        "archive_monthly_presence_by_symbol": archive_depth,
        "archive_nominal_symbol_upper_bound_in_window": archive_window_symbols,
        "planning": {
            "current_days": 706, "current_mde_bp_day": 18.98, "target_mde_bp_day": 2,
            "multiplier": multiplier, "days_needed_exact": 706 * multiplier,
            "days_needed_ceiling": int(np.ceil(706 * multiplier)),
            "archived_candidate_h3_mean_rank_ic": number(cache_ic[flow.CANDIDATE].mean()),
            "current_median_names": median_names, "names_needed_exact": required,
            "names_needed_ceiling": int(np.ceil(required)),
            "required_breadth_exceeds_archive_upper_bound": bool(required > archive_window_symbols),
            "symbol_holdout": {"nominal_fit": 60, "nominal_evaluation_units_upper_bound": 34,
                               "actual_effective_independent_units": None,
                               "detail": "符号共同因子与时间依赖会降低有效独立单元数。未执行留出。"},
            "assumptions": "固定 IC、收益波动与依赖结构。广度估算额外假定独立有效广度同比增长，且方差按 1/B 缩放。日级 IC 不足以识别 IC 到 bp 的转换。",
        },
    }


def protected_receipts(registration):
    paths = set(registration["source_sha256"]) | set(common.LEDGER_PATH_FILES)
    current = {name: common.sha256_file(common.ROOT / name) for name in sorted(paths)}
    changed = [name for name, digest in registration["source_sha256"].items()
               if current[name] != digest]
    for name in changed:
        if name.startswith(("Reinforcement_Learning/runs/", "Reinforcement_Learning/audits/")):
            raise ValueError(f"registered archived input changed: {name}")
    return current, changed


def run():
    path = OUTPUT / "registration.json"
    registration = common.load(path)
    if registration["labels"]["new_queries"] != 0 or registration["window"] != list(common.WINDOW):
        raise ValueError("registration must retain the zero-label window")
    before, pre_run_drift = protected_receipts(registration)
    ledger, daily, accounts, gross_accounts, ic = read_cache()
    account_plan = Resampling(daily, registration)
    signal_plan = Resampling(pd.DataFrame(ic), registration)
    paired = daily[[flow.CANDIDATE, flow.CONTROL_SIMPLE]].notna().all(axis=1)
    print("A: frozen account arithmetic", flush=True)
    cost = cost_attribution(accounts, gross_accounts, account_plan, paired)
    print("B/D: label-free signals and archive breadth", flush=True)
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        full_signal = pool.submit(signal_state)
        cutoff_signals = {cutoff: pool.submit(signal_state, cutoff)
                          for cutoff in registration["dynamic_cutoffs"]}
        state = full_signal.result()
        # The original accounting support receipt includes warmup dates.
        # Metrics below still use the registered development window.
        support = state["support"]
        support_receipt = {"coin_days": int(support.to_numpy().sum()),
                           "days": int(support.any(axis=1).sum()),
                           "median_names": float(support.sum(axis=1).median())}
        if support_receipt != ledger["common_support"]:
            raise ValueError(f"recomputed support {support_receipt} differs from the frozen receipt")
        decomposition_result = decomposition(state, signal_plan, ic)
        breadth = breadth_diagnostics(state, ic)
        print("C: cached horizon and sensitivity", flush=True)
        horizon = horizon_diagnostics(state, accounts, ic, account_plan, signal_plan, ledger)
        print("Static and dynamic look-ahead checks", flush=True)
        truncated = {cutoff: job.result() for cutoff, job in cutoff_signals.items()}
        decomposition_result["lookahead"] = signal_checks(state, truncated, registration)
    after, _ = protected_receipts(registration)
    if before != after:
        raise ValueError("a protected file changed during diagnostic execution")
    decomposition_result["input_provenance"] = {
        "source_drift_since_registration": pre_run_drift,
        "runtime_code_sha256": {name: before[name] for name in pre_run_drift},
        "archive_unchanged": True, "runtime_inputs_stable_during_run": True,
        "common_support_receipt_matched": ledger["common_support"],
    }
    context = {"scope": SCOPE, "window": list(common.WINDOW),
               "registration_sha256": common.sha256_file(path),
               "new_label_queries": 0, "protected_inputs_verified": len(before)}
    outputs = {
        "cost_attribution.json": {"arms": cost, "original_primary_pair_dates": int(paired.sum()),
                                  "units": "bp/day except ratios, turnover and reconciliation error"},
        "decomposition.json": decomposition_result,
        "horizon.json": horizon,
        "breadth.json": breadth,
    }
    for name, output in outputs.items():
        write_result(name, {**context, **output})
    print(f"Saved {len(outputs)} diagnostics to {OUTPUT}", flush=True)
