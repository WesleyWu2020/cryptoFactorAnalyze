"""Point-in-time DataProvider, label, account and metrics adapters."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.backtest import run_backtest, run_target_backtest
from factor_common.data_provider import DataProvider
from factor_common.grouping import target_weights
from factor_common.labels import label_dates, make_labels
from factor_common.metrics import _daily_ic, _ic_summary, _scenario_block, summarize_returns
from factor_common.profiles import resolve_profile
from factor_common.value_engine import _quality_mask_from_frame

from .grammar import ALL_EXT_FEATURES, EXT_FEATURES, FEATURE_SETS, Evaluator, RAW_FIELDS
from .pool import daily_ic, finite_mean, normalize

EXECUTION_PRICE_POLICY = "strict_observed_open"
FORCE_EXIT_PRICE_POLICY = "strict_observed_open+force_exit_last_valid_open"
MISSING_OPEN_POLICIES = {"halt": EXECUTION_PRICE_POLICY,
                         "force_exit_last_valid": FORCE_EXIT_PRICE_POLICY}
DEFAULT_MISSING_OPEN_POLICY = "halt"


def _checked_missing_open_policy(value):
    if not isinstance(value, str) or value not in MISSING_OPEN_POLICIES:
        allowed = ", ".join(sorted(MISSING_OPEN_POLICIES))
        raise ValueError(f"missing_open_policy must be one of: {allowed}")
    return value


def resolve_missing_open_policy(config=None, override=None):
    """Effective policy for holdings whose execution open is unavailable.

    ``halt`` keeps the historical strict behaviour (``unpriceable_held_position``).
    ``force_exit_last_valid`` still quarantines placeholder opens, but closes a
    held position at its last valid observed open (fee, slippage and the
    ``unpriceable_forced_exit`` order row included) instead of halting the account.
    """
    if override is not None:
        return _checked_missing_open_policy(override)
    if config is None:
        return DEFAULT_MISSING_OPEN_POLICY
    return _checked_missing_open_policy(config.get("missing_open_policy", DEFAULT_MISSING_OPEN_POLICY))


def execution_price_policy(config=None, override=None):
    return MISSING_OPEN_POLICIES[resolve_missing_open_policy(config, override)]

INITIAL_FORMULAS = {
    "lnamihud_20d": "Log(TsMean(amihud, 20))",
    "lnto_20d": "TsMean(log_relative_quote_volume, 20)",
    "vol_20d": "TsStd(ret1, 20)",
    "ret_20d": "TsPct(close, 20)",
    "ppreversal": "VwapReversal(TsSum(quote_volume, 5), TsSum(volume, 5), TsSum(quote_volume, 60), TsSum(volume, 60))",
}


def frame_hash(frame):
    h = hashlib.sha256()
    h.update(repr((list(frame.columns), list(map(str, frame.dtypes)))).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True, categorize=True).to_numpy().tobytes())
    return h.hexdigest()


def _eligible(context, eligible):
    opening = context["open"]
    close = context["close"]
    return eligible & np.isfinite(opening) & (opening > 0) & np.isfinite(close) & (close > 0)


def aggregate_values(evaluator, ensembles, grammar):
    if not ensembles:
        raise ValueError("an ensemble must contain at least one frozen pool")
    eligible = evaluator.eligible.to_numpy()
    average = np.zeros(eligible.shape)
    for members in ensembles:
        result = np.zeros(eligible.shape)
        for member in members:
            node = grammar.parse_rpn(("BEG", *member["rpn"], "SEP"))
            if node.record() != member["ast"] or node.formula() != member["formula"]:
                raise ValueError("frozen AST, RPN and formula disagree")
            values = normalize(evaluator(node).to_numpy(dtype=float), eligible, fill=True)
            result += member["weight"] * np.where(eligible, values, 0.0)
        average += normalize(result, eligible, fill=True)
    frame = evaluator.eligible
    return pd.DataFrame(average / len(ensembles), index=frame.index, columns=frame.columns)


def wrapper_values(context, ensembles, grammar, history_start):
    index = context["open"].index
    sliced = {key: frame.loc[history_start:] for key, frame in context.items()}
    evaluator = Evaluator(sliced, _eligible(sliced, sliced["__eligible__"]),
                          features=grammar.feature_names)
    return aggregate_values(evaluator, ensembles, grammar).reindex(index)


class Stage:
    def __init__(self, path, config, name, *, cutoff=None, with_labels=True,
                 feature_set="legacy", ext_path=None):
        self.config = config
        self.name = name
        self.feature_set = feature_set
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"unknown feature_set {feature_set!r}")
        start, maturity = config["stages"][name]
        self.start = pd.Timestamp(start)
        maturity = pd.Timestamp(maturity)
        self.maturity = maturity if cutoff is None else min(pd.Timestamp(cutoff), maturity)
        history_start = config["history_start"]
        self.dp = DataProvider(path, as_of=self.maturity)
        self.context = {field: self.dp.get_single_data(field, start=history_start, end=self.maturity)
                        for field in RAW_FIELDS}
        self.open = self.context["open"]
        dates, columns = self.open.index, self.open.columns
        self.quality = self.dp.get_quality(start=history_start, end=self.maturity, symbols=columns)
        self.universe = self.dp.get_universe(start=history_start, end=self.maturity)
        quality = _quality_mask_from_frame(self.quality, expected=(dates, columns))
        self.eligible = _eligible(self.context, self.universe & quality)
        if feature_set != "legacy":
            source = Path(ext_path) if ext_path is not None else Path(path).with_name("market_snapshot_ext.h5")
            from .mining.snapshot_ext import read_feature_panels
            needed = tuple(n for n in FEATURE_SETS[feature_set] if n in ALL_EXT_FEATURES)
            for name, panel in read_feature_panels(source, needed).items():
                self.context[name] = panel.reindex(index=dates, columns=columns)
        self.evaluator = Evaluator(self.context, self.eligible,
                                   cache_size=64 if name == "train" else 12,
                                   features=FEATURE_SETS[feature_set])
        self.profile = resolve_profile("perp_1d", {"rebalance_days": config["rebalance_days"], **config["execution"]})
        self.labels = None
        if with_labels:
            self.labels, self.score_dates = self.label_panel(config["label_days"])
            sliced = np.flatnonzero(self.score_dates)
            self.sample = (sliced[::config["train_stride"]] if name == "train" else sliced)
            if not len(self.sample):
                raise ValueError(f"no mature {name} dates")

    def label_panel(self, horizon):
        usable_open = self.open.where(np.isfinite(self.open) & (self.open > 0))
        values = make_labels(usable_open, horizon)
        _, exits = label_dates(values.index, horizon)
        selected = (values.index >= self.start) & (exits <= self.maturity)
        values = values.where(self.eligible)
        values.loc[~selected] = np.nan
        if self.config["label_transform"] == "cross_section_zscore":
            values = pd.DataFrame(normalize(values.to_numpy(), self.eligible.to_numpy(), fill=False),
                                  index=values.index, columns=values.columns)
        return values, selected

    def fingerprints(self, *, accounts=False):
        result = {key: frame_hash(frame) for key, frame in self.context.items()}
        result.update(eligible=frame_hash(self.eligible), universe=frame_hash(self.universe),
                      quality=frame_hash(self.quality))
        if self.labels is not None:
            result["scoring_labels"] = frame_hash(self.labels)
        if accounts:
            result["funding_events"] = frame_hash(self.events())
        return result

    def events(self):
        if not hasattr(self, "_events"):
            self._events = self.dp.get_funding(start=self.start, end=self.maturity, symbols=self.open.columns)
        return self._events

    def values(self, ensembles, grammar):
        return aggregate_values(self.evaluator, ensembles, grammar)

    def data_summary(self):
        dates = self.open.index[self.sample]
        eligible = self.eligible.iloc[self.sample]
        return {"maturity": self.maturity.date().isoformat(), "first_signal": dates[0].date().isoformat(),
                "last_signal": dates[-1].date().isoformat(), "sampled_dates": len(dates),
                "columns": len(self.open.columns), "active_symbols": int(eligible.any().sum()),
                "eligible_coin_days": int(eligible.to_numpy().sum()),
                "label_coin_days": int(np.isfinite(self.labels.iloc[self.sample]).to_numpy().sum())}


def validation_pearson(values, stage):
    return finite_mean(daily_ic(values.to_numpy()[stage.sample], stage.labels.to_numpy()[stage.sample])[0])


def audit_ic(values, labels):
    expected = _daily_ic(values, labels).set_index("date").reindex(values.index)
    actual_ic, counts = daily_ic(values.to_numpy(), labels.to_numpy())
    actual_rank, rank_counts = daily_ic(values.to_numpy(), labels.to_numpy(), rank=True)
    expected_counts = (np.isfinite(values) & np.isfinite(labels)).sum(axis=1).to_numpy()
    valid = expected.ic.notna().to_numpy()
    np.testing.assert_array_equal(np.isfinite(actual_ic), valid)
    np.testing.assert_array_equal(np.isfinite(actual_rank), expected.rank_ic.notna().to_numpy())
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(rank_counts, expected_counts)
    np.testing.assert_array_equal(counts[valid], expected.n_pairs.to_numpy()[valid])
    np.testing.assert_allclose(actual_ic, expected.ic, atol=1e-12, rtol=0, equal_nan=True)
    np.testing.assert_allclose(actual_rank, expected.rank_ic, atol=1e-12, rtol=0, equal_nan=True)
    return {"n_dates": int(valid.sum()), "na_dates": int((~valid).sum()),
            "all_date_pair_counts_equal": True, "pearson_max_abs_diff": float(np.max(
                np.abs(actual_ic[valid] - expected.ic.to_numpy()[valid]), initial=0.0)),
            "rank_max_abs_diff": float(np.max(np.abs(actual_rank[valid] - expected.rank_ic.to_numpy()[valid]),
                                             initial=0.0))}


def target_account(targets, opens, events, quality, profile, *, signal_start, signal_end,
                   strict_execution_prices=False, force_exit_on_missing_open=False):
    if force_exit_on_missing_open and not strict_execution_prices:
        raise ValueError("force_exit_on_missing_open requires strict_execution_prices")
    anchor = pd.Timestamp(profile.anchor_date)
    delay = pd.Timedelta(days=profile.signal_delay_days)
    grid = (targets.index + delay - anchor).days % profile.rebalance_days == 0
    active = grid & (targets.index >= signal_start) & (targets.index <= signal_end) & targets.notna().any(axis=1)
    dates = targets.index[np.asarray(active)]
    if len(dates):
        last = dates[-1]
        exit_signal = last + pd.Timedelta(days=profile.rebalance_days)
        if exit_signal + delay in opens.index:
            # The explicit-target API needs a separate zero row for the final next-open liquidation.
            targets = targets.copy()
            targets.loc[targets.index > last] = np.nan
            targets.loc[exit_signal] = 0.0
            signal_end = last
    kwargs = {"signal_start": signal_start, "signal_end": signal_end}
    if strict_execution_prices:
        kwargs["strict_execution_prices"] = True
    if force_exit_on_missing_open:
        kwargs["force_exit_on_missing_open"] = True
    return run_target_backtest(targets, opens, events, quality, profile, **kwargs)


def _account_metrics(account, stage):
    metrics = {}
    for name, scenario in account["scenarios"].items():
        report = _scenario_block(scenario, stage.maturity, periods_per_year=stage.profile.periods_per_year)
        diag = scenario.get("diagnostics", {})
        report["execution"] = {k: diag.get(k) for k in
                               ("halt_reason", "halt_date", "halt_detail", "failed_orders",
                                "liquidation_date", "liquidation_reached", "tail_evaluated_through")}
        ledger = scenario["ledger"]
        report["execution"]["last_successful_day"] = ledger.index[-1].date().isoformat() if len(ledger) else None
        if account["diagnostics"].get("no_usable_signals"):
            report.update(status="insufficient_data", full=None, in_sample=None, out_of_sample=None)
        report["execution"]["unpriceable_forced_exits"] = diag.get("unpriceable_forced_exits", [])
        rejected = scenario["orders"].loc[scenario["orders"].status.eq("failed"),
                                          ["date", "instrument", "side", "target_weight", "reason"]]
        report["execution"]["failed_order_details"] = rejected.to_dict("records")
        metrics[name] = report
    return metrics


def _matched_account_prefix(left, right, periods_per_year):
    if left.empty or right.empty or left.index[0] != right.index[0]:
        return None
    through = min(left.index[-1], right.index[-1])
    left = left.loc[:through, "return"]
    right = right.loc[:through, "return"]
    if not left.index.equals(right.index) or not left.index.equals(pd.date_range(left.index[0], through)):
        return None
    x = summarize_returns(left, periods_per_year=periods_per_year)
    y = summarize_returns(right, periods_per_year=periods_per_year)
    return {"start": left.index[0].date().isoformat(), "through": through.date().isoformat(),
            "days": len(left), "long_total_return": x["total_return"], "benchmark_total_return": y["total_return"],
            "long_minus_benchmark_total_return": x["total_return"] - y["total_return"]}


def completed_pair(left, right):
    """Full-window returns only when both books completed on the same calendar."""
    if any(book["status"] != "complete" or not book["diagnostics"]["liquidation_reached"]
           for book in (left, right)):
        return None
    x, y = (book["ledger"]["return"] for book in (left, right))
    if x.empty or not x.index.equals(y.index) or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None
    return x, y


def evaluate_stage(values, stage, ledger_dir: Path, portfolio, *, benchmark, include_accounts=False,
                   missing_open_policy=None):
    """Final statistics and ledgers are produced by factor_common."""
    force_exit = resolve_missing_open_policy(getattr(stage, "config", None), missing_open_policy) \
        == "force_exit_last_valid"
    reports = {}
    score_values = values.iloc[stage.sample]
    score_labels = stage.labels.iloc[stage.sample]
    common_daily = _daily_ic(score_values, score_labels)
    common_daily.to_csv(ledger_dir / f"{stage.name}_{portfolio}_ic.csv", index=False)
    reports["ic"] = _ic_summary(common_daily, periods_per_year=365)
    reports["reconciliation"] = audit_ic(score_values, score_labels)

    end = stage.maturity - pd.Timedelta(days=1 + stage.profile.rebalance_days)
    opens = stage.open.loc[stage.start:stage.maturity]
    values = values.loc[opens.index]
    events = stage.events()
    common = {"signal_start": stage.start, "signal_end": end, "strict_execution_prices": True}
    if force_exit:
        common["force_exit_on_missing_open"] = True
    profile = stage.profile
    if force_exit:
        # run_backtest has no missing-open policy switch; its explicit-target
        # path shares the same scheduled-grid and next-open accounting.
        spread = target_account(target_weights(values, profile)["long_short"],
                                opens, events, stage.quality, profile, **common)
    else:
        spread = run_backtest(values, opens, events, stage.quality, profile, **common)
    long_targets = target_weights(values, profile)["directional_long"]
    long_only = target_account(long_targets, opens, events, stage.quality, profile, **common)
    reports["last_backtest_signal"] = end.date().isoformat()
    for name, account in (("long_short", spread), ("long_only", long_only)):
        reports[name] = _account_metrics(account, stage)
        for scenario, payload in account["scenarios"].items():
            payload["ledger"].to_csv(ledger_dir / f"{stage.name}_{portfolio}_{name}_{scenario}.csv")
    reports["long_excess"] = {}
    reports["long_excess_prefix"] = {}
    bench = benchmark["metrics"]
    for s, long in reports["long_only"].items():
        left = long_only["scenarios"][s]["ledger"].index
        right = benchmark["dates"][s]
        dates_equal = left.equals(right)
        x, y = long["full"], bench[s]["full"]
        if not dates_equal or x is None or y is None or x["total_return"] is None or y["total_return"] is None:
            reports["long_excess"][s] = None
            reports["long_excess_prefix"][s] = _matched_account_prefix(
                long_only["scenarios"][s]["ledger"], benchmark["ledgers"][s], stage.profile.periods_per_year)
        else:
            reports["long_excess"][s] = {
                "long_minus_benchmark_total_return": x["total_return"] - y["total_return"],
                "long_minus_benchmark_annual_return": x["annual_return"] - y["annual_return"],
                "same_account_dates": dates_equal,
            }
    if include_accounts:
        return reports, {"long_short": spread, "long_only": long_only, "benchmark": benchmark}
    return reports


def evaluate_benchmark(stage, ledger_dir, *, missing_open_policy=None):
    """Equal-weight long benchmark on the same eligible pool and execution grid."""
    force_exit = resolve_missing_open_policy(getattr(stage, "config", None), missing_open_policy) \
        == "force_exit_last_valid"
    end = stage.maturity - pd.Timedelta(days=1 + stage.profile.rebalance_days)
    opens = stage.open.loc[stage.start:stage.maturity]
    eligible = stage.eligible.loc[opens.index]
    count = eligible.sum(axis=1)
    weights = eligible.astype(float).div(count.where(count >= stage.profile.n_groups), axis=0)
    options = {"signal_start": stage.start, "signal_end": end, "strict_execution_prices": True}
    if force_exit:
        options["force_exit_on_missing_open"] = True
    result = target_account(weights, opens, stage.events(), stage.quality, stage.profile,
                            **options)
    for scenario, payload in result["scenarios"].items():
        payload["ledger"].to_csv(ledger_dir / f"{stage.name}_benchmark_{scenario}.csv")
    return {"metrics": _account_metrics(result, stage),
            "dates": {s: payload["ledger"].index for s, payload in result["scenarios"].items()},
            "ledgers": {s: payload["ledger"] for s, payload in result["scenarios"].items()},
            "account": result}
