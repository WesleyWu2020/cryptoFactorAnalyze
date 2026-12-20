"""Training-only objectives from the same certified ledger used by replay.

Funding is evaluation evidence, never a feature. Continuous mode scores the
post-calibration quarters on one ledger; direction uses the first quarter.
"""
from dataclasses import asdict
import math

import numpy as np
import pandas as pd

from factor_common.backtest import run_backtest
from factor_common.metrics import _daily_ic, _ledger_summary, summarize_returns
from factor_common.profiles import resolve_profile
from .replay import _REPLAY_OVERRIDES
from .daily_intraday.expression import expression_hash
from .account_diagnostics import (observe_candidate_accounts, summarize_account,
                                  record_observation, clear_last, last_observation)


_RAW_ACCOUNT_CACHE_VERSION = 'raw_scenarios_v1'
_RAW_ACCOUNT_CACHE_BYTES = 64 * 1024 * 1024


def _telemetry_account_identity(panel, profile, start, end, kind):
    from .search_budget import telemetry_enabled
    if not telemetry_enabled():
        return None
    from .evaluator import _frame_fingerprint
    try:
        return {'account_kind': kind, 'signal_digest': _frame_fingerprint(panel),
                'window_start': str(start), 'window_end': str(end), 'profile': asdict(profile)}
    except Exception as exc:
        return {'identity_status': 'UNAVAILABLE', 'identity_error_type': type(exc).__name__}


def _account_frame_hash(frame):
    import hashlib
    h = hashlib.sha256(repr(tuple(frame.columns)).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return h.hexdigest()


def _account_input_key(panel, data, profile):
    import json
    return (data.fingerprint, data.audit.get("accounting_fingerprint"),
            str(data.stage.start), str(data.stage.end), _account_frame_hash(panel), _account_frame_hash(data.opens),
            _account_frame_hash(data.eligible), _account_frame_hash(data.funding_events), _account_frame_hash(data.accounting_quality),
            json.dumps(asdict(profile), sort_keys=True, default=str))


def _raw_account_budget(data, config):
    from .search_budget import current_budget
    if not getattr(config, 'raw_account_reuse', False):
        return None
    # The same frozen config also reaches screening/final accounting. Those
    # calls retain the uncached API and can never consume training entries.
    if data.stage.name not in {'train', 'walk_forward_train'}:
        return None
    budget = current_budget()
    if budget is None or budget.data is not data or budget.limit is None:
        raise ValueError('raw-account reuse requires the matching bounded training budget')
    return budget


def _preparation_account_key(panel, data, config, profile, kind, include_positions):
    """Cache only fold-local immutable preparation accounts, never selection state."""
    from .search_budget import current_budget
    # Check even when the older preparation cache could return immediately.
    _raw_account_budget(data, config)
    budget = current_budget()
    if not config.behavior_account_search or budget is None or not budget.preparing:
        return None
    if data.stage.name != "walk_forward_train":
        raise ValueError("shared preparation accounts require a bounded training stage")
    return (kind, include_positions, *_account_input_key(panel, data, profile))


def _account_result_size(value, *, overhead=False):
    """Conservative retained payload accounting, not process RSS."""
    import sys
    if isinstance(value, pd.DataFrame):
        return int(value.memory_usage(index=True, deep=True).sum()) + (sys.getsizeof(value) if overhead else 0)
    if isinstance(value, pd.Series):
        return int(value.memory_usage(index=True, deep=True)) + (sys.getsizeof(value) if overhead else 0)
    if isinstance(value, dict):
        return (sys.getsizeof(value) + sum(sys.getsizeof(k) for k in value) if overhead else 0) + sum(
            _account_result_size(v, overhead=overhead) for v in value.values())
    if isinstance(value, (tuple, list)):
        return (sys.getsizeof(value) if overhead else 0) + sum(_account_result_size(v, overhead=overhead) for v in value)
    if overhead and isinstance(value, np.ndarray):
        return sys.getsizeof(value) + value.nbytes
    return sys.getsizeof(value) if overhead else 64


def _cacheable_raw_account(result, end):
    if result.get('status') != 'complete' or set(result.get('scenarios', {})) != {'gross', 'trading_net', 'all_costs'}:
        return False
    for scenario in result['scenarios'].values():
        diag = scenario['diagnostics']
        if (scenario['status'] != 'complete' or scenario['ledger'].empty
                or not diag.get('liquidation_reached') or diag.get('final_quantities')
                or pd.Timestamp(diag['liquidation_date']) > end
                or (not scenario['positions'].empty and (scenario['positions'].iloc[-1] != 0).any())):
            return False
    return True


def _run_window_backtest_impl(panel, data, config, profile, start, end, signal_end, kind):
    """Reuse raw scenarios only; callers still run their original certification."""
    from collections import OrderedDict
    from copy import deepcopy
    from time import perf_counter_ns
    from .search_budget import run_accounted_backtest, record_cache_event
    budget = _raw_account_budget(data, config)
    from .frozen_preparation import current_preparation_bundle, frame_bytes_digest
    from .search_budget import current_budget
    bundle = current_preparation_bundle()
    preparation_key = None
    preparation_budget = current_budget()
    if bundle is not None and preparation_budget is not None and preparation_budget.preparing:
        if (data.stage.name != 'walk_forward_train' or preparation_budget.data is not data
                or preparation_budget.limit is None or not preparation_budget.separate_preparation):
            raise ValueError('frozen preparation requires matching bounded, separately charged walk-forward training')
        identity = (data.stage.name, str(start), str(end), str(signal_end),
            *_account_input_key(panel, data, profile), _account_frame_hash(data.quality_eligible),
            tuple((repr(f.index.names), repr(f.columns.names), repr(f.index.dtype), repr(tuple(f.dtypes)))
                  for f in (panel, data.opens, data.eligible, data.quality_eligible, data.funding_events, data.accounting_quality)))
        identity += (tuple(frame_bytes_digest(f) for f in (panel, data.opens, data.eligible,
            data.quality_eligible, data.funding_events, data.accounting_quality)),)
        preparation_key = bundle.key(identity, config, run_backtest)
        stats = preparation_budget.preparation_bundle_reuse
        if not stats:
            stats.update(requests=0, hits=0, misses=0, stores=0, origin_calls_reused=0, source_runs={})
        stats['requests'] += 1
        cached = bundle.read(preparation_key)
        if cached is not None:
            result, manifest = cached
            if not _cacheable_raw_account(result, end):
                raise ValueError('frozen preparation contains an uncertified raw account')
            stats['hits'] += 1
            stats['origin_calls_reused'] += manifest['origin_physical_calls']
            source = manifest['source_run_id']
            stats['source_runs'][source] = stats['source_runs'].get(source, 0) + 1
            record_cache_event(data, kind='frozen_preparation', status='hit', key=preparation_key,
                               entry_id=str(bundle.directory / preparation_key / 'manifest.json'))
            return result
        stats['misses'] += 1
        record_cache_event(data, kind='frozen_preparation', status='miss', key=preparation_key)
    key, state = None, None
    if budget is not None:
        started = perf_counter_ns()
        frames = (panel, data.opens, data.eligible, data.quality_eligible,
                  data.funding_events, data.accounting_quality)
        # Task scope fixes source/runtime. The callable and semantic version
        # also prevent reuse after an in-process implementation replacement.
        key = (_RAW_ACCOUNT_CACHE_VERSION, run_backtest, data.stage.name,
               str(start), str(end), str(signal_end), *_account_input_key(panel, data, profile),
               _account_frame_hash(data.quality_eligible),
               tuple((repr(f.index.names), repr(f.columns.names), repr(f.index.dtype),
                      repr(tuple(f.dtypes))) for f in frames),
               getattr(config, 'reference_factor', None), getattr(config, 'intraday_aggregation_version', None))
        state = budget.raw_account_cache
        if not state:
            state.update(entries=OrderedDict(), bytes=0, peak_bytes=0, limit_bytes=_RAW_ACCOUNT_CACHE_BYTES,
                         hits=0, misses=0, stores=0, evictions=0, too_large=0, hits_by_category={})
        if key in state['entries']:
            state['entries'].move_to_end(key)
            state['hits'] += 1
            category = ('preparation:' if budget.preparing else 'search:') + budget.category
            state['hits_by_category'][category] = state['hits_by_category'].get(category, 0) + 1
            result = deepcopy(state['entries'][key][0])
            record_cache_event(data, kind='raw_account', status='hit', key=key,
                               elapsed_ns=perf_counter_ns() - started)
            return result
        state['misses'] += 1
        record_cache_event(data, kind='raw_account', status='miss', key=key,
                           elapsed_ns=perf_counter_ns() - started)
    result = run_accounted_backtest(data, run_backtest,
        panel, data.opens.loc[panel.index], data.funding_events, data.accounting_quality, profile,
        signal_start=start, signal_end=signal_end,
        call_identity=_telemetry_account_identity(panel, profile, start, end, kind))
    # Failed/partial accounts must execute and fail again, never become hits.
    if preparation_key is not None and _cacheable_raw_account(result, end):
        bundle.store(preparation_key, result, origin_charge={
            'category': preparation_budget.category,
            'preparation_call_ordinal': preparation_budget.preparation_used,
            'actual_call_ordinal': preparation_budget.used + preparation_budget.preparation_used,
            'telemetry_path': preparation_budget.report().get('telemetry', {}).get('path')})
        preparation_budget.preparation_bundle_reuse['stores'] += 1
        record_cache_event(data, kind='frozen_preparation', status='stored', key=preparation_key)
    if state is not None and _cacheable_raw_account(result, end):
        started = perf_counter_ns()
        cost = _account_result_size(result, overhead=True) + _account_result_size(key, overhead=True)
        if cost <= state['limit_bytes']:
            while state['entries'] and state['bytes'] + cost > state['limit_bytes']:
                old_key, (_, size) = state['entries'].popitem(last=False)
                state['bytes'] -= size
                state['evictions'] += 1
                record_cache_event(data, kind='raw_account', status='evicted', key=old_key)
            state['entries'][key] = (deepcopy(result), cost)
            state['bytes'] += cost
            state['peak_bytes'] = max(state['peak_bytes'], state['bytes'])
            state['stores'] += 1
            status = 'stored'
        else:
            state['too_large'] += 1
            status = 'too_large'
        record_cache_event(data, kind='raw_account', status=status, key=key,
                           elapsed_ns=perf_counter_ns() - started)
    return result


def _run_window_backtest(panel, data, config, profile, start, end, signal_end, kind):
    """Observe all returned scenarios, including raw-cache hits, without replay."""
    from .search_budget import current_budget
    import hashlib
    import json
    budget = current_budget()
    before = budget.used + budget.preparation_used if budget is not None else None
    bundle_hits_before = budget.preparation_bundle_reuse.get('hits', 0) if budget is not None else 0
    try:
        raw = _run_window_backtest_impl(panel, data, config, profile, start, end, signal_end, kind)
    except Exception as exc:
        delta = budget.used + budget.preparation_used - before if budget is not None else 0
        record_observation({'status': 'UNAVAILABLE', 'identity': None, 'scenarios': {},
                            'reason': str(exc), 'error_type': type(exc).__name__,
                            'physical_call_delta_known': budget is not None},
                           source='failed_window', physical_calls=delta)
        raise
    delta = budget.used + budget.preparation_used - before if budget is not None else 1
    observation = summarize_account(raw, profile, end)
    try:
        identity = {'signal': _account_frame_hash(panel), 'data': data.fingerprint,
                    'accounting': data.audit.get('accounting_fingerprint'),
                    'start': str(start), 'end': str(end), 'signal_end': str(signal_end), 'profile': asdict(profile)}
        observation['identity'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        observation['window'] = identity
    except Exception as exc:
        observation.update(identity=None, identity_error_type=type(exc).__name__)
    source = 'physical' if delta else 'raw_cache'
    if budget is not None and budget.preparation_bundle_reuse.get('hits', 0) > bundle_hits_before:
        source = 'frozen_preparation'
    record_observation(observation, source=source, physical_calls=delta)
    return raw


def _cached_preparation(data, key, value=None):
    from collections import OrderedDict
    from copy import deepcopy
    from .search_budget import current_budget, record_cache_event, telemetry_enabled
    from time import perf_counter_ns
    started = perf_counter_ns() if telemetry_enabled() else None
    if value is None:
        clear_last()
    if key is None:
        record_cache_event(data, kind='preparation_account', status='bypassed')
        return None
    cache = data.training_account_cache
    entries = cache.setdefault("entries", OrderedDict())
    if value is None:
        if key not in entries:
            record_cache_event(data, kind='preparation_account', status='miss', key=key,
                               elapsed_ns=perf_counter_ns() - started if started is not None else None)
            return None
        entries.move_to_end(key)
        current_budget().cache_hits += 1
        result = deepcopy(entries[key][0])
        record_observation(entries[key][2] if len(entries[key]) > 2 else None,
                           source='preparation_cache', physical_calls=0)
        record_cache_event(data, kind='preparation_account', status='hit', key=key,
                           elapsed_ns=perf_counter_ns() - started if started is not None else None)
        return result
    observation = last_observation()
    # Keep the original payload eviction decisions and therefore physical
    # calls unchanged. Small JSON summaries share each bounded entry's lifetime;
    # they never retain another ledger/position frame.
    cost = _account_result_size(value)
    # Bound one fold's shared cache. Eviction changes runtime, never the result.
    limit = 256 * 1024 * 1024
    if cost <= limit:
        while entries and cache.get("bytes", 0) + cost > limit:
            old_key, old_entry = entries.popitem(last=False)
            old_size = old_entry[1]
            cache["bytes"] -= old_size
            record_cache_event(data, kind='preparation_account', status='evicted', key=old_key)
        entries[key] = (deepcopy(value), cost, deepcopy(observation))
        cache["bytes"] = cache.get("bytes", 0) + cost
    record_cache_event(data, kind='preparation_account', status='stored' if cost <= limit else 'too_large',
                       key=key, elapsed_ns=perf_counter_ns() - started if started is not None else None)
    return None


def signal_breadth_evidence(signal, config, direction):
    """Measure ties and the executable net sides under fractional grouping."""
    if direction not in (-1, 1):
        raise ValueError("signal breadth requires a frozen direction")
    valid_days = 0
    passing_days = 0
    tie_fractions = []
    long_counts = []
    short_counts = []
    gross_fractions = []
    for row in signal.to_numpy(dtype=float):
        ordered = np.sort(row[np.isfinite(row)])
        count = len(ordered)
        if count < config.n_groups:
            continue
        valid_days += 1
        _, starts, sizes = np.unique(ordered, return_index=True, return_counts=True)
        tie_fraction = float(sizes.max() / count)
        tie_fractions.append(tie_fraction)
        expected = count / config.n_groups
        if len(sizes) == count:
            slots = np.arange(count) * config.n_groups // count
            preferred = config.n_groups - 1 if direction == 1 else 0
            opposite = 0 if direction == 1 else config.n_groups - 1
            long_count = int(np.sum(slots == preferred))
            short_count = int(np.sum(slots == opposite))
            gross_fraction = 1.0
        else:
            slots = np.arange(count) * config.n_groups // count
            slot_sizes = np.bincount(slots, minlength=config.n_groups)
            block_membership = np.add.reduceat(
                np.eye(config.n_groups, dtype=float)[slots].T, starts, axis=1,
            )
            preferred = config.n_groups - 1 if direction == 1 else 0
            opposite = 0 if direction == 1 else config.n_groups - 1
            net_per_name = (
                block_membership[preferred] / slot_sizes[preferred]
                - block_membership[opposite] / slot_sizes[opposite]
            ) / sizes
            long_count = int(sizes[net_per_name > 1e-12].sum())
            short_count = int(sizes[net_per_name < -1e-12].sum())
            gross_fraction = float(np.dot(sizes, np.abs(net_per_name)) / 2)
        long_counts.append(long_count)
        short_counts.append(short_count)
        gross_fractions.append(gross_fraction)
        if (tie_fraction <= config.max_dominant_tie_fraction
                and config.min_net_side_multiple * expected <= long_count <= config.max_net_side_multiple * expected
                and config.min_net_side_multiple * expected <= short_count <= config.max_net_side_multiple * expected
                and gross_fraction >= config.min_net_gross_fraction):
            passing_days += 1
    fraction = passing_days / valid_days if valid_days else 0.0
    return {
        "passed": fraction >= config.min_signal_breadth_day_fraction,
        "valid_days": valid_days, "passing_days": passing_days,
        "passing_day_fraction": fraction,
        "median_dominant_tie_fraction": float(np.median(tie_fractions)) if valid_days else None,
        "median_net_long_count": float(np.median(long_counts)) if valid_days else None,
        "median_net_short_count": float(np.median(short_counts)) if valid_days else None,
        "median_net_gross_fraction": float(np.median(gross_fractions)) if valid_days else None,
    }


def cost_profile(config, direction, *, cost_multiplier=1.0, rebalance_days=None):
    if not math.isfinite(cost_multiplier) or cost_multiplier < 1:
        raise ValueError("cost multiplier must be finite and >= 1")
    rebalance_days = config.hold_days if rebalance_days is None else rebalance_days
    if type(rebalance_days) is not int or rebalance_days < 1:
        raise ValueError("rebalance_days must be a positive integer")
    return resolve_profile("perp_1d", {
        **_REPLAY_OVERRIDES, "n_groups": config.n_groups,
        "rebalance_days": rebalance_days,
        "factor_direction": direction,
        "fee_rate": _REPLAY_OVERRIDES["fee_rate"] * cost_multiplier,
        "slippage": _REPLAY_OVERRIDES["slippage"] * cost_multiplier,
    })


def evaluate_cost_window(values, data, config, direction, start, end, *, include_positions=False, cost_multiplier=1.0, rebalance_days=None):
    """Return certified metrics/returns; reject partial or unliquidated ledgers."""
    rebalance_days = config.hold_days if rebalance_days is None else rebalance_days
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < data.stage.start or end > data.stage.end or start > end:
        raise ValueError("accounting window exceeds its bounded stage")
    if data.funding_events is None or data.accounting_quality is None:
        raise ValueError("all_costs fitness requires bounded funding and quality data")
    panel = values.loc[start:end].copy()
    signal_end = end - pd.Timedelta(days=1 + rebalance_days)
    panel.loc[panel.index > signal_end] = np.nan
    profile = cost_profile(config, direction, cost_multiplier=cost_multiplier, rebalance_days=rebalance_days)
    cache_key = _preparation_account_key(panel, data, config, profile, "funded", include_positions)
    cached = _cached_preparation(data, cache_key)
    if cached is not None:
        return cached
    result = _run_window_backtest(panel, data, config, profile, start, end, signal_end, 'funded')["scenarios"]["all_costs"]
    diag = result["diagnostics"]
    if (result["status"] != "complete" or result["ledger"].empty
            or not diag.get("liquidation_reached") or diag.get("final_quantities")
            or pd.Timestamp(diag["liquidation_date"]) > end):
        raise ValueError(f"uncertified all_costs accounting: {diag.get('halt_reason')}")
    if not result["positions"].empty and (result["positions"].iloc[-1] != 0).any():
        raise ValueError("all_costs accounting retains positions")
    metrics = _ledger_summary(result["ledger"], periods_per_year=365)
    out = ((metrics, result["ledger"]["return"], result["positions"]) if include_positions else
           (metrics, result["ledger"]["return"]))
    _cached_preparation(data, cache_key, out)
    return out


def evaluate_dual_window(values, data, config, direction, start, end, *, include_positions=False):
    """Certify matching three-day trading-net and funded account ledgers."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < data.stage.start or end > data.stage.end or start > end:
        raise ValueError("accounting window exceeds its bounded stage")
    if data.funding_events is None or data.accounting_quality is None:
        raise ValueError("dual accounting requires bounded funding and quality data")
    panel = values.loc[start:end].copy()
    signal_end = end - pd.Timedelta(days=1 + config.hold_days)
    panel.loc[panel.index > signal_end] = np.nan
    profile = cost_profile(config, direction)
    cache_key = _preparation_account_key(panel, data, config, profile, "dual", include_positions)
    cached = _cached_preparation(data, cache_key)
    if cached is not None:
        return cached
    scenarios = _run_window_backtest(panel, data, config, profile, start, end, signal_end, 'dual')["scenarios"]
    out = {}
    for name in ("trading_net", "all_costs"):
        result = scenarios[name]
        diag = result["diagnostics"]
        if (result["status"] != "complete" or result["ledger"].empty
                or not diag.get("liquidation_reached") or diag.get("final_quantities")
                or pd.Timestamp(diag["liquidation_date"]) > end):
            raise ValueError(f"uncertified {name} accounting: {diag.get('halt_reason')}")
        out[name] = {"metrics": _ledger_summary(result["ledger"], periods_per_year=365),
                     "returns": result["ledger"]["return"],
                     "positions": result["positions"] if include_positions else None,
                     "ledger": result["ledger"]}
    if not out["trading_net"]["returns"].index.equals(out["all_costs"]["returns"].index):
        raise ValueError("trading and funded ledgers have different dates")
    _cached_preparation(data, cache_key, out)
    return out


def funding_adverse_evidence(dual, config):
    """Check funded performance on dates when funding is a realized drag."""
    trading = dual["trading_net"]["returns"]
    funded = dual["all_costs"]["returns"]
    adverse = funded < trading - 1e-12
    selected = funded.loc[adverse]
    if not len(selected):
        return {'status': 'unverified', 'days': 0, 'funded_return': None,
                'passed': False, 'reasons': ['no observed adverse-funding dates']}
    total = float((1 + selected).prod() - 1)
    passed = total >= -config.max_adverse_funding_loss
    return {"days": int(adverse.sum()), "funded_return": total,
            'status': 'passed' if passed else 'failed', 'passed': passed,
            'reasons': [] if passed else ['adverse-funding loss exceeds limit']}


def regime_context(data, *, thresholds=None, calibration_first=False):
    """Lagged, point-in-time market states and instrument style panels."""
    from barra.crypto_barra_exposure import _rolling_beta
    source = getattr(data, "reference_features", None)
    source = source if source is not None else data.features
    membership = getattr(data, "market_membership", None)
    if membership is None:
        membership = data.eligible
    close = source["close"].where(membership).replace(0, np.nan)
    returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = returns.mean(axis=1)
    beta = _rolling_beta(returns, market, 60)
    volatility = returns.rolling(20, min_periods=10).std(ddof=0)
    liquidity = np.log(source["quote_volume"].where(membership).clip(lower=1).rolling(
        20, min_periods=10).mean())
    styles = {"beta": beta.shift(1), "volatility": volatility.shift(1),
              "liquidity": liquidity.shift(1)}
    states = {"volatility": market.rolling(20, min_periods=10).std(ddof=0).shift(1),
              "beta": beta.std(axis=1).shift(1),
              "liquidity": liquidity.median(axis=1).shift(1)}
    estimation = {'mode': 'provided', 'start': None, 'end': None,
                  'fitted_in_scoring_sample': None}
    if thresholds is None:
        scoring_start = data.stage.start if calibration_first else (data.stage.start.to_period("Q") + 1).start_time
        calibration_end = data.stage.start.to_period("Q").end_time.normalize() if calibration_first else data.stage.end
        thresholds = {name: float(series.loc[scoring_start:calibration_end].median())
                      for name, series in states.items()}
        estimation = {'mode': 'calibration_quarter_median' if calibration_first else 'scoring_sample_median',
                      'start': str(scoring_start.date()), 'end': str(calibration_end.date()),
                      'fitted_in_scoring_sample': not calibration_first}
    if not all(math.isfinite(value) for value in thresholds.values()):
        raise ValueError("market regime thresholds are unavailable")
    out = {"states": states, "styles": styles, "thresholds": thresholds,
           'threshold_estimation': estimation}
    if calibration_first:
        out["calibration"] = {"start": str(data.stage.start.date()),
                              "end": str(data.stage.start.to_period("Q").end_time.date())}
    return out


def training_regime_context(data, config):
    return (regime_context(data, calibration_first=True) if config.temporal_state_selection
            else regime_context(data))


def planned_accounting_dates(dates, *, profile=None):
    """Candidate-independent maximum shared calendar for the actual ledger.

    ``evaluate_dual_window`` ends signals one holding period plus one day before
    the bounded end. The backtest then starts at its first usable scheduled
    entry and includes the final scheduled liquidation day.
    """
    dates = pd.DatetimeIndex(dates)
    if dates.empty:
        return dates
    if profile is not None:
        # Use the account's scheduled entry/liquidation calendar, rather than
        # counting signal-window boundary dates that never enter its ledger.
        start, end = dates.min(), dates.max()
        signal_dates = dates - pd.Timedelta(days=profile.signal_delay_days)
        usable = dates[((dates - pd.Timestamp(profile.anchor_date)).days % profile.rebalance_days == 0)
            & signal_dates.isin(dates)
            & (signal_dates >= start)
            & (signal_dates <= end - pd.Timedelta(days=1 + profile.rebalance_days))]
        if usable.empty:
            return dates[:0]
        dates = dates[(dates >= usable.min()) &
                      (dates <= usable.max() + pd.Timedelta(days=profile.rebalance_days))]
    return dates


def regime_coverage(context, dates, minimum, *, profile=None):
    """One training-calendar preflight, independent of formulas and returns."""
    dates = planned_accounting_dates(dates, profile=profile)
    if dates.empty:
        raise ValueError("state coverage has no scheduled accounting dates")
    groups = {}
    for name, state in context["states"].items():
        aligned = state.reindex(dates)
        threshold = context["thresholds"][name]
        for side, mask in (("low", aligned <= threshold), ("high", aligned > threshold)):
            days = int(mask.fillna(False).sum())
            groups[f"{name}_{side}"] = {"days": days, "required_days": minimum,
                "status": "supported" if days >= minimum else "unverified"}
    return {"groups": groups, "full_state_coverage": all(
        g["status"] == "supported" for g in groups.values()),
        "thresholds": dict(context["thresholds"]), "minimum_days": minimum,
        **({'threshold_estimation': dict(context['threshold_estimation'])} if 'threshold_estimation' in context else {}),
        "calendar_start": str(dates.min().date()), "calendar_end": str(dates.max().date()),
        "candidate_independent": True,
        "calendar_scope": "planned_execution_ledger; candidate ledgers rechecked" if profile else "supplied_dates"}


def complete_state_coverage(context, dates, config, *, profile=None):
    """Preflight all calendar conditions needed by the state certificate.

    This checks possibility, not performance: both accounts have the same
    planned execution dates, while realized completeness, finite returns, HAC
    variance and bootstrap evidence must still be checked on each candidate.
    No candidate returns, fitted state thresholds or bootstrap results enter.
    """
    from .temporal import state_calendar_support
    dates = pd.DatetimeIndex(dates)
    reasons = []
    if dates.empty:
        reasons.append("input_calendar_empty")
    elif dates.has_duplicates or not dates.is_monotonic_increasing:
        reasons.append("input_calendar_not_unique_and_ordered")
    elif not dates.equals(pd.date_range(dates[0], dates[-1])):
        reasons.append("input_calendar_not_continuous_daily")
    # Do not hide gaps or duplicate dates by sorting, filling or deduplicating.
    calendar = planned_accounting_dates(dates, profile=profile) if not reasons else dates[:0]
    if calendar.empty:
        reasons.append("no_scheduled_accounting_dates")
    if not context.get("states"):
        reasons.append("no_declared_states")
    support = state_calendar_support(context, calendar, config)
    for name, group in support["groups"].items():
        if not group["threshold_available"]:
            reasons.append(f"{name}:threshold_unavailable")
        if group["missing_state_days"]:
            reasons.append(f"{name}:state_calendar_missing")
        if group["status"] != "supported":
            reasons.append(f"{name}:full_period_days_insufficient")
        if support["supported_blocks"][name] < config.temporal_state_min_blocks:
            reasons.append(f"{name}:supported_quarters_insufficient")
    feasible = not reasons
    return {"certification_feasible": feasible, "full_state_coverage": feasible,
        "status": "supported" if feasible else "unverified",
        "groups": support["groups"], "cells": support["cells"],
        "supported_blocks": support["supported_blocks"],
        "blocking_reasons": reasons, "candidate_independent": True,
        "thresholds": dict(context.get("thresholds", {})),
        **({'threshold_estimation': dict(context['threshold_estimation'])} if 'threshold_estimation' in context else {}),
        "minimum_days": config.training_min_state_days,
        "minimum_quarter_days": config.temporal_state_min_days,
        "minimum_supported_quarters": config.temporal_state_min_blocks,
        "minimum_hac_calendar_days": 2 * config.net_hac_lags + 1,
        "calendar_days": len(calendar),
        "calendar_start": str(calendar.min().date()) if len(calendar) else None,
        "calendar_end": str(calendar.max().date()) if len(calendar) else None,
        "calendar_scope": "planned_execution_ledger; candidate ledgers rechecked" if profile else "supplied_dates",
        "common_ledger_support": {"ledgers": ["trading_net", "all_costs"],
            "calendar_identical_by_design": True, "realized_returns_checked": False},
        "returns_used": False, "bootstrap_performed": False,
        "limitations": ["calendar feasibility is necessary, not a performance certificate",
            "candidate ledgers must still have identical continuous finite returns",
            "HAC variance and joint bootstrap support require candidate returns"]}


def cross_regime_evidence(dual, data, config, context, *, start, min_days=None, allow_unobserved=False,
                          tri_state=False):
    """Score three-day funded returns by six predeclared market states."""
    returns = dual["all_costs"]["returns"].loc[start:]
    positions = dual["all_costs"]["positions"]
    groups, unverified = {}, {}
    minimum = config.min_quarter_days if min_days is None else min_days
    for name, state in context["states"].items():
        aligned = state.reindex(returns.index)
        threshold = context["thresholds"][name]
        for side, mask in (("low", aligned <= threshold), ("high", aligned > threshold)):
            sample = returns.loc[mask.fillna(False)]
            if len(sample) < minimum:
                if not (allow_unobserved or tri_state):
                    raise ValueError(f"insufficient {name}/{side} state days")
                unverified[f"{name}_{side}"] = {"days": len(sample), "required_days": minimum,
                                                "status": "unverified"}
                continue
            metrics = summarize_returns(sample, periods_per_year=365)
            groups[f"{name}_{side}"] = {"days": len(sample),
                "total_return": float(metrics["total_return"]),
                "sharpe": float(metrics["sharpe"]) if metrics["sharpe"] is not None else None}
    positive = sum(row["total_return"] > 0 for row in groups.values())
    exposures = {}
    if positions is not None:
        notionals = positions.reindex(index=data.opens.index, columns=data.opens.columns).fillna(0).mul(data.opens)
        for name, style in context["styles"].items():
            matched = style.reindex_like(notionals)
            centered = matched.sub(matched.mean(axis=1), axis=0).div(
                matched.std(axis=1, ddof=0).replace(0, np.nan), axis=0)
            long = notionals.clip(lower=0)
            short = -notionals.clip(upper=0)
            spread = long.mul(centered).sum(axis=1).div(long.sum(axis=1).replace(0, np.nan)) - \
                     short.mul(centered).sum(axis=1).div(short.sum(axis=1).replace(0, np.nan))
            spread = spread.loc[start:data.stage.end].replace([np.inf, -np.inf], np.nan)
            exposures[name] = {"mean_long_minus_short_z": float(spread.mean()) if spread.notna().any() else None,
                               "first_half": float(spread.iloc[:len(spread)//2].mean()) if spread.notna().any() else None,
                               "second_half": float(spread.iloc[len(spread)//2:].mean()) if spread.notna().any() else None}
    sufficient = all(any(f"{name}_{side}" in groups for side in ("low", "high"))
                     for name in context["states"])
    worst = min((row["total_return"] for row in groups.values()), default=None)
    fraction = positive / len(groups) if groups else 0.0
    observed_passed = (sufficient and fraction >= config.min_regime_positive_fraction
                       and worst is not None and worst >= -config.max_regime_state_loss)
    # A loss in an adequately observed state overrides missing evidence elsewhere.
    performance_failed = bool(groups) and (fraction < config.min_regime_positive_fraction
        or worst < -config.max_regime_state_loss)
    status = ("failed" if performance_failed else "unverified" if unverified or not sufficient else "passed")
    return {"groups": groups, "positive_fraction": fraction,
            "worst_state_return": worst,
            "passed": status == "passed" if tri_state else observed_passed,
            "status": status, "observed_passed": observed_passed,
            "evidence_insufficient": not sufficient,
            "unverified_states": unverified, "full_state_coverage": not unverified,
            "qualification_scope": "observed_states_only" if unverified else "all_declared_states",
            "style_exposure": exposures, "thresholds": context["thresholds"],
            **({'threshold_estimation': dict(context['threshold_estimation'])} if 'threshold_estimation' in context else {})}


def training_regime_check(values, data, config, direction, context, *, dual=None):
    """Shared GA/oracle training admission; unknown coverage is never certification."""
    start = (data.stage.start.to_period("Q") + 1).start_time
    if dual is None:
        dual = evaluate_dual_window(values, data, config, direction, start, data.stage.end,
                                   include_positions=True)
    regime = cross_regime_evidence(dual, data, config, context, start=start,
        min_days=config.training_min_state_days, tri_state=True)
    reasons = ([] if regime["status"] == "passed" else [
        "training observed market-state performance fails" if regime["status"] == "failed"
        else "training market-state evidence is insufficient"])
    detail = {"passed": regime["status"] == "passed", "status": regime["status"],
        "reasons": reasons, "training_regimes": regime, "selection_access": False,
        "research_only": regime["status"] == "unverified" and regime["observed_passed"],
        "requires_additional_state_validation": bool(regime["unverified_states"])}
    if config.temporal_robust_objective:
        from .temporal import temporal_state_evidence, temporal_training_admission
        temporal = temporal_state_evidence(dual, context, config)
        certificate = temporal_training_admission(temporal)
        status = ("failed" if "failed" in (regime["status"], certificate["status"]) else
                  "passed" if regime["passed"] and certificate["passed"] else "unverified")
        detail.update(status=status, passed=status == "passed", temporal_state=temporal,
                      temporal_admission=certificate, reasons=reasons + certificate["reasons"],
                      research_only=status == "unverified" and regime["observed_passed"],
                      requires_additional_state_validation=status == "unverified")
    return detail


def parameter_admission(score, eligible, reasons, evidence, config):
    """Use exactly the same parameter admission calculation for search and oracle."""
    primary = float(score[0]) if score[0] is not None and math.isfinite(score[0]) else -math.inf
    penalty = config.training_parameter_stability_penalty * float(evidence["penalty_units"])
    adjusted = (primary - penalty, *score[1:])
    if config.parameter_plateau_fitness:
        neighbor = evidence.get("neighbor_absolute_objective_q25" if config.separate_parameter_evidence
                                else "neighbor_objective_q25")
        all_valid = evidence.get("all_absolute_neighbors_valid" if config.separate_parameter_evidence
                                 else "all_neighbors_valid")
        value = (primary if not evidence["applicable"] else min(primary, 0.)
                 if neighbor is None or not all_valid else min(primary, float(neighbor)))
        adjusted = (value, *score[1:])
        penalty = primary - value
        evidence["fitness_method"] = ("min_base_absolute_neighbor_q25" if config.separate_parameter_evidence
                                      else "min_base_neighbor_objective_q25")
    evidence.update(penalty_weight=config.training_parameter_stability_penalty, fitness_penalty=penalty,
                    base_score=list(score), adjusted_score=list(adjusted))
    reasons = tuple(reasons)
    if config.layered_elites and adjusted[0] <= 0:
        eligible = False
        reasons += ("stability-adjusted objective is not positive",)
    if config.quality_diversity_elites:
        fraction = evidence.get("absolute_positive_fraction") if config.separate_parameter_evidence else evidence["positive_fraction"]
        if evidence["applicable"] and (fraction is None or fraction < config.parameter_min_positive_fraction):
            eligible = False
            reasons += ("training neighboring parameters lack positive net stability",)
        if config.state_risk_separation and evidence["applicable"]:
            state = evidence.get("neighbor_state_stability_status", "unverified")
            if state != "passed":
                eligible = False
                reasons += ("training neighboring time/state evidence " + state,)
        evidence["admission_status"] = "passed" if eligible else "rejected"
    absolute_fraction = evidence.get("absolute_positive_fraction", evidence.get("positive_fraction"))
    absolute_q25 = evidence.get("neighbor_absolute_objective_q25", adjusted[0])
    evidence["absolute_stability_status"] = ("not_applicable" if not evidence.get("applicable", True) else
        "passed" if absolute_fraction is not None and absolute_fraction >= config.parameter_min_positive_fraction
        and absolute_q25 is not None and absolute_q25 > 0 else "failed")
    return adjusted, bool(eligible), reasons


def summarize_net_stability(returns, *, min_quarter_days):
    """Summarize one continuous net-return ledger and remove its best quarter.

    Quarter profit contribution is measured in wealth units, so the four
    contributions reconcile exactly to the full-period wealth change.
    """
    series = pd.Series(returns, copy=True).astype(float)
    if series.empty or not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("continuous stability requires dated net returns")
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("continuous stability returns must have a unique sorted calendar")
    if not np.isfinite(series.to_numpy()).all() or (series <= -1).any():
        raise ValueError("continuous stability returns are invalid")
    wealth = (1.0 + series).cumprod()
    start_wealth = wealth.shift(1, fill_value=1.0)
    periods = series.index.to_period("Q")
    quarters = {}
    contributions = {}
    for quarter in periods.unique().sort_values():
        mask = periods == quarter
        quarter_returns = series.loc[mask]
        if len(quarter_returns) < min_quarter_days:
            raise ValueError("insufficient continuous stability quarter days")
        metrics = summarize_returns(quarter_returns, periods_per_year=365)
        if not all(metrics.get(key) is not None and math.isfinite(metrics[key])
                   for key in ("total_return", "sharpe")):
            raise ValueError("non-finite continuous stability quarter metrics")
        name = str(quarter)
        quarters[name] = metrics
        contributions[name] = float(wealth.loc[mask].iloc[-1] - start_wealth.loc[mask].iloc[0])
    positive_sum = sum(max(0.0, value) for value in contributions.values())
    best_quarter = max(contributions, key=lambda name: (contributions[name], name))
    concentration = (
        max(0.0, contributions[best_quarter]) / positive_sum if positive_sum > 0 else None
    )
    remaining = series.loc[periods != pd.Period(best_quarter, freq="Q")]
    if len(remaining) < 2:
        raise ValueError("insufficient returns after removing best quarter")
    remaining_metrics = summarize_returns(remaining, periods_per_year=365)
    if not all(remaining_metrics.get(key) is not None and math.isfinite(remaining_metrics[key])
               for key in ("total_return", "sharpe")):
        raise ValueError("non-finite leave-best-quarter-out metrics")
    return {
        "quarters": quarters,
        "quarter_profit_contributions": contributions,
        "profit_contribution_reconciliation": float(
            sum(contributions.values()) - (wealth.iloc[-1] - 1.0)
        ),
        "positive_quarters": sum(value > 0 for value in contributions.values()),
        "worst_quarter_return": min(item["total_return"] for item in quarters.values()),
        "positive_quarter_profit_concentration": concentration,
        "best_quarter": best_quarter,
        "leave_best_quarter_out": remaining_metrics,
        "leave_best_quarter_out_days": int(len(remaining)),
    }


def net_sharpe_uncertainty(returns, *, lags, z):
    """HAC delta-method Sharpe uncertainty; a regularizer, not a search p-value.

    The influence function includes estimated volatility, skew and kurtosis.
    Bartlett HAC handles short serial dependence. Negative autocovariance is
    not allowed to reduce uncertainty below the independent-day estimate.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < max(30, 2 * lags + 1) or not np.isfinite(x).all():
        raise ValueError("insufficient finite returns for net Sharpe uncertainty")
    mean, variance = float(x.mean()), float(x.var())
    if variance <= 1e-24:
        raise ValueError("net Sharpe uncertainty requires nonzero volatility")
    std = math.sqrt(variance)
    centered = x - mean
    influence = centered / std - mean * (centered ** 2 - variance) / (2 * std ** 3)
    influence -= influence.mean()
    iid_variance = float(np.mean(influence ** 2))
    long_run_variance = iid_variance
    for lag in range(1, lags + 1):
        covariance = float(np.dot(influence[lag:], influence[:-lag]) / len(x))
        long_run_variance += 2 * (1 - lag / (lags + 1)) * covariance
    standard_error = math.sqrt(365 * max(iid_variance, long_run_variance) / len(x))
    estimate = math.sqrt(365) * mean / std
    return {"sharpe_estimate": estimate, "standard_error": standard_error,
            "lower_bound": estimate - z * standard_error, "z": z,
            "hac_lags": lags, "days": len(x), "multiple_testing_adjusted": False}


def training_net_stability(returns, config):
    evidence = summarize_net_stability(returns, min_quarter_days=config.min_quarter_days)
    if config.robust_net_objective:
        evidence["net_uncertainty"] = net_sharpe_uncertainty(
            returns, lags=config.net_hac_lags, z=config.net_lcb_z,
        )
    return evidence


def parent_quarter_sharpes(returns, profile, *, min_days):
    """Use only interior accounting days of complete same-quarter holdings."""
    anchor = pd.Timestamp(profile.anchor_date)
    hold = profile.rebalance_days
    sharpe = {}
    for quarter, block in returns.groupby(returns.index.to_period("Q")):
        earliest_open = quarter.start_time + pd.Timedelta(days=profile.signal_delay_days)
        quarter_end = quarter.end_time.normalize()
        first = earliest_open + pd.Timedelta(days=(-(earliest_open - anchor).days) % hold)
        last_exit = quarter_end - pd.Timedelta(days=(quarter_end - anchor).days % hold)
        # Boundary opens can book old P&L or new orders from outside this block.
        # The account itself remains continuous for training eligibility.
        interior = block.loc[(block.index > first) & (block.index < last_exit)]
        if (len(interior) < min_days
                or not interior.index.equals(pd.date_range(first + pd.Timedelta(days=1),
                                                          last_exit - pd.Timedelta(days=1)))
                or not np.isfinite(interior.to_numpy()).all()):
            continue
        value = summarize_returns(interior)["sharpe"]
        if value is not None and math.isfinite(value):
            sharpe[str(quarter)] = value
    return sharpe


def validation_cost_stability(values, data, config, direction):
    """Four separately liquidated validation quarters and a stressed full year.

    Funding is unchanged; only fees and slippage are stressed. Quarter returns
    are diagnostics of independent flat-to-flat windows, not annual attribution.
    """
    from .config import STAGES
    if data.stage != STAGES["validation"]:
        raise ValueError("cost stability must use the fixed 2025 validation stage")
    reasons = []
    if config.stability_mode == "continuous_leave_best_out":
        _, base_returns = evaluate_cost_window(
            values, data, config, direction, data.stage.start, data.stage.end,
        )
        stability = summarize_net_stability(
            base_returns, min_quarter_days=config.min_quarter_days,
        )
        quarters = stability["quarters"]
        positive = stability["positive_quarters"]
        worst = stability["worst_quarter_return"]
        concentration = stability["positive_quarter_profit_concentration"]
        remaining = stability["leave_best_quarter_out"]
        if positive < config.validation_min_positive_quarters:
            reasons.append("insufficient positive net validation quarters")
        if worst < -config.validation_max_quarter_loss:
            reasons.append("worst validation quarter loss exceeds limit")
        if remaining["total_return"] <= config.validation_min_remaining_return:
            reasons.append("leave-best-quarter-out net return does not exceed threshold")
        if remaining["sharpe"] <= config.validation_min_remaining_sharpe:
            reasons.append("leave-best-quarter-out Sharpe does not exceed threshold")
    else:
        quarters = {}
        stability = {}
        for q in pd.period_range(data.stage.start, data.stage.end, freq="Q"):
            metrics, returns = evaluate_cost_window(values, data, config, direction,
                                                  q.start_time, q.end_time.normalize())
            if len(returns) < config.min_quarter_days:
                raise ValueError("insufficient validation quarter accounting days")
            if not all(metrics.get(k) is not None and math.isfinite(metrics[k]) for k in ("total_return", "sharpe")):
                raise ValueError("non-finite validation quarter metrics")
            quarters[str(q)] = metrics
        profits = [m["total_return"] for m in quarters.values()]
        positive = sum(r > 0 for r in profits)
        worst = min(profits)
        positive_sum = sum(max(0, r) for r in profits)
        concentration = max(profits) / positive_sum if positive_sum > 0 else None
        if positive < config.validation_min_positive_quarters:
            reasons.append("insufficient positive net validation quarters")
        if worst < -config.validation_max_quarter_loss:
            reasons.append("worst validation quarter loss exceeds limit")
        if concentration is None or concentration > config.validation_max_profit_concentration:
            reasons.append("validation profit too concentrated in one quarter")
    stressed, returns = evaluate_cost_window(
        values, data, config, direction, data.stage.start, data.stage.end,
        cost_multiplier=config.validation_cost_multiplier,
    )
    if len(returns) < config.min_quarter_days or not all(
        stressed.get(k) is not None and math.isfinite(stressed[k]) for k in ("total_return", "sharpe")
    ):
        raise ValueError("invalid stressed validation accounting")
    if stressed["total_return"] <= 0 or stressed["sharpe"] <= 0:
        reasons.append("validation net advantage disappears under cost stress")
    return {"passed": not reasons, "reasons": reasons, "quarters": quarters,
            "positive_quarters": positive, "worst_quarter_return": worst,
            "positive_quarter_profit_concentration": concentration,
            "stability_mode": config.stability_mode, **stability,
            "cost_multiplier": config.validation_cost_multiplier,
            "stressed_full_year": stressed,
            "accounting_fingerprint": data.audit["accounting_fingerprint"]}


def training_parameter_stability(tree, direction, data, config, baseline_metrics):
    """Score ±window perturbations on the same bounded scoring window as baseline.

    Direction is frozen to the original candidate calibration. Neighboring
    parameters may lower, but never improve, the candidate's base fitness.
    """
    from .config import STAGES
    from .daily_intraday.evaluator import evaluate_tree
    from .daily_intraday.expression import history_days, expression_hash, node_count
    from .incremental import neighboring_trees

    from .config import require_research_training
    require_research_training(data.stage, config)
    if direction not in (-1, 1):
        raise ValueError("training parameter stability requires a fixed direction")
    start = (data.stage.start.to_period("Q") + 1).start_time if (
        config.stability_mode == "continuous_leave_best_out"
    ) else data.stage.start
    end = data.stage.end
    base_return = baseline_metrics.get("total_return")
    base_sharpe = baseline_metrics.get("sharpe")
    if not all(value is not None and math.isfinite(float(value))
               for value in (base_return, base_sharpe)):
        raise ValueError("training parameter stability requires finite baseline metrics")

    records = []
    backtests = 0
    reuse_budget = _raw_account_budget(data, config)
    calls_before = reuse_budget.used + reuse_budget.preparation_used if reuse_budget is not None else None
    for variant in neighboring_trees(tree, config.parameter_perturbation):
        record = {"expression_id": expression_hash(variant), "passed": False}
        try:
            if history_days(variant) > config.max_history:
                raise ValueError("neighbor exceeds available warmup budget")
            values = evaluate_tree(
                variant, data.features, data.eligible,
                cache=getattr(config, "cache", None), cache_bytes=config.cache_bytes,
            ).loc[data.opens.index]
            backtests += 1
            neighbor_positions = None
            if config.training_reference_objective != "similarity_only" and config.reference_factor:
                metrics, returns, neighbor_positions = evaluate_cost_window(
                    values, data, config, direction, start, end, include_positions=True,
                )
            else:
                metrics, returns = evaluate_cost_window(
                    values, data, config, direction, start, end,
                )
            if len(returns) < config.min_overlap_days:
                raise ValueError("insufficient neighbor accounting days")
            neighbor_dual = None
            if config.temporal_state_selection or config.exploration_incremental_pareto:
                from .temporal import temporal_state_evidence
                backtests += 1
                neighbor_dual = evaluate_dual_window(values, data, config, direction, start, end)
                from .baselines import remember_feedback_account
                remember_feedback_account(variant, neighbor_dual, data, config, direction,
                                          parent_id=expression_hash(tree))
                if config.temporal_state_selection:
                    context = data.baseline_evidence.get("temporal_context")
                    if context is None:
                        context = training_regime_context(data, config)
                        data.baseline_evidence["temporal_context"] = context
                    record["temporal_state"] = temporal_state_evidence(neighbor_dual, context, config)
            passed = bool(all(
                metrics.get(name) is not None
                and math.isfinite(float(metrics[name]))
                and float(metrics[name]) > 0
                for name in ("total_return", "sharpe")
            ))
            record.update(metrics=metrics, passed=passed)
            if config.parameter_plateau_fitness:
                stability = training_net_stability(returns, config)
                if config.temporal_robust_objective:
                    stability["temporal_state"] = record["temporal_state"]
                score, reasons = aggregate_cost_score(
                    list(stability["quarters"].values()), metrics, config,
                    node_count(variant), stability=stability,
                )
                if getattr(config, "rank_ic_objective", False):
                    from factor_common.labels import make_labels
                    from factor_common.metrics import _daily_ic
                    neighbor_labels = make_labels(data.opens, config.hold_days)
                    quality = data.quality_eligible.fillna(False).astype(bool)
                    neighbor_signal = values.replace([np.inf, -np.inf], np.nan).where(quality)
                    if config.residual_ic_weight:
                        summary = residual_rank_objective(neighbor_signal, neighbor_labels, data, config, direction)
                    else:
                        neighbor_daily = _daily_ic(neighbor_signal, neighbor_labels)
                        neighbor_daily = neighbor_daily.loc[
                            (neighbor_daily["n_pairs"] >= config.min_pairs)
                            & neighbor_daily["rank_ic"].notna()]
                        quarters = data.opens.index.to_period("Q").unique().sort_values()
                        summary = rank_ic_t_summary(
                            neighbor_daily, calibration_quarter=quarters[0],
                            scoring_quarters=list(quarters[1:]), lags=config.net_hac_lags,
                            direction=direction,
                        )
                    if summary is None or not math.isfinite(summary["t"]):
                        record["rank_ic_t"] = None
                        reasons = [*reasons, "neighbor rank-IC t is unavailable"]
                        passed = False
                    else:
                        record["rank_ic_t"] = summary["t"]
                        gate_penalty = float(stability.get("objective_components", {}).get(
                            "training_gate_penalty", 0.0))
                        score = (float(summary["t"]) - config.complexity_penalty * rank_complexity(variant, config)
                                 - gate_penalty, *score[1:])
                        if config.residual_ic_weight:
                            dispersion = float(np.std(list(summary["quarter_means"].values())))
                            score = (score[0] - config.quarter_dispersion_penalty * dispersion, *score[1:])
                            record["rank_ic_objective"] = summary
                        if summary["t"] <= 0:
                            reasons = [*reasons, "neighbor rank-IC t is not positive"]
                            passed = False
                # Exploration must distinguish absolute quality from the
                # admission score clipped by insufficient paired increment.
                record["absolute_robust_score"] = score[0]
                record["absolute_passed"] = passed and not (
                    stability["objective_components"]["quality_reasons"]
                    if config.state_risk_separation else reasons)
                if config.baseline_guided_search:
                    from .baselines import incremental_objective
                    base_evidence = data.fitness_diagnostics.get(expression_hash(tree), {}).get("baseline_incremental", {})
                    anchor = base_evidence.get("anchor")
                    if base_evidence.get("kind") in {"incremental_child", "independent_discovery"}:
                        score, extra, incremental = incremental_objective(
                            variant, returns, data, config, score,
                            anchor_id=anchor["expression_id"] if anchor else None,
                            frozen_spec=base_evidence.get("comparison_spec"),
                            **({"dual": neighbor_dual, "direction": direction}
                               if config.exploration_incremental_pareto else {}))
                        reasons += extra
                        record["baseline_incremental"] = incremental
                elif config.reference_factor and config.training_reference_objective != "similarity_only":
                    # Neighbors must be ranked on the configured reference
                    # objective (incremental Sharpe delta or similarity
                    # penalty), not on the absolute robust score.
                    score, reference_reasons, _, _, _ = reference_objective(
                        score, returns, neighbor_positions, data, config,
                        start=start, end=end, nodes=node_count(variant),
                    )
                    reasons = [*reasons, *reference_reasons]
                record.update(robust_score=score[0], robust_reasons=list(reasons),
                              passed=passed and not reasons)
            if config.required_execution_interval is not None:
                interval = config.required_execution_interval
                backtests += 1
                execution_metrics, execution_returns = evaluate_cost_window(
                    values, data, config, direction, start, end,
                    rebalance_days=interval,
                )
                execution_stability = training_net_stability(execution_returns, config)
                execution_score, execution_reasons = aggregate_cost_score(
                    list(execution_stability["quarters"].values()),
                    execution_metrics, config, node_count(variant),
                    stability=execution_stability,
                )
                record["required_execution"] = {
                    "interval": interval, "metrics": execution_metrics,
                    "score": execution_score[0], "reasons": list(execution_reasons),
                }
                record["passed"] = record["passed"] and not execution_reasons
                if config.parameter_plateau_fitness:
                    record["robust_score"] = min(record["robust_score"], execution_score[0])
                    record["robust_reasons"].extend(execution_reasons)
            if config.separate_parameter_evidence:
                # Temporal/quarter/leave-best-out penalties are included in the
                # absolute robust score; delta evidence is reported separately.
                trading = neighbor_dual["trading_net"]["metrics"]
                adverse = funding_adverse_evidence(neighbor_dual, config)
                absolute_passed = (record.get("absolute_passed", passed)
                    and trading.get("total_return", 0) > 0
                    and trading.get("sharpe") is not None
                    and trading["sharpe"] > config.min_trading_net_sharpe
                    and adverse["passed"]
                    and not record.get("required_execution", {}).get("reasons"))
                record.update(absolute_passed=bool(absolute_passed),
                              trading_net=trading, adverse_funding=adverse)
                incremental = record.get("baseline_incremental", {})
                record["joint_passed"] = bool(absolute_passed and (
                    incremental.get("kind") != "incremental_child" or incremental.get("passed", False)))
                record["passed"] = bool(absolute_passed)
        except ValueError as exc:
            record["error"] = str(exc)
            record["passed"] = False
        records.append(record)

    valid_metrics = [record["metrics"] for record in records if "metrics" in record]
    if not records:
        return {
            "applicable": False, "variants": [], "variant_count": 0,
            "backtest_count": 0, "positive_fraction": None,
            "median_neighbor_return": None, "median_neighbor_sharpe": None,
            "return_degradation": 0.0, "sharpe_degradation": 0.0,
            "positive_fraction_shortfall": 0.0, "penalty_units": 0.0,
            "perturbation": config.parameter_perturbation,
            "period_start": start.date().isoformat(), "period_end": end.date().isoformat(),
        }

    positive_fraction = sum(record["passed"] for record in records) / len(records)
    if valid_metrics:
        median_return = float(np.median([item["total_return"] for item in valid_metrics]))
        median_sharpe = float(np.median([item["sharpe"] for item in valid_metrics]))
    else:
        median_return = float("-inf")
        median_sharpe = float("-inf")
    return_degradation = (
        max(0.0, float(base_return) - median_return)
        if math.isfinite(median_return) else max(1.0, abs(float(base_return)))
    )
    sharpe_degradation = (
        max(0.0, float(base_sharpe) - median_sharpe)
        if math.isfinite(median_sharpe) else max(1.0, abs(float(base_sharpe)))
    )
    fraction_shortfall = max(
        0.0, config.parameter_min_positive_fraction - positive_fraction,
    )
    plateau = {}
    if config.parameter_plateau_fitness:
        # Invalid neighbors must not disappear from the lower-tail estimate.
        scores = [r["robust_score"] for r in records if "robust_score" in r]
        plateau = {
            "neighbor_objective_q25": float(np.quantile(scores, .25)) if len(scores) == len(records) else None,
            "all_neighbors_valid": len(scores) == len(records),
        }
        absolute = [r["absolute_robust_score"] for r in records
                    if r.get("absolute_robust_score") is not None
                    and np.isfinite(r["absolute_robust_score"])]
        increments = [min(r["baseline_incremental"]["accounts"][k]["lower_bound"]
                          for k in ("all_costs", "trading_net"))
                      for r in records if all(
                          r.get("baseline_incremental", {}).get("accounts", {}).get(k, {}).get("lower_bound")
                          is not None and np.isfinite(r["baseline_incremental"]["accounts"][k]["lower_bound"])
                          for k in ("all_costs", "trading_net"))]
        plateau.update(
            neighbor_absolute_objective_q25=(float(np.quantile(absolute, .25))
                                             if len(absolute) == len(records) else None),
            all_absolute_neighbors_valid=len(absolute) == len(records),
            absolute_positive_fraction=sum(r.get("absolute_passed", False) for r in records) / len(records),
            neighbor_increment_lower_bound_q25=(float(np.quantile(increments, .25))
                                                 if len(increments) == len(records) else None),
            all_neighbor_increments_valid=len(increments) == len(records),
        )
        if config.temporal_state_selection:
            from .temporal import selection_time_score
            times = ([selection_time_score(r) for r in records] if config.state_risk_separation else
                     [r.get("temporal_state", {}).get("score") for r in records])
            valid = all(t is not None and np.isfinite(t) for t in times)
            plateau["neighbor_temporal_q25"] = float(np.quantile(times, .25)) if valid else None
            if config.state_risk_separation:
                states = [r.get("temporal_state", {}).get("admission_status", "unverified") for r in records]
                bounds = [r.get("temporal_state", {}).get("robust_sharpe_lower_bound") for r in records]
                valid_bounds = all(b is not None and np.isfinite(b) for b in bounds)
                q25 = float(np.quantile(bounds, .25)) if valid_bounds else None
                fraction = states.count("passed") / len(states)
                plateau.update(neighbor_state_pass_fraction=fraction,
                    neighbor_time_lower_bound_q25=q25,
                    neighbor_state_stability_status="failed" if "failed" in states else
                        "passed" if fraction >= config.parameter_min_positive_fraction and q25 is not None
                        and q25 > 0 else "unverified")
    if reuse_budget is not None:
        backtests = reuse_budget.used + reuse_budget.preparation_used - calls_before
    return {
        "applicable": True, "variants": records, "variant_count": len(records),
        **plateau,
        "backtest_count": backtests, "positive_fraction": positive_fraction,
        "stability_scope": "absolute_net" if config.separate_parameter_evidence else "legacy_joint",
        "joint_positive_fraction": sum(r.get("joint_passed", r["passed"]) for r in records) / len(records),
        "median_neighbor_return": median_return if math.isfinite(median_return) else None,
        "median_neighbor_sharpe": median_sharpe if math.isfinite(median_sharpe) else None,
        "return_degradation": return_degradation,
        "sharpe_degradation": sharpe_degradation,
        "positive_fraction_shortfall": fraction_shortfall,
        "penalty_units": return_degradation + sharpe_degradation + fraction_shortfall,
        "perturbation": config.parameter_perturbation,
        "period_start": start.date().isoformat(), "period_end": end.date().isoformat(),
    }


def aggregate_cost_score(segments, full, config, nodes, *, stability=None):
    """Rank either legacy regularized Sharpe or a conservative net envelope."""
    for metrics in [full, *segments]:
        for name in ("sharpe", "total_return", "max_drawdown"):
            value = metrics.get(name)
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"non-finite all_costs metric: {name}")
    sharpes = [m["sharpe"] for m in segments]
    worst = min(sharpes)
    primary = float(np.median(sharpes) - config.stability_penalty * np.std(sharpes)
                    - config.worst_quarter_penalty * max(0.0, -worst))
    concentration_cost = leave_best_cost = 0.
    if config.stability_mode == "continuous_leave_best_out":
        if not isinstance(stability, dict):
            raise ValueError("continuous stability evidence is missing")
        concentration = stability.get("positive_quarter_profit_concentration")
        remaining = stability.get("leave_best_quarter_out", {})
        if concentration is None or not math.isfinite(float(concentration)):
            raise ValueError("continuous profit concentration is undefined")
        remaining_sharpe = remaining.get("sharpe")
        if remaining_sharpe is None or not math.isfinite(float(remaining_sharpe)):
            raise ValueError("leave-best-quarter-out Sharpe is undefined")
        concentration_cost = config.concentration_penalty * max(
            0.0, float(concentration) - config.validation_max_profit_concentration
        )
        leave_best_cost = config.leave_best_out_penalty * max(0.0, -float(remaining_sharpe))
    if config.robust_net_objective:
        uncertainty = stability.get("net_uncertainty", {})
        lower_bound = uncertainty.get("lower_bound")
        if lower_bound is None or not math.isfinite(float(lower_bound)):
            raise ValueError("net Sharpe uncertainty evidence is missing")
        # All components have Sharpe units. One strong regime cannot compensate
        # for a weak lower tail or for excessive estimation uncertainty.
        components = [lower_bound, np.quantile(sharpes, .25), remaining_sharpe]
        if config.temporal_robust_objective:
            temporal = stability.get("temporal_state")
            if not isinstance(temporal, dict):
                raise ValueError("temporal robust objective evidence is missing")
            time_bound = temporal.get("robust_sharpe_lower_bound")
            # Missing cells are unknown, not a fabricated zero. Such a base
            # score remains provisional; the shared state gate cannot certify it.
            if time_bound is not None:
                if not math.isfinite(float(time_bound)):
                    raise ValueError("temporal robust objective is nonfinite")
                if not config.state_risk_separation:
                    components.append(float(time_bound))
        primary = float(min(components))
    drawdown = max(m["max_drawdown"] for m in segments)
    if config.robust_net_objective:
        drawdown = max(drawdown, full["max_drawdown"])
    quarter_dispersion = float(np.std(sharpes)) if sharpes else 0.0
    dispersion_cost = config.quarter_dispersion_penalty * quarter_dispersion
    base_primary = float(primary - (concentration_cost + leave_best_cost + dispersion_cost
                                    + config.drawdown_penalty * drawdown
                                    + config.complexity_penalty * nodes))
    # Admission gates: hard rejection reasons by default. In soft mode the
    # same conditions are converted into a bounded penalty on the objective
    # (units of the training objective), so search keeps ranking candidates
    # instead of only keeping in-sample extremes. Structural reasons
    # (coverage, direction calibration, breadth) remain hard elsewhere.
    soft_mode = getattr(config, "training_gate_mode", "hard") == "soft"
    gate_shortfall = 0.0
    gate_reasons = []
    if full["total_return"] <= 0:
        gate_shortfall += 1.0
        gate_reasons.append("training all_costs return is not positive")
    if full["sharpe"] <= config.min_all_costs_sharpe:
        gate_shortfall += float(np.clip(
            (config.min_all_costs_sharpe - full["sharpe"])
            / max(config.min_all_costs_sharpe, 1e-9), 0.0, 1.0))
        gate_reasons.append("training all_costs Sharpe does not exceed threshold")
    positive_quarters = sum(m["total_return"] > 0 for m in segments)
    if positive_quarters <= len(segments) / 2:
        gate_shortfall += float((len(segments) / 2 - positive_quarters) / max(len(segments), 1))
        gate_reasons.append("not a majority of positive all_costs quarters")
    if base_primary <= 0:
        gate_shortfall += float(np.clip(-base_primary, 0.0, 1.0))
        gate_reasons.append("risk-adjusted all_costs objective is not positive")
    if config.temporal_robust_objective and temporal["admission_status"] == "failed":
        gate_shortfall += 1.0
        gate_reasons.append("training time/state cells show confirmed losses")
    if config.quality_diversity_elites:
        if stability["worst_quarter_return"] < -config.validation_max_quarter_loss:
            gate_shortfall += float(np.clip(
                (-config.validation_max_quarter_loss - stability["worst_quarter_return"])
                / max(config.validation_max_quarter_loss, 1e-9), 0.0, 1.0))
            gate_reasons.append("training worst quarter loss exceeds limit")
        remaining_gate = stability["leave_best_quarter_out"]
        if (remaining_gate["total_return"] <= config.validation_min_remaining_return
                or remaining_gate["sharpe"] <= config.validation_min_remaining_sharpe):
            gate_shortfall += 1.0
            gate_reasons.append("training leave-best-quarter-out performance is not positive")
    gate_penalty = float(config.training_gate_penalty * gate_shortfall) if soft_mode else 0.0
    # Select the objective first; common penalties must never be overwritten.
    envelope = primary
    primary = base_primary - gate_penalty
    if isinstance(stability, dict):
        stability["objective_components"] = {
            "units": "annualized_sharpe", "envelope": envelope,
            "concentration_penalty": concentration_cost,
            "leave_best_out_penalty": leave_best_cost,
            "quarter_dispersion_penalty": dispersion_cost,
            "quarter_dispersion_sharpe_std": quarter_dispersion,
            "training_gate_penalty": gate_penalty,
            "training_gate_shortfall": gate_shortfall,
            "training_gate_mode": getattr(config, "training_gate_mode", "hard"),
            "drawdown_penalty": config.drawdown_penalty * drawdown,
            "complexity_penalty": config.complexity_penalty * nodes, "primary": primary,
            "temporal_bound_used": config.temporal_robust_objective and time_bound is not None
                                   and not config.state_risk_separation,
            **({"quality_scope": "global_net_account; conditional risk is a separate objective"}
               if config.state_risk_separation else {}),
        }
    reasons = [] if soft_mode else list(gate_reasons)
    if soft_mode and isinstance(stability, dict):
        stability["objective_components"]["soft_gate_reasons"] = list(gate_reasons)
    if config.state_risk_separation:
        stability["objective_components"]["quality_reasons"] = [
            r for r in reasons if r != "training time/state cells show confirmed losses"]
    return (primary, float(worst), -nodes), tuple(reasons)


def quarter_sharpe_dispersion(returns):
    """Population std of annualized net Sharpe across quarters of one ledger."""
    series = pd.Series(returns, copy=True).astype(float)
    if series.empty or not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("quarter Sharpe dispersion requires dated net returns")
    periods = series.index.to_period("Q")
    sharpes = []
    for quarter in periods.unique().sort_values():
        sample = series.loc[periods == quarter]
        if len(sample) < 2:
            continue
        metrics = summarize_returns(sample, periods_per_year=365)
        value = metrics.get("sharpe")
        if value is not None and math.isfinite(float(value)):
            sharpes.append(float(value))
    if len(sharpes) < 2:
        raise ValueError("quarter Sharpe dispersion requires at least two quarters")
    return float(np.std(sharpes))


def newey_west_t(values, *, lags):
    """HAC (Bartlett kernel) t-statistic of a daily series mean."""
    series = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    n = int(len(series))
    if n < 2:
        return None
    x = series.to_numpy()
    mean = float(x.mean())
    centered = x - mean
    lrv = float(np.dot(centered, centered) / n)
    for lag in range(1, min(int(lags), n - 1) + 1):
        gamma = float(np.dot(centered[lag:], centered[:-lag]) / n)
        lrv += 2.0 * (1.0 - lag / (lags + 1.0)) * gamma
    if not np.isfinite(lrv) or lrv <= 0:
        return None
    return float(mean / math.sqrt(lrv / n))


def _matched_daily_rank_ic(panel, labels):
    """Rank with pairwise deletion, then correlate ranks within each session."""
    from factor_common.metrics import MIN_CROSS_SECTION

    common = np.isfinite(panel) & np.isfinite(labels)
    n = common.sum(axis=1)
    left = panel.where(common).rank(axis=1)
    right = labels.where(common).rank(axis=1)
    rho = left.corrwith(right, axis=1)
    return pd.DataFrame({"date": panel.index, "rank_ic": rho.to_numpy(),
                         "n_pairs": n.to_numpy()}).loc[(n.ge(MIN_CROSS_SECTION) & rho.notna()).to_numpy()]


def rank_complexity(tree, config):
    from .daily_intraday.expression import node_count
    if config.residual_input_scale == "percentile":
        while tree.op in {"rank", "centered_rank", "context_rank", "xs_demean"}:
            tree = tree.children[0]
    return node_count(tree)


def residual_rank_objective(signal, labels, data, config, direction):
    """Use the same eligible cells, quarter purge and frozen direction for both ICs."""
    from .exposure import training_residual

    if not data.training_styles:
        raise ValueError("residual IC requires bounded training styles")
    residual = training_residual(signal, data.training_styles, config.min_pairs,
                                 scale=config.residual_input_scale)
    common = residual.notna() & signal.notna()
    quality = data.quality_eligible.fillna(False)
    if common.to_numpy().sum() < config.min_cell_coverage * quality.to_numpy().sum():
        return None
    periods = signal.index.to_period("Q")
    quarters = periods.unique().sort_values()
    usable = signal.index + pd.Timedelta(days=1 + config.hold_days) <= periods.end_time.normalize()
    matched_labels = labels.where(common)
    matched_labels.loc[~usable] = np.nan
    summaries = []
    for panel in (signal, residual):
        daily = _matched_daily_rank_ic(panel.where(common), matched_labels)
        daily = daily.loc[(daily.n_pairs >= config.min_pairs) & daily.rank_ic.notna()]
        daily = daily.set_index("date", drop=False)
        summaries.append(daily)
    dates = summaries[0].index.intersection(summaries[1].index)
    if len(dates) < config.min_day_coverage * quality.any(axis=1).sum():
        return None
    daily_periods = pd.to_datetime(dates).to_period("Q")
    if any((daily_periods == q).sum() < config.min_quarter_days for q in quarters):
        return None
    raw, neutral = [
        rank_ic_t_summary(frame.loc[dates], calibration_quarter=quarters[0],
                          scoring_quarters=quarters[1:], lags=config.net_hac_lags,
                          direction=direction)
        for frame in summaries
    ]
    weight = config.residual_ic_weight
    if neutral is None or (raw is None and weight < 1):
        return None
    combined = dict(neutral, raw_matched=raw, residual=neutral, residual_weight=weight)
    if weight < 1:
        for key in ("t", "mean_rank_ic"):
            combined[key] = (1 - weight) * raw[key] + weight * neutral[key]
        combined["quarter_means"] = {
            q: (1 - weight) * raw["quarter_means"][q] + weight * value
            for q, value in neutral["quarter_means"].items()
        }
    return combined


def rank_ic_t_summary(daily, *, calibration_quarter, scoring_quarters, lags, direction=None):
    """Signed daily cross-sectional rank-IC HAC t on post-calibration quarters.

    Lower-variance training statistic than a Sharpe difference on the same
    ~120 rebalance periods: it pools the 48-instrument cross-section each day.
    """
    if "rank_ic" not in daily or daily.empty:
        return None
    frame = daily.loc[daily["rank_ic"].notna() & daily["n_pairs"].notna()].copy()
    if frame.empty:
        return None
    periods = pd.to_datetime(frame["date"]).dt.to_period("Q")
    if direction is None:
        calibration = frame.loc[periods == calibration_quarter, "rank_ic"].astype(float).mean()
        if not np.isfinite(calibration) or calibration == 0:
            return None
        direction = 1 if calibration > 0 else -1
    scoring_quarters = list(scoring_quarters)
    scoring = frame.loc[periods.isin(scoring_quarters)]
    if len(scoring) < 2:
        return None
    signed = float(direction) * scoring["rank_ic"].astype(float)
    t_value = newey_west_t(signed, lags=lags)
    if t_value is None:
        return None
    scoring_periods = pd.to_datetime(scoring["date"]).dt.to_period("Q")
    quarter_means = {}
    for quarter in scoring_quarters:
        sample = signed.loc[scoring_periods == quarter]
        if len(sample):
            quarter_means[str(quarter)] = float(sample.mean())
    return {
        "direction": int(direction), "t": float(t_value),
        "mean_rank_ic": float(signed.mean()), "days": int(len(signed)),
        "hac_lags": int(lags), "quarter_means": quarter_means,
    }


def _training_reference_score(objective, similarities, incremental, config, nodes):
    """Apply the selectable training objective while preserving legacy behavior."""
    reasons = []
    if any(item["too_similar"] for item in similarities):
        reasons.append("training candidate too similar to fixed reference")
    if config.training_reference_objective == "similarity_only":
        return objective, tuple(reasons)
    if config.training_reference_objective == "similarity_penalty":
        penalty = config.reference_similarity_penalty * max(
            max(0.0, item["return_correlation"], item["position_overlap"])
            for item in similarities
        )
        score = (objective[0] - penalty, *objective[1:])
        if score[0] <= 0:
            reasons.append("reference-adjusted objective is not positive")
        return score, tuple(reasons)
    if incremental is None:
        raise ValueError("portfolio incremental training evidence is missing")
    delta = incremental.get("sharpe_increment")
    if delta is None or not math.isfinite(float(delta)):
        raise ValueError("portfolio incremental training Sharpe is undefined")
    score = (float(delta) - config.complexity_penalty * nodes, *objective[1:])
    if float(delta) <= 0:
        reasons.append(
            "training fixed equal-weight portfolio Sharpe does not improve reference"
        )
    return score, tuple(reasons)


def reference_objective(objective, returns, positions, data, config, *, start, end, nodes):
    """Score one candidate/neighbor under the configured fixed-reference objective.

    Returns ``(score, reasons, similarities, incremental, penalty)``. The same
    helper is used for the candidate itself and for every parameter-perturbation
    neighbor so a non-similarity objective stays on one scale during plateau
    admission.
    """
    from .incremental import incremental_evidence, reference_evidence
    incremental = None
    if config.training_reference_objective == "portfolio_incremental_sharpe":
        incremental = incremental_evidence(
            returns, positions, data, config, start=start, end=end,
        )
        similarities = incremental["comparisons"]
    else:
        from .selection import trading_similarity
        similarities = [{"reference_id": record["reference_id"], **trading_similarity(
            returns, record["returns"], positions, record["positions"], config)}
            for record in reference_evidence(data, config, start=start, end=end)]
    score, reasons = _training_reference_score(
        objective, similarities, incremental, config, nodes
    )
    if (config.training_reference_objective == "portfolio_incremental_sharpe"
            and config.quarter_dispersion_penalty > 0):
        dispersion = quarter_sharpe_dispersion(returns)
        dispersion_cost = config.quarter_dispersion_penalty * dispersion
        score = (score[0] - dispersion_cost, *score[1:])
        if incremental is not None:
            incremental["quarter_dispersion_sharpe_std"] = dispersion
            incremental["quarter_dispersion_penalty"] = dispersion_cost
    penalty = (
        config.reference_similarity_penalty * max(
            max(0.0, item["return_correlation"], item["position_overlap"])
            for item in similarities
        ) if config.training_reference_objective == "similarity_penalty" else 0.0
    )
    return score, reasons, similarities, incremental, penalty


@observe_candidate_accounts
def score_all_costs(values, labels, data, config, nodes, *, selection_key=None, baseline_tree=None):
    """IC screens coverage/calibrates direction only; cost Sharpe ranks trees."""
    from .config import explicit_research_stage_plan, require_research_training
    stage_plan = explicit_research_stage_plan(config)
    if stage_plan is not None or config.behavior_diversity or config.dsr_diagnostics or config.layered_elites:
        require_research_training(data.stage, config)
    periods = data.opens.index.to_period("Q")
    quarters = periods.unique().sort_values()
    expected_quarters = 5 if stage_plan is not None else 4
    if len(quarters) != expected_quarters or any(
        data.stage.start > q.start_time or data.stage.end < q.end_time.normalize()
        for q in quarters
    ) or not quarters.equals(pd.period_range(quarters[0], periods=expected_quarters, freq="Q")):
        requirement = "five" if stage_plan is not None else "four"
        raise ValueError(f"all_costs fitness requires {requirement} complete consecutive quarters")
    usable = data.opens.index + pd.Timedelta(days=1 + config.hold_days) <= periods.end_time.normalize()
    purged = labels.copy()
    purged.loc[~usable] = np.nan
    quality = data.quality_eligible.fillna(False).astype(bool)
    signal = values.replace([np.inf, -np.inf], np.nan).where(quality)
    daily = (_matched_daily_rank_ic(signal, purged) if config.residual_input_scale == "percentile"
             else _daily_ic(signal, purged))
    daily = daily.loc[(daily.n_pairs >= config.min_pairs) & daily.rank_ic.notna()]
    daily_periods = pd.to_datetime(daily.date).dt.to_period("Q")
    counts = {str(q): int((daily_periods == q).sum()) for q in quarters}
    calibration = daily.loc[daily_periods == quarters[0], "rank_ic"].mean()
    direction = 1 if calibration > 0 else -1
    reasons = []
    if not np.isfinite(calibration) or calibration == 0:
        reasons.append("direction calibration unavailable")
    if any(n < config.min_quarter_days for n in counts.values()):
        reasons.append("insufficient quarterly IC coverage")
    day_coverage = len(daily) / max(1, int(quality.any(axis=1).sum()))
    cell_coverage = int(signal.notna().to_numpy().sum()) / max(1, int(quality.to_numpy().sum()))
    if day_coverage < config.min_day_coverage or cell_coverage < config.min_cell_coverage:
        reasons.append("insufficient signal coverage")
    diagnostics = {
        "objective": "all_costs_sharpe", "direction": direction,
        "signal_semantics": {
            "median_unique_values": float(signal.nunique(axis=1).median()),
            "informative_days": int(signal.nunique(axis=1).ge(2).sum()),
            "constant_days": int(signal.nunique(axis=1).eq(1).sum()),
            "group_tie_policy": cost_profile(config, direction).group_tie_policy,
        },
        "calibration_quarter": str(quarters[0]), "quarter_valid_days": counts,
        "day_coverage": day_coverage, "cell_coverage": cell_coverage,
        "accounting_fingerprint": data.audit.get("accounting_fingerprint"),
        "profile": asdict(cost_profile(config, direction)),
    }
    if stage_plan is not None:
        diagnostics["research_stage_plan"] = stage_plan.asdict()
    if config.signal_breadth_gate:
        breadth = signal_breadth_evidence(signal.loc[quarters[1].start_time:], config, direction)
        diagnostics["signal_breadth"] = breadth
        if not breadth["passed"]:
            reasons.append("training signal tie concentration or net-side breadth fails")
    scoring_quarters = (list(quarters[1:]) if config.stability_mode == "continuous_leave_best_out"
                        else list(quarters))
    rank_ic_summary = None
    if getattr(config, "rank_ic_objective", False):
        if config.residual_ic_weight:
            rank_ic_summary = residual_rank_objective(signal, purged, data, config, direction)
        else:
            rank_ic_summary = rank_ic_t_summary(
                daily, calibration_quarter=quarters[0], scoring_quarters=scoring_quarters,
                lags=config.net_hac_lags, direction=direction,
            )
        diagnostics["rank_ic_objective"] = rank_ic_summary
        if rank_ic_summary is None:
            reasons.append("rank-IC t objective is unavailable")
    if reasons:
        diagnostics["reasons"] = reasons
        return (None, None, -nodes), False, tuple(reasons), direction, diagnostics
    try:
        segments = {}
        dual = None
        continuous_stability = None
        if config.stability_mode == "continuous_leave_best_out":
            scoring_start = quarters[1].start_time
            scoring_result = evaluate_cost_window(
                values, data, config, direction, scoring_start, data.stage.end,
                **({"include_positions": True} if (config.reference_factor or config.quality_diversity_elites
                                                   or config.legal_variation) else {}),
            )
            scoring_metrics, scoring_returns = scoring_result[:2]
            if config.mechanism_context_templates or config.legal_variation:
                # Diagnostic only: actual side membership, not formula hashes.
                from .evaluator import _frame_fingerprint
                diagnostics["position_membership_id"] = _frame_fingerprint(np.sign(scoring_result[2]))
            dual = None
            if (config.baseline_comparison_mode == "valid_accounts" and baseline_tree is not None
                    and not data.baseline_evidence.get("ready")
                    and expression_hash(baseline_tree) in data.baseline_evidence.get("fixed_ids", set())):
                from .baselines import register_comparison
                dual = evaluate_dual_window(values, data, config, direction, scoring_start, data.stage.end,
                                            include_positions=config.separate_parameter_evidence)
                register_comparison(baseline_tree, dual, data, config, direction)
            continuous_stability = training_net_stability(scoring_returns, config)
            segments = continuous_stability["quarters"]
            scoring_full = scoring_metrics
            if config.parent_block_rank:
                diagnostics["parent_quarter_sharpes"] = parent_quarter_sharpes(
                    scoring_returns, cost_profile(config, direction), min_days=config.min_quarter_days)
        else:
            for q in quarters[1:]:
                metrics, returns = evaluate_cost_window(
                    values, data, config, direction, q.start_time, q.end_time.normalize(),
                )
                if len(returns) < config.min_quarter_days:
                    raise ValueError("insufficient all_costs accounting days")
                segments[str(q)] = metrics
            scoring_full = None
        full_result = evaluate_cost_window(
            values, data, config, direction, data.stage.start, data.stage.end,
            **({"include_positions": True} if config.reference_factor else {}),
        )
        full = full_result[0]
        if config.temporal_state_selection:
            from .temporal import temporal_state_evidence
            if dual is None:
                dual = evaluate_dual_window(values, data, config, direction, scoring_start, data.stage.end,
                                            include_positions=config.separate_parameter_evidence)
            context = data.baseline_evidence.get("temporal_context")
            if context is None:
                context = training_regime_context(data, config)
                data.baseline_evidence["temporal_context"] = context
            diagnostics["temporal_state"] = temporal_state_evidence(dual, context, config)
            if baseline_tree is not None:
                frozen_temporal = data.fitness_diagnostics.get(expression_hash(baseline_tree), {}).get("temporal_state", {})
                if "selection_score" in frozen_temporal:
                    diagnostics["temporal_state"]["selection_score"] = frozen_temporal["selection_score"]
            if config.temporal_robust_objective:
                continuous_stability["temporal_state"] = diagnostics["temporal_state"]
        objective, reasons = aggregate_cost_score(
            list(segments.values()), scoring_full or full, config, nodes,
            stability=continuous_stability,
        )
        if getattr(config, "rank_ic_objective", False):
            if rank_ic_summary is not None and math.isfinite(rank_ic_summary["t"]):
                ic_values = list(rank_ic_summary["quarter_means"].values())
                ic_quarter_std = float(np.std(ic_values)) if ic_values else 0.0
                gate_penalty = 0.0
                if isinstance(continuous_stability, dict):
                    gate_penalty = float(continuous_stability.get(
                        "objective_components", {}).get("training_gate_penalty", 0.0))
                complexity = rank_complexity(baseline_tree, config) if baseline_tree is not None else nodes
                ic_primary = (float(rank_ic_summary["t"]) - config.complexity_penalty * complexity
                              - config.quarter_dispersion_penalty * ic_quarter_std
                              - gate_penalty)
                if not reasons:
                    objective = (ic_primary, *objective[1:])
                rank_ic_summary["objective_primary"] = ic_primary
                rank_ic_summary["quarter_dispersion_ic_std"] = ic_quarter_std
                rank_ic_summary["training_gate_penalty"] = gate_penalty
            elif not any("rank-IC" in reason for reason in reasons):
                reasons += ("rank-IC t objective is unavailable",)
        if config.exploration_niches:
            # Preserve training quality before an admission constraint clips it.
            # The original objective/reasons and every admission gate still apply.
            diagnostics["exploration_score"] = list(objective)
            if config.state_risk_separation:
                diagnostics["absolute_quality"] = float(objective[0])
                diagnostics["absolute_quality_reasons"] = list(continuous_stability["objective_components"]["quality_reasons"])
                diagnostics["absolute_quality_scope"] = "global net account before conditional risk, delta and reference admission"
            exploration_result = scoring_result if config.stability_mode == "continuous_leave_best_out" else full_result
            diagnostics["exploration_accounting_period"] = {
                "start": str(exploration_result[1].index[0].date()),
                "end": str(exploration_result[1].index[-1].date()),
            }
            diagnostics["exploration_quality_reasons"] = list(reasons)
            diagnostics["exploration_validity_passed"] = False
        if config.cross_regime_elites:
            if dual is None:
                dual = evaluate_dual_window(values, data, config, direction, scoring_start, data.stage.end,
                                            include_positions=config.separate_parameter_evidence)
            trading = dual["trading_net"]["metrics"]
            adverse = funding_adverse_evidence(dual, config)
            diagnostics["three_day_accounts"] = {"trading_net": trading,
                                                 "all_costs": dual["all_costs"]["metrics"],
                                                 "adverse_funding": adverse}
            if trading["total_return"] <= 0 or trading["sharpe"] <= config.min_trading_net_sharpe:
                reasons += ("3-day trading-net edge is insufficient",)
            if not adverse["passed"]:
                reasons += tuple(adverse.get('reasons') or ["3-day funded return fails adverse-funding limit"])
        research_result = scoring_result if config.stability_mode == "continuous_leave_best_out" else full_result
        if config.baseline_guided_search:
            from .baselines import incremental_objective
            if baseline_tree is None:
                raise ValueError("baseline-guided fitness requires the exact candidate tree")
            if config.exploration_incremental_pareto and dual is None:
                dual = evaluate_dual_window(values, data, config, direction, scoring_start, data.stage.end)
            objective, extra, incremental = incremental_objective(
                baseline_tree, research_result[1], data, config, objective,
                **({"dual": dual, "direction": direction} if config.exploration_incremental_pareto else {}))
            reasons += extra
            diagnostics["baseline_incremental"] = incremental
        if config.dsr_diagnostics:
            from .research import return_moments
            diagnostics["return_moments"] = return_moments(research_result[1])
        similarities = []
        if config.reference_factor:
            reference_result = (
                scoring_result
                if config.stability_mode == "continuous_leave_best_out"
                else full_result
            )
            _, returns, positions = reference_result
            objective, reference_reasons, similarities, incremental, penalty = reference_objective(
                objective, returns, positions, data, config,
                start=(scoring_start if config.stability_mode == "continuous_leave_best_out" else data.stage.start),
                end=data.stage.end, nodes=nodes,
            )
            reasons += reference_reasons
            diagnostics["reference_comparison"] = {"comparisons": similarities,
                "penalty": penalty,
                "reference_id": config.reference_factor,
                "training_objective": config.training_reference_objective}
            if incremental is not None:
                diagnostics["training_incremental"] = incremental
        if config.separate_parameter_evidence:
            from .baselines import qualification_evidence
            route = qualification_evidence(baseline_tree, dual, data, config,
                diagnostics.get("baseline_incremental", {}), similarities)
            diagnostics["qualification"] = route
            if config.behavior_account_search:
                from .baselines import behavior_account_identity
                diagnostics["behavior_account_id"] = behavior_account_identity(values, dual, data, config, direction)
            if route["increment_required"] and not diagnostics["baseline_incremental"].get("passed"):
                objective = (min(objective[0], 0.), *objective[1:])
                reasons += ("replacement lacks paired dual-ledger improvement",)
        if config.required_execution_interval is not None and not reasons:
            interval = config.required_execution_interval
            execution_metrics, execution_returns = evaluate_cost_window(
                values, data, config, direction, scoring_start, data.stage.end,
                rebalance_days=interval,
            )
            execution_stability = training_net_stability(execution_returns, config)
            execution_score, execution_reasons = aggregate_cost_score(
                list(execution_stability["quarters"].values()),
                execution_metrics, config, nodes, stability=execution_stability,
            )
            diagnostics["required_execution_training"] = {
                "interval": interval, "scoring_period": execution_metrics,
                "stability": execution_stability, "score": list(execution_score),
                "reasons": list(execution_reasons),
            }
            objective = (min(objective[0], execution_score[0]),
                         min(objective[1], execution_score[1]), objective[2])
            reasons += tuple(f"{interval}-day training execution: {reason}"
                             for reason in execution_reasons)
        if config.behavior_diversity:
            from .research import behavior_evidence
            diagnostics["behavior"] = behavior_evidence(
                research_result[0], research_result[1], data, similarities,
            )
        diagnostics.update(
            segments=segments, full_training_period=full,
            scoring_period=(scoring_full or full),
            continuous_stability=continuous_stability,
            score=list(objective), reasons=list(reasons),
        )
        if config.exploration_niches:
            # A later dual-ledger/reference error invalidates the computation
            # even when a funded raw score was already available.
            diagnostics["exploration_validity_passed"] = True
        if config.incremental_variation_feedback:
            from .baselines import remember_feedback_account
            remember_feedback_account(baseline_tree, dual, data, config, direction)
        if config.quality_diversity_elites and not reasons:
            # Use the same post-calibration window as quality/parameter checks.
            # Cache only eligible strategies; never serialize pandas ledgers in JSON.
            if selection_key is not None:
                data.selection_evidence[selection_key] = (scoring_returns, scoring_result[2])
            if config.rank_ic_objective:
                from .evaluator import _frame_fingerprint
                diagnostics["selection_identities"] = {
                    "signal": _frame_fingerprint((signal.loc[scoring_start:] * direction).rank(axis=1)),
                    "returns": _frame_fingerprint(scoring_returns.to_frame("net")),
                    "positions": _frame_fingerprint(np.sign(scoring_result[2])),
                }
            diagnostics["selection_period"] = {
                "start": scoring_start.date().isoformat(),
                "end": data.stage.end.date().isoformat(),
            }
        return objective, not reasons, reasons, direction, diagnostics
    except ValueError as exc:
        diagnostics["reasons"] = [str(exc)]
        return (None, None, -nodes), False, (str(exc),), direction, diagnostics
