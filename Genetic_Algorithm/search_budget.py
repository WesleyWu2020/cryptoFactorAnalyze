"""Count actual training backtest invocations, scoped to one search/data bundle."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns


class BacktestBudgetExhausted(RuntimeError):
    pass


class ResearchCycleReservationExceeded(RuntimeError):
    def __init__(self, details):
        super().__init__('research cycle exceeded its whole-cohort reservation')
        self.details = details


class CohortDemandCache:
    """Memoize only refusals, for the exact current cost state and parent cohort."""
    def __init__(self):
        self.state = None
        self.refused = {}
        self.hits = 0
        self.estimates = 0
        self.elapsed_ns = 0

    def check(self, state, cohort, estimate):
        started = perf_counter_ns()
        if state != self.state:
            self.state, self.refused = state, {}
        if cohort in self.refused:
            self.hits += 1
            result, fresh = self.refused[cohort], False
        else:
            result, fresh = estimate(), True
            self.estimates += 1
            if not result['affordable']:
                self.refused[cohort] = result
        self.elapsed_ns += perf_counter_ns() - started
        return result, fresh

    def report(self):
        return {'rejection_cache_hits': self.hits, 'fresh_estimates': self.estimates,
                'decision_elapsed_ns': self.elapsed_ns,
                'current_state_rejections': len(self.refused)}


class BudgetTailStagnation:
    """A bounded attempt policy, never a proof that random grammar is exhausted.

    Observe only complete generations, after their independent discovery slots.
    Evidence/physical-budget progress or a generation without a cost refusal
    resets the counter. The patience is fixed before search by the config.
    """
    def __init__(self, patience):
        self.patience = patience
        self.state = None
        self.stagnant = 0

    def observe(self, before, after, *, budget_rejected):
        if before != after or not budget_rejected:
            self.stagnant = 0
        else:
            self.stagnant = self.stagnant + 1 if self.state == after else 1
        self.state = after
        return self.stagnant >= self.patience


def completion_demand(tasks, *, cycle_remaining=None, pending_calls=0):
    """Union named physical tasks; cycle estimates top up, never double count.

    Task keys are (kind, candidate_id). No speculative raw-cache discount is
    used: a cached account can be evicted before a later check.
    """
    union = {}
    for key, calls in tasks:
        if type(calls) is not int or calls < 0:
            raise ValueError('completion demand requires nonnegative integer calls')
        union[key] = max(union.get(key, 0), calls)
    if type(pending_calls) is not int or pending_calls < 0:
        raise ValueError('pending calls must be a nonnegative integer')
    topups = {}
    for child, calls in (cycle_remaining or {}).items():
        if type(calls) is not int or calls < 0:
            raise ValueError('cycle demand requires nonnegative integer calls')
        known = sum(n for (_, identifier), n in union.items() if identifier == child)
        topups[child] = max(0, calls - known)
    return {'task_calls': sum(union.values()), 'cycle_topup_calls': sum(topups.values()),
            'pending_calls': pending_calls,
            'total_calls': sum(union.values()) + sum(topups.values()) + pending_calls,
            'tasks': [{'kind': k, 'candidate_id': i, 'calls': n} for (k, i), n in sorted(union.items())],
            'cycle_topups': topups, 'cache_discount': False}


@dataclass
class BacktestBudget:
    data: object
    limit: int | None
    used: int = 0
    category: str = "base_fitness"
    calls_by_category: dict = field(default_factory=dict)
    separate_preparation: bool = False
    preparing: bool = False
    preparation_used: int = 0
    preparation_limit: int = 4096
    cache_hits: int = 0
    preparation_by_category: dict = field(default_factory=dict)
    total_limit: int | None = None
    raw_account_cache: dict = field(default_factory=dict, repr=False)
    preparation_bundle_reuse: dict = field(default_factory=dict, repr=False)

    def can_afford(self, calls):
        if self.total_limit is not None and self.used + self.preparation_used + calls > self.total_limit:
            return False
        if self.separate_preparation and self.preparing:
            return self.preparation_used + calls <= self.preparation_limit
        return self.limit is None or self.used + calls <= self.limit

    def charge(self):
        if not self.can_afford(1):
            raise BacktestBudgetExhausted("training backtest budget exhausted")
        if self.separate_preparation and self.preparing:
            self.preparation_used += 1
            self.preparation_by_category[self.category] = self.preparation_by_category.get(self.category, 0) + 1
        else:
            self.used += 1
        self.calls_by_category[self.category] = self.calls_by_category.get(self.category, 0) + 1

    def report(self):
        result = {"limit": self.limit, "used": self.used, "remaining": self.limit - self.used if self.limit is not None else None,
                "unit": "run_backtest invocation (all scenarios share one call)",
                "includes": ["reference_library", "fixed_baselines", "base_fitness",
                             "parameter_neighbors", "training_regime_checks"],
                "training_only": True, "calls_by_category": dict(sorted(self.calls_by_category.items()))}
        if self.separate_preparation:
            result.update(budget_scope="new_search_calls; preparation charged separately",
                          preparation_limit=self.preparation_limit, preparation_used=self.preparation_used,
                          preparation_calls_by_category=dict(sorted(self.preparation_by_category.items())),
                          actual_calls=self.used + self.preparation_used, certified_cache_hits=self.cache_hits)
        telemetry = _TELEMETRY.get()
        if self.total_limit is not None:
            result.update(total_limit=self.total_limit, total_remaining=self.total_limit - self.used - self.preparation_used)
        if telemetry is not None:
            result['telemetry'] = telemetry.report()
        if self.preparation_bundle_reuse:
            from copy import deepcopy
            result['preparation_bundle_reuse'] = deepcopy(self.preparation_bundle_reuse)
        if self.raw_account_cache:
            result['raw_account_reuse'] = {k: dict(v) if isinstance(v, dict) else v
                                           for k, v in self.raw_account_cache.items() if k != 'entries'}
        return result


_CURRENT = ContextVar("gp_training_backtest_budget", default=None)
_TELEMETRY = ContextVar('gp_backtest_telemetry', default=None)
_IDENTITY = ContextVar('gp_backtest_identity', default={})
_TOTAL_LIMIT = ContextVar('gp_total_backtest_limit', default=None)
_PREPARATION_LIMIT = ContextVar('gp_preparation_backtest_limit', default=4096)


@contextmanager
def backtest_total_limit(limit, *, preparation_limit=None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('total backtest limit must be a positive integer or None')
    if preparation_limit is not None and (type(preparation_limit) is not int or preparation_limit < 1):
        raise ValueError('preparation backtest limit must be a positive integer or None')
    token = _TOTAL_LIMIT.set(limit)
    preparation_token = _PREPARATION_LIMIT.set(
        _PREPARATION_LIMIT.get() if preparation_limit is None else preparation_limit,
    )
    try:
        yield
    finally:
        _PREPARATION_LIMIT.reset(preparation_token)
        _TOTAL_LIMIT.reset(token)


class BacktestTelemetry:
    """Bounded-memory JSONL instrumentation; never stores panels or returns."""

    def __init__(self, path, *, arm, seed):
        if not isinstance(arm, str) or not arm or type(seed) is not int:
            raise ValueError('telemetry requires an explicit arm and integer seed')
        self.path, self.arm, self.seed = Path(path).resolve(), arm, seed
        self.events = self.calls = self.charges = self.failures = self.skipped = 0
        self.handle = None
        self.complete = False

    def emit(self, event, **fields):
        if self.failures:
            return
        row = {'version': 1, 'event_sequence': self.events + 1,
               'arm': self.arm, 'seed': self.seed, 'event': event, **fields}
        try:
            self.handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            self.handle.flush()
            self.events += 1
        except Exception:
            # Telemetry failure must not alter the trading calculation or mask its exception.
            self.failures += 1

    def report(self):
        return {'protocol': 'training_backtest_telemetry_v1', 'path': str(self.path),
                'events_written': self.events, 'physical_calls_started': self.calls,
                'accounted_charges_seen': self.charges,
                'write_failures': self.failures, 'skipped_out_of_scope': self.skipped,
                'complete': self.complete}


@contextmanager
def backtest_telemetry(path, *, arm, seed):
    """Opt in explicitly around a training search; files are exclusive, never appended."""
    if _TELEMETRY.get() is not None:
        raise ValueError('nested telemetry sessions are not supported')
    recorder = BacktestTelemetry(path, arm=arm, seed=seed)
    code_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ('search_budget.py', 'cost_fitness.py', 'evolution.py', 'incremental.py')}
    recorder.path.parent.mkdir(parents=True, exist_ok=True)
    recorder.handle = recorder.path.open('x', encoding='utf-8')
    token = _TELEMETRY.set(recorder)
    identity_token = _IDENTITY.set({})
    recorder.emit('session_start', code_sha256=code_hashes,
                  identity_scope='existing cache keys only; code hashes are provenance, not new cache validation')
    outcome = 'returned'
    try:
        yield recorder
    except BaseException:
        outcome = 'raised'
        raise
    finally:
        recorder.emit('session_end', outcome=outcome, physical_calls_started=recorder.calls,
                      accounted_charges_seen=recorder.charges, skipped_out_of_scope=recorder.skipped,
                      complete=recorder.failures == 0 and recorder.skipped == 0 and recorder.charges == recorder.calls)
        _IDENTITY.reset(identity_token)
        _TELEMETRY.reset(token)
        try:
            recorder.handle.close()
        except Exception:
            recorder.failures += 1
        recorder.complete = recorder.failures == 0 and recorder.skipped == 0 and recorder.charges == recorder.calls


def telemetry_enabled():
    return _TELEMETRY.get() is not None


def validate_telemetry_search(seed, data, *, accounting_enabled=True):
    recorder = _TELEMETRY.get()
    if recorder is not None:
        if recorder.seed != seed:
            raise ValueError('telemetry seed differs from search configuration')
        if not accounting_enabled:
            raise ValueError('telemetry search requires enabled backtest accounting')
        if getattr(getattr(data, 'stage', None), 'name', None) not in {'train', 'walk_forward_train'}:
            raise ValueError('telemetry search requires a bounded training stage')


@contextmanager
def backtest_identity(**identity):
    """Nested attribution only; does not create or charge a call."""
    if not telemetry_enabled():
        yield
        return
    token = _IDENTITY.set({**_IDENTITY.get(), **identity})
    try:
        yield
    finally:
        _IDENTITY.reset(token)


def _telemetry_context(data):
    recorder, budget = _TELEMETRY.get(), current_budget()
    if recorder is None:
        return None
    if budget is None or budget.data is not data:
        recorder.skipped += 1
        return None
    stage = getattr(data, 'stage', None)
    if getattr(stage, 'name', None) not in {'train', 'walk_forward_train'}:
        recorder.skipped += 1
        return None
    return recorder, budget, {
        **_IDENTITY.get(), 'category': budget.category,
        'phase': 'preparation' if budget.preparing else 'search',
        'stage': {'name': stage.name, 'start': str(stage.start), 'end': str(stage.end)},
        'data_fingerprint': getattr(data, 'fingerprint', None),
        'accounting_fingerprint': getattr(data, 'audit', {}).get('accounting_fingerprint'),
    }


def record_cache_event(data, *, kind, status, key=None, elapsed_ns=None, entry_id=None):
    """Report the existing lookup identity without strengthening or changing the key."""
    context = _telemetry_context(data)
    if context is None:
        return
    recorder, _, fields = context
    recorder.emit('cache', **fields, cache_kind=kind, status=status, elapsed_ns=elapsed_ns, entry_id=entry_id,
                  cache_key_digest=hashlib.sha256(repr(key).encode()).hexdigest() if key is not None else None)


def record_scheduling_decision(data, decision):
    context = _telemetry_context(data)
    if context is not None:
        recorder, _, fields = context
        recorder.emit('completion_demand', **fields, decision=decision)


def record_candidate_evaluation(data, candidate_id, evaluation):
    context = _telemetry_context(data)
    if context is not None:
        recorder, _, fields = context
        recorder.emit('candidate_evaluation', **{**fields, 'candidate_id': candidate_id},
                      evaluation=evaluation)


def run_accounted_backtest(data, function, *args, call_identity=None, **kwargs):
    """One physical invocation, one original charge; all scenarios share that call."""
    context = _telemetry_context(data)
    try:
        charge_backtest(data)
    except BacktestBudgetExhausted:
        if context is not None:
            recorder, _, fields = context
            recorder.emit('budget_rejected', **fields, actual_call=False)
        raise
    if context is None:
        return function(*args, **kwargs)
    recorder, budget, fields = context
    recorder.calls += 1
    call_sequence = recorder.calls
    fields = {**fields, **(call_identity or {}), 'call_sequence': call_sequence,
              'budget_actual_calls': budget.used + budget.preparation_used}
    recorder.emit('call_start', **fields)
    started = perf_counter_ns()
    try:
        result = function(*args, **kwargs)
    except BaseException as exc:
        recorder.emit('call_end', **fields, elapsed_ns=perf_counter_ns() - started,
                      outcome='raised', error_type=type(exc).__name__)
        raise
    recorder.emit('call_end', **fields, elapsed_ns=perf_counter_ns() - started, outcome='returned')
    return result


def current_budget():
    return _CURRENT.get()


def charge_backtest(data):
    budget = current_budget()
    if budget is not None and budget.data is data:
        budget.charge()
        if _TELEMETRY.get() is not None and getattr(getattr(data, 'stage', None), 'name', None) in {'train', 'walk_forward_train'}:
            recorder, _, fields = _telemetry_context(data)
            recorder.charges += 1
            recorder.emit('budget_charge', **fields,
                          charge_sequence=recorder.charges, budget_actual_calls=budget.used + budget.preparation_used)


@contextmanager
def backtest_category(name, *, candidate_id=None, reference_id=None):
    """Attribute real calls without charging cache hits or predicted work."""
    budget = current_budget()
    previous = budget.category if budget is not None else None
    if budget is not None:
        budget.category = name
    try:
        identity = {k: v for k, v in {'candidate_id': candidate_id, 'reference_id': reference_id}.items() if v is not None}
        with backtest_identity(**identity):
            yield
    finally:
        if budget is not None:
            budget.category = previous


@contextmanager
def accounting_budget(data, limit, *, enabled=True, separate_preparation=False):
    token = _CURRENT.set(BacktestBudget(data, limit, separate_preparation=separate_preparation,
                                      preparation_limit=_PREPARATION_LIMIT.get(),
                                      total_limit=_TOTAL_LIMIT.get()) if enabled else None)
    try:
        yield current_budget()
    finally:
        budget = current_budget()
        if budget is not None and budget.raw_account_cache:
            budget.raw_account_cache['entries'].clear()
            budget.raw_account_cache['bytes'] = 0
        _CURRENT.reset(token)


@dataclass
class ResearchCycleBudget:
    """Reserve real calls for a bounded, complete child evidence cohort.

    Reservations are estimates, never charged work or successful exploration.
    Real calls retain their normal category and gain a second cycle attribution.
    """
    budget: BacktestBudget
    fraction: float
    random_floor: float = .2
    reservations: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)
    spent: int = 0
    calls_by_child: dict = field(default_factory=dict)
    active: bool = False
    release_reasons: list = field(default_factory=list)
    failures: dict = field(default_factory=dict)

    @property
    def cap(self):
        return int((self.budget.limit or 0) * self.fraction)

    @property
    def held(self):
        return sum(max(0, n - self.calls_by_child.get(k, 0)) for k, n in self.reservations.items())

    @property
    def debt(self):
        return max(0, self.cap - self.spent - self.held) if self.active else 0

    def due(self):
        # Reserve a minimum share for independent immigrants as work proceeds.
        random = self.budget.calls_by_category.get('random_exploration', 0)
        return self.active and self.spent + self.held < self.cap and random >= self.random_floor * self.budget.used

    def reserve(self, child, calls):
        if child in self.reservations or child in self.outcomes or calls < 1:
            return False
        if self.spent + self.held + calls > self.cap or not self.budget.can_afford(self.held + calls):
            return False
        self.reservations[child] = calls
        return True

    def can_spend_unreserved(self, calls):
        return self.budget.can_afford(calls + self.held)

    def finish(self, child, status):
        if child in self.reservations:
            self.outcomes[child] = {'status': status, 'reserved_calls': self.reservations.pop(child),
                                    'actual_calls': self.calls_by_child.get(child, 0)}

    def report(self):
        return {'fraction': self.fraction, 'call_cap': self.cap, 'actual_calls': self.spent,
                'scope': 'search_calls', 'preparation_included': False, 'failures': dict(self.failures),
                'held_calls': self.held, 'completed': dict(self.outcomes),
                'pending': dict(self.reservations), 'random_floor': self.random_floor,
                'release_reasons': list(self.release_reasons), 'research_credit_is_certification': False}


@contextmanager
def research_cycle(cycle, child):
    """Count search calls only; preparation retains its separate global budget."""
    before = cycle.budget.used if cycle is not None and child in cycle.reservations else None
    original_error = None
    try:
        yield
    except BaseException as exc:
        original_error = exc
        raise
    finally:
        if before is not None:
            used = cycle.budget.used - before
            cycle.calls_by_child[child] = cycle.calls_by_child.get(child, 0) + used
            cycle.spent += used
            if cycle.calls_by_child[child] > cycle.reservations[child]:
                failure = {'candidate_id': child, 'scope': 'search_calls',
                           'reserved_calls': cycle.reservations[child],
                           'actual_calls': cycle.calls_by_child[child],
                           'original_error_type': type(original_error).__name__ if original_error else None}
                cycle.failures[child] = failure
                context = _telemetry_context(cycle.budget.data)
                if context is not None:
                    recorder, _, fields = context
                    recorder.emit('research_cycle_failure', **fields, failure=failure)
                if not isinstance(original_error, (KeyboardInterrupt, SystemExit)):
                    raise ResearchCycleReservationExceeded(failure) from original_error
