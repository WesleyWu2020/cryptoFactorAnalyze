"""Deterministic, bounded genetic search for causal expression trees."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Iterable, Sequence

import numpy as np

from factor_common.labels import make_labels

from .daily_intraday.evaluator import evaluate_tree
from .daily_intraday.expression import Node, canonical_tree, expression_dimension, expression_hash, node_count, validate_tree
from .daily_intraday.features import TERMINAL_FIELDS, FEATURE_FAMILIES, expression_families, search_terminals as _all_search_terminals, ALL_PATH_FIELDS as PATH_FIELDS, ALL_EXTERNAL_FIELDS as EXTERNAL_FIELDS
from .fitness import score_training
from .daily_intraday.operators import MIN_OPERATOR_WINDOW, OPERATOR_ARITY, WINDOW_OPERATORS, search_operators
from .daily_intraday.expression import TERMINAL_DIMENSIONS, required_fields


@dataclass(frozen=True)
class Candidate:
    tree: Node
    expression_id: str
    score: tuple[Any, ...]
    eligible: bool = True
    reasons: tuple[str, ...] = ()
    direction: int | None = None


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[Candidate, ...]
    generation_log: tuple[dict[str, Any], ...]
    evaluations: int
    values_by_id: dict[str, Any] = field(default_factory=dict)
    fitness_diagnostics: dict[str, Any] = field(default_factory=dict)
    research_diagnostics: dict[str, Any] = field(default_factory=dict)
    pending_candidates: tuple[Candidate, ...] = ()
    #: Search-attempt events (proposals, cache hits, failures, retries).
    #: Distinct from ``search_budget`` physical backtest charges.
    attempt_events: tuple[dict[str, Any], ...] = ()


class SearchFormationError(RuntimeError):
    """Raised when the structural population cannot be formed in its budget."""


class CandidateInvalidError(ValueError):
    """Raised when one candidate is invalid but search may try another."""


def _value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def search_terminals(config):
    fields = _all_search_terminals(config)
    space = _value(config, "search_space", "mixed")
    fields = fields - PATH_FIELDS if space == "daily" else fields & PATH_FIELDS if space == "intraday" else fields
    whitelist = _value(config, "terminal_whitelist", None)
    return fields if whitelist is None else fields & frozenset(whitelist)


def _template_branch(tree):
    if tree.op == "rank" and len(tree.children) == 1:
        tree = tree.children[0]
    if tree.op in {"rolling_mean", "rolling_median", "rolling_std",
                   "rolling_mean_available", "rolling_median_available", "rolling_std_available"}:
        if len(tree.children) != 1:
            return False
        tree = tree.children[0]
    return not tree.children and (tree.field or tree.op) in TERMINAL_FIELDS


def _economic_groups():
    # Predeclared daily/intraday counterparts; mixed-arm pairs must have a
    # shared mechanism, rather than combining unrelated units or families.
    counterparts = {"price": "intraday_path", "volatility": "intraday_volatility",
                    "activity": "intraday_activity", "buy_flow": "intraday_flow"}
    return tuple(FEATURE_FAMILIES[name] | FEATURE_FAMILIES[other]
                 for name, other in counterparts.items())


def terminal_fields(tree):
    """Economic terminal names, distinct from their raw panel dependencies."""
    return frozenset().union(*(terminal_fields(c) for c in tree.children)) if tree.children else frozenset({tree.field or tree.op})


CONTEXT_PAIRS = (
    ("large_volume_flow_5m_daily_v3", "path_efficiency_5m_daily_v3"),
    ("close_vwap_gap_5m_daily_v3", "volume_concentration_5m_daily_v3"),
)

# Training-independent hypotheses: return persistence conditioned on path
# coherence, and volume/return coupling conditioned on concentrated activity.
LOCAL_CONTEXT_PAIRS = (
    ("return_autocorr_5m_daily_v3", "path_efficiency_5m_daily_v3"),
    ("volume_return_corr_5m_daily_v3", "volume_concentration_5m_daily_v3"),
)


# Predeclared external-signal x legacy-state conditional hypotheses
# (S2.2). Only used when external_state_templates is enabled, so historical
# configurations keep their exact pair set and fingerprint.
EXTERNAL_STATE_PAIRS = (
    ("spot_taker_quote_ratio_1d", "return_1d"),
    ("count_lsr_mean_1d", "volume_relative_20"),
    ("funding_spread_1d", "range_relative"),
    ("bybit_oi_chg_1d", "return_1d"),
    ("premium_mean_1d", "range_relative"),
    ("spot_perp_basis_1d", "return_1d"),
    ("taker_lsr_mean_1d", "volume_relative_20"),
    ("bybit_funding_mean_1d", "range_relative"),
)


def configured_context_pairs(config):
    pairs = CONTEXT_PAIRS + (LOCAL_CONTEXT_PAIRS if _value(config, "mechanism_local_variation", False) else ())
    if _value(config, "external_state_templates", False):
        pairs += EXTERNAL_STATE_PAIRS
    return pairs

# Predeclared time interactions, not pairs selected from backtest winners.
TEMPORAL_PAIRS = (("return_1d", "volume_relative_20"), *CONTEXT_PAIRS)


def temporal_roles(tree):
    node = tree.children[0] if tree.op == "rank" and len(tree.children) == 1 else tree
    if node.op != "rolling_corr" or len(node.children) != 2 or any(c.children for c in node.children):
        return None
    pair = tuple(c.field or c.op for c in node.children)
    return node.children if any(set(pair) == set(p) for p in TEMPORAL_PAIRS) else None


def temporal_templates(config):
    if not config.legal_variation:
        return ()
    allowed = search_terminals(config)
    return tuple(Node("rolling_corr", (Node(a), Node(b)), window=w)
                 for a, b in TEMPORAL_PAIRS if {a, b} <= allowed
                 for w in config.windows if w >= MIN_OPERATOR_WINDOW.get("rolling_corr", 2))


def context_roles(tree):
    if tree.op != "multiply" or len(tree.children) != 2:
        return None
    parts = {c.op: c for c in tree.children}
    if set(parts) != {"centered_rank", "context_rank"}:
        return None
    signal, context = parts["centered_rank"].children[0], parts["context_rank"].children[0]
    if not _template_branch(signal) or not _template_branch(context):
        return None
    pair = (next(iter(terminal_fields(signal))), next(iter(terminal_fields(context))))
    return (signal, context) if pair in CONTEXT_PAIRS + LOCAL_CONTEXT_PAIRS else None


def _grow_context(parent, rng, config):
    roles = context_roles(parent)
    if roles:
        signal = roles[0]
    else:
        signal = parent.children[0] if parent.op == "rank" else parent
    if not _template_branch(signal):
        return parent
    name = next(iter(terminal_fields(signal)))
    peers = [c for s, c in configured_context_pairs(config) if s == name and c in search_terminals(config)]
    if not peers:
        return parent
    context = Node(str(rng.choice(peers)))
    context = Node("rolling_mean_available", (context,), window=int(rng.choice(config.windows)))
    return Node("multiply", (Node("centered_rank", (signal,)), Node("context_rank", (context,))))


def context_templates(config):
    """A finite, predeclared context budget; no outcome-selected pairings."""
    if not config.mechanism_context_templates:
        return ()
    allowed = search_terminals(config)
    return tuple(Node("multiply", (
        Node("centered_rank", (Node("rolling_mean_available", (Node(signal),), window=w),)),
        Node("context_rank", (Node("rolling_mean_available", (Node(context),), window=v),))))
        for signal, context in configured_context_pairs(config) if {signal, context} <= allowed
        for w in config.windows for v in config.windows)


def fresh_mechanism_templates(config, known, rng, limit):
    """Use the existing proposal slots across predeclared mechanism families."""
    from .research import exploration_niche
    buckets = {}
    for tree in (*context_templates(config), *temporal_templates(config)):
        identifier = expression_hash(tree)
        if identifier in known:
            continue
        try:
            _semantic_valid(tree, config)
        except ValueError:
            continue
        mechanism = exploration_niche(Candidate(tree, identifier, (0., 0., -node_count(tree))), {})[0]
        buckets.setdefault(mechanism, []).append(tree)
    for trees in buckets.values():
        rng.shuffle(trees)
    selected = []
    while buckets and len(selected) < limit:
        for key in sorted(tuple(buckets)):
            selected.append(buckets[key].pop())
            if not buckets[key]:
                del buckets[key]
            if len(selected) >= limit:
                break
    return selected


def symmetric_roles(tree):
    if tree.op != 'multiply' or len(tree.children) != 2 or any(c.op != 'centered_rank' for c in tree.children):
        return None
    branches = tuple(c.children[0] for c in tree.children)
    fields = terminal_fields(tree)
    return branches if all(_template_branch(c) for c in branches) and len(fields) == 2 and any(
        fields <= group for group in _economic_groups()) else None


def pair_discovery_templates(config):
    """Outcome-independent raw pairs, balanced over existing economic groups.

    This finite discovery queue is separate from parents and oracle controls.
    Rolling variants remain in the ordinary grammar and local-edit channels.
    """
    from itertools import combinations
    rng = np.random.default_rng([config.seed, 20261029])
    fields = search_terminals(config)
    buckets, seen = [], set()
    for group in _economic_groups():
        bucket = []
        for a, b in combinations(sorted(group & fields), 2):
            tree = canonical_tree(Node("multiply", tuple(Node("centered_rank", (Node(f),)) for f in (a, b))))
            try:
                _semantic_valid(tree, config)
            except ValueError:
                continue
            identifier = expression_hash(tree)
            if identifier not in seen:
                seen.add(identifier)
                bucket.append(tree)
        rng.shuffle(bucket)
        if bucket:
            buckets.append(bucket)
    rng.shuffle(buckets)
    result = []
    while any(buckets):
        for bucket in buckets:
            if bucket:
                result.append(bucket.pop())
    return tuple(result)


def matched_template_plan(config, fixed_ids):
    """A shared, seeded prior of canonical formulas fixed before training feedback."""
    base_calls = 2 + int(config.cross_regime_elites or config.temporal_state_selection
                         or config.exploration_incremental_pareto) + int(config.required_execution_interval is not None)
    cap = int(config.search_backtest_budget * config.pair_discovery_budget_fraction)
    pair_slots = min(config.population - 1, cap // base_calls)
    immigrant_slots = min(config.population - 1, max(1, int(np.ceil(config.population * config.exploration_fraction))))
    mechanism_slots = min(immigrant_slots, config.population - pair_slots)
    rng = np.random.default_rng([config.seed, 20261114])
    pairs = [tree for tree in pair_discovery_templates(config) if expression_hash(tree) not in fixed_ids]
    rng.shuffle(pairs)
    proposals = [("pair_discovery", tree) for tree in pairs[:pair_slots]]
    known = set(fixed_ids) | {expression_hash(tree) for _, tree in proposals}
    for tree in fresh_mechanism_templates(config, known, rng, mechanism_slots):
        tree = canonical_tree(tree)
        identifier = expression_hash(tree)
        if identifier not in known:
            known.add(identifier)
            proposals.append(("mechanism_template", tree))
    return tuple(proposals)


def _external_context_roles(tree):
    """External x legacy-state ``multiply(centered_rank, context_rank)`` roles."""
    if tree.op != "multiply" or len(tree.children) != 2:
        return None
    parts = {child.op: child for child in tree.children}
    if set(parts) != {"centered_rank", "context_rank"}:
        return None
    signal = parts["centered_rank"].children[0]
    context = parts["context_rank"].children[0]
    if not _template_branch(signal) or not _template_branch(context):
        return None
    pair = (next(iter(terminal_fields(signal))), next(iter(terminal_fields(context))))
    return (signal, context) if pair in EXTERNAL_STATE_PAIRS else None


def _external_state_skeleton(tree):
    """Recognise the predeclared external x legacy-state template skeletons."""
    def unwrap_rank(node):
        return node.children[0] if node.op == "rank" and len(node.children) == 1 else node

    def rolling_leaf(node):
        if (node.op in {"rolling_mean", "rolling_median", "rolling_std",
                        "rolling_mean_available", "rolling_median_available",
                        "rolling_std_available"} and len(node.children) == 1):
            inner = node.children[0]
            return (inner.field or inner.op) if not inner.children else None
        if not node.children:
            return node.field or node.op
        return None

    node = unwrap_rank(tree)
    if node.op in {"subtract", "add"} and len(node.children) == 2:
        left, right = node.children
        if (left.op == "rank" and right.op == "rank"
                and len(left.children) == 1 and len(right.children) == 1):
            pair = (rolling_leaf(left.children[0]), rolling_leaf(right.children[0]))
            if node.op == "add":
                pair = tuple(sorted(pair))
                if pair in {tuple(sorted(item)) for item in EXTERNAL_STATE_PAIRS}:
                    return True
            elif pair in EXTERNAL_STATE_PAIRS:
                return True
    if node.op == "xs_beta_neutral" and len(node.children) == 2:
        pair = (rolling_leaf(node.children[0]), rolling_leaf(node.children[1]))
        if pair in EXTERNAL_STATE_PAIRS:
            return True
    if node.op == "xs_demean" and len(node.children) == 1:
        name = rolling_leaf(node.children[0])
        if any(name in pair for pair in EXTERNAL_STATE_PAIRS):
            return True
    return False


def _template_valid(tree, *, terminal_families=False, mechanism=False, interactions=False,
                    external_state=False):
    if interactions and temporal_roles(tree):
        return True
    if (mechanism or external_state) and (
            context_roles(tree) or (external_state and _external_context_roles(tree))):
        return True
    if external_state and _external_state_skeleton(tree):
        return True
    if tree.op in {"add", "subtract"} and len(tree.children) == 2:
        # Comparable ranks, and one economic family: no arbitrary nesting.
        fields = terminal_fields(tree) if terminal_families else required_fields(tree)
        return all(c.op == "rank" and _template_branch(c) for c in tree.children) and any(
            fields <= group for group in _economic_groups())
    return _template_branch(tree)


def _economic_bank(config):
    from .economic_bank import economic_bank
    return economic_bank(tuple(sorted(search_terminals(config))), tuple(config.windows))


def _template_tree(rng, config, family=None):
    if _value(config, "economic_templates", False) and family is None and rng.random() < .45:
        bank = tuple(_economic_bank(config))
        if bank:
            return bank[int(rng.integers(len(bank)))]
    if _value(config, "legal_variation", False) and rng.random() < .2:
        interactions = [t for t in temporal_templates(config)
                        if not family or terminal_fields(t) & FEATURE_FAMILIES[family]]
        if interactions:
            return interactions[int(rng.integers(len(interactions)))]
    fields = search_terminals(config)
    if family:
        fields &= FEATURE_FAMILIES[family]
    field = _preferred_choice(fields, PATH_FIELDS, rng, config)
    def branch(name):
        leaf = Node(name)
        if rng.random() < .75:
            ops = [op for op in ("rolling_mean", "rolling_median", "rolling_std",
                                "rolling_mean_available", "rolling_median_available", "rolling_std_available")
                   if op in search_operators(config)]
            op = str(rng.choice(ops))
            windows = [w for w in config.windows if w >= MIN_OPERATOR_WINDOW.get(op, 1)]
            leaf = Node(op, (leaf,), window=int(rng.choice(windows)))
        return leaf
    first = branch(field)
    if _value(config, "external_state_templates", False) and family is None and rng.random() < .35:
        pairs = [pair for pair in EXTERNAL_STATE_PAIRS if set(pair) <= fields]
        if pairs:
            signal_name, state_name = pairs[int(rng.integers(len(pairs)))]
            return Node("multiply", (
                Node("centered_rank", (branch(signal_name),)),
                Node("context_rank", (branch(state_name),)),
            ))
    if _value(config, "symmetric_interaction_templates", False) and rng.random() < .15:
        peers = sorted({p for group in _economic_groups() if field in group for p in group & fields if p != field})
        if peers:
            return Node('multiply', (Node('centered_rank', (first,)),
                Node('centered_rank', (branch(str(rng.choice(peers))),))))
    if _value(config, "mechanism_context_templates", False) and rng.random() < .25:
        contextual = _grow_context(first, rng, config)
        if contextual != first:
            return contextual
    peers = sorted({p for f in _economic_groups() if field in f for p in f & fields if p != field})
    if peers and rng.random() < .25:
        return Node(str(rng.choice(("add", "subtract"))),
                    (Node("rank", (first,)), Node("rank", (branch(str(rng.choice(peers))),))))
    return Node("rank", (first,)) if rng.random() < .5 else first


def _score(candidate: Candidate | Sequence[Any]) -> tuple[Any, ...]:
    values = candidate.score if isinstance(candidate, Candidate) else candidate
    return tuple(values)


def _validate_objective_vectors(candidates: Sequence[Candidate], context: str) -> int:
    """Require a nonempty, shared objective width at algorithm boundaries."""
    if not candidates:
        return 0
    width = len(_score(candidates[0]))
    if width == 0:
        raise ValueError(f"{context} objective vector length must be positive")
    for candidate in candidates[1:]:
        candidate_width = len(_score(candidate))
        if candidate_width != width:
            raise ValueError(
                f"{context} objective vector length mismatch: expected {width}, "
                f"got {candidate_width} for {candidate.expression_id}"
            )
    return width


def _objective_value(value: Any) -> float:
    """Map an objective to a comparison value without mutating the score."""
    if value is None:
        return float("-inf")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float("-inf")
    return numeric if np.isfinite(numeric) else float("-inf")


def _dominates(left: Sequence[float], right: Sequence[float]) -> bool:
    left_values = tuple(_objective_value(value) for value in left)
    right_values = tuple(_objective_value(value) for value in right)
    return all(a >= b for a, b in zip(left_values, right_values)) and any(a > b for a, b in zip(left_values, right_values))


def nondominated_sort(candidates: Iterable[Candidate]) -> tuple[tuple[Candidate, ...], ...]:
    """Return Pareto fronts for maximization objectives in deterministic order."""
    items = sorted(tuple(candidates), key=lambda item: (item.expression_id, node_count(item.tree)))
    _validate_objective_vectors(items, "nondominated sort")
    dominates: dict[int, list[int]] = {i: [] for i in range(len(items))}
    dominated_by = [0] * len(items)
    for i, left in enumerate(items):
        for j, right in enumerate(items):
            if i == j:
                continue
            if _dominates(_score(left), _score(right)):
                dominates[i].append(j)
            elif _dominates(_score(right), _score(left)):
                dominated_by[i] += 1
    current = [i for i, count in enumerate(dominated_by) if count == 0]
    fronts: list[tuple[Candidate, ...]] = []
    while current:
        front = tuple(sorted(
            (items[i] for i in current),
            key=lambda item: (node_count(item.tree), item.expression_id),
        ))
        fronts.append(front)
        next_front: list[int] = []
        for index in current:
            for child in dominates[index]:
                dominated_by[child] -= 1
                if dominated_by[child] == 0:
                    next_front.append(child)
        current = sorted(set(next_front), key=lambda i: items[i].expression_id)
    return tuple(fronts)


def crowding_distance(front: Sequence[Candidate]) -> dict[str, float]:
    """Calculate NSGA-II crowding distance for one front."""
    _validate_objective_vectors(tuple(front), "crowding distance")
    result = {candidate.expression_id: 0.0 for candidate in front}
    if len(front) <= 2:
        return {candidate.expression_id: float("inf") for candidate in front}
    width = len(_score(front[0]))
    for objective in range(width):
        ordered = sorted(front, key=lambda item: (_objective_value(_score(item)[objective]), item.expression_id))
        low = _objective_value(_score(ordered[0])[objective])
        high = _objective_value(_score(ordered[-1])[objective])
        result[ordered[0].expression_id] = float("inf")
        result[ordered[-1].expression_id] = float("inf")
        if high == low:
            continue
        for index in range(1, len(ordered) - 1):
            if result[ordered[index].expression_id] == float("inf"):
                continue
            previous = _objective_value(_score(ordered[index - 1])[objective])
            following = _objective_value(_score(ordered[index + 1])[objective])
            if not all(np.isfinite(value) for value in (previous, following, low, high)):
                continue
            contribution = (following - previous) / (high - low)
            if np.isfinite(contribution):
                result[ordered[index].expression_id] += contribution
    return result


def select_population(candidates: Iterable[Candidate], limit: int) -> tuple[Candidate, ...]:
    """Select at most ``limit`` candidates by fronts, crowding, complexity, hash."""
    if limit <= 0:
        return ()
    unique: dict[str, Candidate] = {}
    for candidate in candidates:
        unique.setdefault(candidate.expression_id, candidate)
    chosen: list[Candidate] = []
    for front in nondominated_sort(unique.values()):
        if len(chosen) + len(front) <= limit:
            chosen.extend(front)
            continue
        distances = crowding_distance(front)
        remaining = limit - len(chosen)
        chosen.extend(sorted(
            front,
            key=lambda item: (-distances[item.expression_id], node_count(item.tree), item.expression_id),
        )[:remaining])
        break
    return tuple(chosen)


def _exploratory_key(candidate: Candidate) -> tuple[Any, ...]:
    """Order exploratory candidates reproducibly, including incomplete scores."""
    objective_key = tuple(
        (value is None, -_objective_value(value)) for value in candidate.score
    )
    return (objective_key, node_count(candidate.tree), candidate.expression_id, candidate.reasons)


def select_exploratory(candidates: Iterable[Candidate], limit: int) -> tuple[Candidate, ...]:
    unique = {candidate.expression_id: candidate for candidate in candidates}
    return tuple(sorted(unique.values(), key=_exploratory_key)[:max(0, limit)])


def parent_tournament_winner(contenders, diagnostics, enabled, legacy):
    """Rerank distinct eligible draws by equally weighted training-quarter midranks."""
    if not enabled or not legacy.eligible:
        return legacy
    eligible = {c.expression_id: c for c in contenders if c.eligible}
    if len(eligible) < 2:
        return legacy
    rows = [
        {q: score for q, score in diagnostics.get(identifier, {}).get("parent_quarter_sharpes", {}).items()
         if score is not None and np.isfinite(score)}
        for identifier in eligible
    ]
    quarters = sorted(set.intersection(*(set(row) for row in rows)))
    if len(quarters) < 3:
        return legacy
    scores = np.array([[row[q] for q in quarters] for row in rows])
    relative = (scores[:, None, :] > scores[None, :, :]).sum(axis=(1, 2))
    relative = relative * 2 + (scores[:, None, :] == scores[None, :, :]).sum(axis=(1, 2))
    winners = np.flatnonzero(relative == relative.max())
    return tuple(eligible.values())[winners[0]] if len(winners) == 1 else legacy


def _tournament(pool: Sequence[Candidate], rng: np.random.Generator, config: Any,
                parent_diagnostics=None) -> Candidate:
    """Pick a parent by nondominated rank, crowding, complexity, and hash."""
    if _value(config, "fitness_mode") == "all_costs_sharpe":
        contenders = [pool[int(i)] for i in rng.integers(0, len(pool), size=max(2, config.tournament_size))]
        legacy = min(contenders, key=_cost_key)
        if parent_diagnostics is not None:
            return parent_tournament_winner(contenders, parent_diagnostics,
                                            _value(config, "parent_block_rank", False), legacy)
        return legacy
    fronts = nondominated_sort(pool)
    ranks = {candidate.expression_id: rank for rank, front in enumerate(fronts) for candidate in front}
    distances = {
        expression_id: distance
        for front in fronts
        for expression_id, distance in crowding_distance(front).items()
    }
    size = max(2, int(_value(config, "tournament_size", 2)))
    indices = rng.integers(0, len(pool), size=size)
    contenders = [pool[int(index)] for index in indices]
    return min(
        contenders,
        key=lambda candidate: (
            ranks[candidate.expression_id],
            -distances[candidate.expression_id],
            node_count(candidate.tree),
            candidate.expression_id,
        ),
    )


def _cost_key(candidate):
    return (not candidate.eligible, -_objective_value(candidate.score[0]),
            -_objective_value(candidate.score[1]), node_count(candidate.tree), candidate.expression_id)


def _paths(node: Node, prefix: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    result = [prefix]
    for index, child in enumerate(node.children):
        result.extend(_paths(child, prefix + (index,)))
    return result


def _at_path(node: Node, path: tuple[int, ...]) -> Node:
    for index in path:
        node = node.children[index]
    return node


def _replace(node: Node, path: tuple[int, ...], replacement: Node) -> Node:
    if not path:
        return replacement
    index = path[0]
    children = list(node.children)
    children[index] = _replace(children[index], path[1:], replacement)
    return Node(node.op, tuple(children), node.field, node.window)


def _preferred_choice(options, intraday_options, rng, config):
    """Bias proposal sampling only; zero keeps the historical uniform draw."""
    options = sorted(options)
    probability = _value(config, "intraday_sampling_probability", 0.0)
    if probability > 0:
        minute = sorted(set(options) & set(intraday_options))
        daily = sorted(set(options) - set(intraday_options))
        if minute and daily:
            options = minute if rng.random() < probability else daily
    return str(rng.choice(options))


def _choose_family(families, rng, config):
    available = [name for name, fields in families.items() if fields]
    minute = [name for name in available if families[name] & PATH_FIELDS]
    return _preferred_choice(available, minute, rng, config)


def _random_tree_raw(rng: np.random.Generator, config: Any, depth: int = 0, family=None) -> Node:
    if family is None and _value(config, "family_diversity", False):
        family = _choose_family({name: fields & search_terminals(config)
                                 for name, fields in FEATURE_FAMILIES.items()}, rng, config)
    terminals = sorted((FEATURE_FAMILIES[family] if family else TERMINAL_FIELDS) & search_terminals(config))
    max_depth = int(_value(config, "max_depth", 4))
    if depth >= max_depth or (depth > 0 and rng.random() < 0.35):
        return Node(_preferred_choice(terminals, PATH_FIELDS, rng, config))
    operators = sorted(search_operators(config))
    op = str(rng.choice(operators))
    children = tuple(_random_tree_raw(rng, config, depth + 1, family) for _ in range(OPERATOR_ARITY[op]))
    window = None
    if op in WINDOW_OPERATORS:
        values = tuple(_value(config, "windows", (3, 5, 10, 20, 40, 60)))
        if op in {"lag", "delta"}:
            values = tuple(_value(config, "lags", values))
        minimum = MIN_OPERATOR_WINDOW.get(op)
        if minimum is not None:
            values = tuple(value for value in values if value >= minimum)
        if not values:
            return Node(_preferred_choice(terminals, PATH_FIELDS, rng, config))
        window = int(rng.choice(values))
    return Node(op, children, window=window)


def _semantic_valid(tree, config, *, enforce_required=True):
    validate_tree(tree, config)
    registered_study = (_value(config, "economic_templates", False)
                        and canonical_tree(tree) in _economic_bank(config))
    if _value(config, 'fixed_baseline_bank', 'standard') == 'pressure_response_v1':
        from .pressure_response import research_bank
        registered_study = expression_hash(tree) in {expression_hash(t) for t in research_bank().values()}
        if not registered_study:
            raise ValueError('candidate is outside the frozen pressure-response bank')
    roles = context_roles(tree)
    if roles is None and _value(config, "external_state_templates", False):
        roles = _external_context_roles(tree)
    if roles and tuple(next(iter(terminal_fields(r))) for r in roles) not in configured_context_pairs(config):
        raise ValueError("candidate uses disabled mechanism context")
    checked_tree = tree
    if _value(config, "symmetric_interaction_templates", False) and tree.op == 'centered_rank':
        checked_tree = Node('rank', tree.children)
    if (_value(config, "constrained_templates", False)
            and not registered_study
            and not (_value(config, "symmetric_interaction_templates", False) and symmetric_roles(tree))
            and not _template_valid(
            checked_tree, terminal_families=_value(config, "baseline_guided_search", False),
            mechanism=bool(_value(config, "mechanism_context_templates", False)
                           or _value(config, "external_state_templates", False)),
            interactions=_value(config, "legal_variation", False),
            external_state=bool(_value(config, "external_state_templates", False)))):
        raise ValueError("candidate exceeds constrained economic templates")
    allowed_ops = search_operators(config)
    if any(_at_path(tree, path).op in OPERATOR_ARITY and _at_path(tree, path).op not in allowed_ops
           for path in _paths(tree)):
        raise ValueError("candidate uses disabled available-observation operators")
    leaves = {(node.field or node.op) for path in _paths(tree)
              if not (node := _at_path(tree, path)).children}
    if not leaves <= search_terminals(config):
        raise ValueError("candidate uses disabled search terminals")
    if enforce_required and _value(config, "require_intraday_feature", False) and not (leaves & PATH_FIELDS):
        raise ValueError("candidate requires at least one five-minute daily feature")
    if enforce_required and _value(config, "require_external_feature", False) and not (leaves & EXTERNAL_FIELDS):
        raise ValueError("candidate requires at least one external daily feature")
    if _value(config, "semantic_generation", False):
        for path in _paths(tree):
            if expression_dimension(_at_path(tree, path)) == "mixed":
                raise ValueError("semantic generation excludes mixed dimensions")


def _random_tree(rng: np.random.Generator, config: Any, depth: int = 0, family=None,
                 required_dimension=None) -> Node:
    if _value(config, "constrained_templates", False):
        for _ in range(24):
            tree = _template_tree(rng, config, family)
            try:
                _semantic_valid(tree, config, enforce_required=required_dimension is None)
                if required_dimension is None or expression_dimension(tree) == required_dimension:
                    return tree
            except ValueError:
                pass
        fields = sorted(name for name in search_terminals(config)
                        if required_dimension is None or TERMINAL_DIMENSIONS[name] == required_dimension)
        if _value(config, "require_external_feature", False) and required_dimension is None:
            fields = [name for name in fields if name in EXTERNAL_FIELDS] or fields
        if not fields:
            raise ValueError("no constrained template for requested dimension")
        return Node(str(rng.choice(fields)))
    if not _value(config, "semantic_generation", False) and required_dimension is None:
        return _random_tree_raw(rng, config, depth, family)
    if family is None and _value(config, "family_diversity", False):
        families = {name: fields & search_terminals(config) for name, fields in FEATURE_FAMILIES.items()}
        if _value(config, "require_intraday_feature", False) and required_dimension is None:
            families = {name: fields for name, fields in families.items() if fields & PATH_FIELDS}
        if _value(config, "require_external_feature", False) and required_dimension is None:
            families = {name: fields for name, fields in families.items() if fields & EXTERNAL_FIELDS}
        family = _choose_family(families, rng, config)
    desired = required_dimension
    if desired is None and rng.random() < _value(config, "dimensionless_probability", 0.75):
        desired = "ratio"
    # Bounded rejection happens before costly factor evaluation. The existing
    # dimension algebra is authoritative; no second unit system is introduced.
    for _ in range(24):
        tree = _random_tree_raw(rng, config, depth, family)
        try:
            _semantic_valid(tree, config, enforce_required=required_dimension is None)
            if desired is None or expression_dimension(tree) == desired:
                return tree
        except ValueError:
            pass
    terminals = sorted((FEATURE_FAMILIES[family] if family else TERMINAL_FIELDS) & search_terminals(config))
    if _value(config, "require_intraday_feature", False) and required_dimension is None:
        terminals = sorted(set(terminals) & PATH_FIELDS)
    if _value(config, "require_external_feature", False) and required_dimension is None:
        terminals = sorted(set(terminals) & EXTERNAL_FIELDS)
    matches = [name for name in terminals if desired is None or TERMINAL_DIMENSIONS[name] == desired]
    if not matches:
        matches = sorted(name for name in search_terminals(config) if TERMINAL_DIMENSIONS[name] == desired
                         and (not _value(config, "require_intraday_feature", False)
                              or required_dimension is not None or name in PATH_FIELDS)
                         and (not _value(config, "require_external_feature", False)
                              or required_dimension is not None or name in EXTERNAL_FIELDS))
    if not matches:
        raise ValueError(f"no terminal fallback for dimension {desired}")
    return Node(_preferred_choice(matches, PATH_FIELDS, rng, config))


def adaptive_search_config(config, stagnant_generations):
    """Favor local edits after checked, novel elites stop arriving."""
    if not config.adaptive_variation or stagnant_generations < config.stagnation_patience:
        return config
    mutation = 0.5
    # Keep the random-immigrant budget fixed; additional search should not
    # multiply structural trials against the same training period.
    return replace(config, mutation_probability=mutation, copy_probability=0.0,
                   crossover_probability=1.0 - mutation,
                   mutation_weights=(0.25, 0.30, 0.25, 0.20))


def _structured_mutation(parent, kind, rng, config):
    """One local edit, with bounded validation and unchanged-parent fallback."""
    paths = _paths(parent)
    for _ in range(24):
        path = paths[int(rng.integers(len(paths)))]
        node = _at_path(parent, path)
        if kind == "window":
            if node.window is None:
                continue
            windows = config.lags if node.op in {"lag", "delta"} else config.windows
            options = sorted(set(w for w in windows if w != node.window and w >= MIN_OPERATOR_WINDOW.get(node.op, 1)))
            # Adjacent configured values: local search rather than a new subtree.
            lower = [w for w in options if w < node.window]
            upper = [w for w in options if w > node.window]
            options = lower[-1:] + upper[:1]
            if not options:
                continue
            replacement = replace(node, window=int(rng.choice(options)))
        elif kind == "field":
            if node.children:
                continue
            source = node.field or node.op
            options = sorted({name for fields in FEATURE_FAMILIES.values() if source in fields
                              for name in fields if name != source
                              and name in search_terminals(config)
                              and TERMINAL_DIMENSIONS[name] == TERMINAL_DIMENSIONS[source]})
            if not options:
                continue
            replacement = Node(_preferred_choice(options, PATH_FIELDS, rng, config))
        elif kind == "prune":
            # Removal proposes a simpler hypothesis, not an assertion that an
            # arbitrary unary operator is mathematically redundant.
            if len(node.children) != 1 or expression_dimension(node) != expression_dimension(node.children[0]):
                continue
            replacement = node.children[0]
        elif kind == "subtree":
            if config.mechanism_context_templates:
                tree = _grow_context(parent, rng, config)
                try:
                    _semantic_valid(tree, config)
                except ValueError:
                    continue
                return tree
            try:
                replacement = _random_tree(rng, config, required_dimension=expression_dimension(node))
            except ValueError:
                continue
        else:
            raise ValueError(f"unknown mutation kind: {kind}")
        tree = _replace(parent, path, replacement)
        try:
            _semantic_valid(tree, config)
        except ValueError:
            continue
        if expression_hash(tree) != expression_hash(parent):
            return tree
    return parent


def _select_cost_population(candidates, size, config):
    ordered = sorted(candidates, key=_cost_key)
    if not _value(config, "family_diversity", False):
        return ordered[:size]
    buckets = {}
    for candidate in ordered:
        families = expression_families(candidate.tree)
        bucket = next(iter(families)) if len(families) == 1 else "mixed"
        buckets.setdefault(bucket, []).append(candidate)
    selected = []
    # Reserve exploration across available families; eligibility remains a
    # hard requirement when candidates leave search for validation.
    while len(selected) < size and buckets:
        for bucket in sorted(tuple(buckets)):
            selected.append(buckets[bucket].pop(0))
            if not buckets[bucket]:
                del buckets[bucket]
            if len(selected) == size:
                break
    return selected


def legal_edits(parent, config):
    """Enumerate only bounded, legal, different edits of this parent.

    No candidate accounts or labels are inspected. Historical mutation behavior
    remains available when legal_variation is disabled.
    """
    options = {name: {} for name in ("window", "field", "prune", "ordinary_subtree",
                                    "context_add", "context_replace")}
    original = expression_hash(parent)

    def add(kind, tree):
        try:
            tree = canonical_tree(tree)
            _semantic_valid(tree, config)
        except ValueError:
            return
        identifier = expression_hash(tree)
        if identifier != original:
            options[kind][identifier] = tree

    smooth = [op for op in ("rolling_mean", "rolling_median", "rolling_std",
                           "rolling_mean_available", "rolling_median_available", "rolling_std_available")
              if op in search_operators(config)]
    for path in _paths(parent):
        node = _at_path(parent, path)
        if node.window is not None:
            windows = config.lags if node.op in {"lag", "delta"} else config.windows
            for w in windows:
                if w != node.window and w >= MIN_OPERATOR_WINDOW.get(node.op, 1):
                    add("window", _replace(parent, path, replace(node, window=w)))
        if not node.children:
            source = node.field or node.op
            for fields in FEATURE_FAMILIES.values():
                if source in fields:
                    for name in sorted(fields & search_terminals(config)):
                        if name != source and TERMINAL_DIMENSIONS[name] == TERMINAL_DIMENSIONS[source]:
                            add("field", _replace(parent, path, Node(name)))
        if len(node.children) == 1 and expression_dimension(node) == expression_dimension(node.children[0]):
            add("prune", _replace(parent, path, node.children[0]))
        if _template_branch(node):
            leaf = Node(next(iter(terminal_fields(node))))
            branches = [leaf, *(Node(op, (leaf,), window=w) for op in smooth for w in config.windows
                                if w >= MIN_OPERATOR_WINDOW.get(op, 1))]
            for branch in branches:
                for replacement in (branch, Node("rank", (branch,))):
                    add("ordinary_subtree", _replace(parent, path, replacement))
        if node.op in {"add", "subtract"}:
            add("ordinary_subtree", _replace(parent, path, replace(
                node, op="subtract" if node.op == "add" else "add")))

    if _template_branch(parent):
        first = parent.children[0] if parent.op == "rank" else parent
        fields = terminal_fields(first)
        peers = sorted({p for group in _economic_groups() if fields <= group
                        for p in group & search_terminals(config) if p not in fields})
        for peer in peers:
            for op in ("add", "subtract"):
                add("ordinary_subtree", Node(op, (Node("rank", (first,)), Node("rank", (Node(peer),)))))
    roles = context_roles(parent)
    signal = roles[0] if roles else parent.children[0] if parent.op == "rank" else parent
    if config.mechanism_context_templates and _template_branch(signal):
        name = next(iter(terminal_fields(signal)))
        for s, context in configured_context_pairs(config):
            if s == name and context in search_terminals(config):
                for w in config.windows:
                    add("context_replace" if roles else "context_add", Node("multiply", (
                        Node("centered_rank", (signal,)), Node("context_rank", (
                            Node("rolling_mean_available", (Node(context),), window=w),)))))
    if roles:
        add("ordinary_subtree", Node("rank", (signal,)))
    for tree in temporal_templates(config):
        if terminal_fields(tree) & terminal_fields(parent):
            add("ordinary_subtree", tree)
    return {kind: tuple(values[k] for k in sorted(values)) for kind, values in options.items() if values}


def local_edits(parent, config):
    """Small edits with named effects, preserving a declared signal mechanism."""
    original_fields = terminal_fields(parent)
    options = {}
    for operation, trees in legal_edits(parent, config).items():
        for tree in trees:
            fields = terminal_fields(tree)
            kind = operation
            if operation == "ordinary_subtree":
                if temporal_roles(tree) and original_fields <= fields:
                    kind = "temporal_pair"
                elif _template_branch(tree) and fields == original_fields:
                    kind = "smoothing_change"
                elif context_roles(parent) and fields <= original_fields:
                    kind = "signal_restore"
                elif tree.op in {"add", "subtract"} and original_fields <= fields:
                    kind = "signal_pair"
                else:
                    continue
            elif operation == "context_add":
                kind = "context_gate"
            elif operation == "context_replace":
                kind = "context_adjust"
            options.setdefault(kind, {})[expression_hash(tree)] = tree
    # Replace one smoothing operator while preserving its input and window,
    # including branches inside conditional signals.
    for path in _paths(parent):
        node = _at_path(parent, path)
        if node.op not in {"rolling_mean_available", "rolling_median_available", "rolling_std_available",
                           "rolling_mean", "rolling_median", "rolling_std"}:
            continue
        for op in ("rolling_mean_available", "rolling_median_available", "rolling_std_available"):
            if op == node.op or op not in search_operators(config):
                continue
            tree = canonical_tree(_replace(parent, path, replace(node, op=op)))
            try:
                _semantic_valid(tree, config)
            except ValueError:
                continue
            options.setdefault("smoothing_change", {})[expression_hash(tree)] = tree
    return {k: tuple(v[i] for i in sorted(v)) for k, v in options.items() if v}


# Roles describe a statistic's meaning, not a learned prediction direction.
_SCALE_FIELDS = {"open", "high", "low", "close", "volume", "quote_volume", "trade_count",
                 "taker_buy_base_volume", "taker_buy_quote_volume", "quote_per_trade"}
_STATE_FIELDS = {"range_relative", "volume_relative_20", "quote_volume_relative_20",
                 "realized_vol_5m_daily", "downside_share_5m_daily", "late_variance_share_5m_daily",
                 "path_efficiency_5m_daily", "volume_concentration_5m_daily"}
# Finite confirmation hypotheses, frozen independently of backtest winners.
_CONFIRMATION_PAIRS = {frozenset(p) for p in (
    ("taker_base_ratio", "taker_quote_ratio"),
    ("volume_relative_20", "quote_volume_relative_20"),
)}


def statistic_role(tree):
    if not tree.children:
        name = tree.field or tree.op
        name = name.removesuffix("_v3")
        return "scale" if name in _SCALE_FIELDS else "state" if name in _STATE_FIELDS else "signal"
    if tree.op in {"rolling_std", "rolling_std_available"}:
        return "dispersion"
    if tree.op == "rolling_corr":
        return "dependence"
    if context_roles(tree):
        return "conditional_signal"
    if len(tree.children) == 1:
        return statistic_role(tree.children[0])
    return "composite_signal"


def mechanism_signature(tree):
    roles = context_roles(tree)
    if roles:
        return ("conditional_signal", *(statistic_role(t) for t in roles))
    if tree.op in {"add", "subtract"}:
        return (tree.op, *(statistic_role(t) for t in tree.children))
    return (statistic_role(tree),)


def semantic_edits(parent, config):
    """Separate meaning-preserving repairs from bounded mechanism discovery."""
    options = {}
    for operation, trees in local_edits(parent, config).items():
        for tree in trees:
            kind = operation
            same_role = mechanism_signature(tree) == mechanism_signature(parent)
            if operation == "signal_pair":
                # Same broad family does not justify arbitrary equal-weight +/-.
                if tree.op != "add" or terminal_fields(tree) not in _CONFIRMATION_PAIRS:
                    continue
                kind = "discovery_pair"
            elif operation in {"context_gate", "temporal_pair", "signal_restore"}:
                kind = "discovery_" + operation
            elif not same_role:
                kind = "discovery_scale" if operation in {"smoothing_change", "prune"} else "discovery_" + operation
            elif operation == "field" and terminal_fields(parent) | terminal_fields(tree) not in _CONFIRMATION_PAIRS:
                kind = "discovery_field"
            elif operation == "window":
                changes = [(a, b) for path in _paths(parent)
                           for a, b in [(_at_path(parent, path), _at_path(tree, path))]
                           if a.window != b.window]
                windows = sorted(config.windows)
                if any(abs(windows.index(a.window) - windows.index(b.window)) > 1
                       for a, b in changes if a.window in config.windows and b.window in config.windows):
                    kind = "discovery_window"
            elif operation == "smoothing_change":
                # A local smoothing repair retains both horizon and terminals.
                if [(n.window) for p in _paths(parent) for n in [_at_path(parent, p)] if n.window] != [
                    n.window for p in _paths(tree) for n in [_at_path(tree, p)] if n.window]:
                    kind = "discovery_window"
            options.setdefault(kind, {})[expression_hash(tree)] = tree
    return {k: tuple(v[i] for i in sorted(v)) for k, v in options.items() if v}


def _crossover_choices(parent_a, parent_b, config):
    """Enumerate a bounded pair once; freshness is checked at dispatch time."""
    cross = {}
    if config.crossover_probability > 0:
        for target in _paths(parent_a):
            for source in _paths(parent_b):
                if expression_dimension(_at_path(parent_a, target)) != expression_dimension(_at_path(parent_b, source)):
                    continue
                try:
                    tree = canonical_tree(_replace(parent_a, target, _at_path(parent_b, source)))
                    _semantic_valid(tree, config)
                except ValueError:
                    continue
                identifier = expression_hash(tree)
                if identifier not in {expression_hash(parent_a), expression_hash(parent_b)}:
                    cross[identifier] = tree
    choices = {}
    for identifier in sorted(cross):
        tree = cross[identifier]
        kind = "crossover"
        if config.semantic_local_variation and (mechanism_signature(tree) != mechanism_signature(parent_a)
                or terminal_fields(tree) != terminal_fields(parent_a)):
            kind = "discovery_crossover"
        choices.setdefault(kind, []).append(tree)
    return choices


class FreshEditFrontier:
    """Search-local, causal grammar cache; exhausted pairs can regain new mates."""
    def __init__(self, config):
        self.config = config
        self.edits, self.crosses = {}, {}
        self.empty_dispatches = 0

    def plan(self, parent, partners, excluded, channel):
        identifier = expression_hash(parent.tree)
        if identifier not in self.edits:
            self.edits[identifier] = semantic_edits(parent.tree, self.config)
        choices = {op: {expression_hash(t): t for t in trees if expression_hash(t) not in excluded}
                   for op, trees in self.edits[identifier].items()}
        mates = {}
        for partner in partners:
            key = identifier, partner.expression_id
            if key not in self.crosses:
                self.crosses[key] = _crossover_choices(parent.tree, partner.tree, self.config)
            for op, trees in self.crosses[key].items():
                for tree in trees:
                    child = expression_hash(tree)
                    if child not in excluded:
                        choices.setdefault(op, {}).setdefault(child, tree)
                        mates.setdefault((op, child), partner)
        choices = {op: tuple(ts[k] for k in sorted(ts)) for op, ts in choices.items()
                   if ts and op.startswith('discovery_') == (channel == 'discovery')}
        if not choices:
            self.empty_dispatches += 1
        return choices, mates

    def report(self):
        return {"cached_parents": len(self.edits), "cached_cross_pairs": len(self.crosses),
                "empty_frontiers_skipped_before_parent_selection": self.empty_dispatches,
                "random_replacement_of_failed_edits": False}


def _diagnostic_edit(parent_a, parent_b, rng, config, statistics, detail, guidance):
    """Choose among fresh legal edits using bounded training feedback."""
    excluded = guidance["exclude_ids"]
    prepared = guidance.get("fresh_choices")
    if prepared is not None:
        choices = prepared
    else:
        choices = {}
        edits = (semantic_edits(parent_a, config) if config.semantic_local_variation else
                 local_edits(parent_a, config) if config.mechanism_local_variation else legal_edits(parent_a, config))
        for op, trees in edits.items():
            choices[op] = [t for t in trees if expression_hash(t) not in excluded]
            statistics["known_formula_rejections"] += len(trees) - len(choices[op])
        for op, trees in _crossover_choices(parent_a, parent_b, config).items():
            choices.setdefault(op, []).extend(t for t in trees if expression_hash(t) not in excluded)
    choices = {k: v for k, v in choices.items() if v}
    channel = guidance.get("variation_channel")
    if config.semantic_local_variation:
        if channel == "local":
            choices = {k: v for k, v in choices.items() if not k.startswith("discovery_")}
        elif channel == "discovery":
            discovery = {k: v for k, v in choices.items() if k.startswith("discovery_")}
            choices = discovery or {k: v for k, v in choices.items() if not k.startswith("discovery_")}
    if not choices:
        detail.update(operation="no_fresh_legal_edit", contributing_parents=0)
        statistics["no_fresh_legal_edit"] += 1
        return parent_a
    kinds = sorted(choices)
    base = dict(zip(("window", "field", "prune", "subtree"), config.mutation_weights))
    subtree = [k for k in kinds if k not in {"window", "field", "prune", "crossover", "discovery_crossover"}]
    probabilities = np.asarray([
        config.crossover_probability if k.endswith("crossover") else config.mutation_probability * (
            base["subtree"] / len(subtree) if k in subtree else base[k]) for k in kinds])
    multipliers = guidance["feedback"].multipliers(guidance["failure_type"], kinds,
        **({"route": guidance.get("qualification_route")} if config.route_aware_variation_feedback else {}))
    probabilities *= np.asarray([multipliers[k] for k in kinds])
    if probabilities.sum() == 0:
        probabilities[:] = 1.
    probabilities /= probabilities.sum()
    floor = config.diagnostic_variation_floor
    probabilities = (1. - floor) * probabilities + floor / len(kinds)
    op = str(rng.choice(kinds, p=probabilities))
    tree = choices[op][int(rng.integers(len(choices[op])))]
    mate = guidance.get("fresh_mates", {}).get((op, expression_hash(tree)))
    if mate is not None:
        detail["partner_id"] = mate.expression_id
    statistics["diagnostic_" + op] += 1
    detail.update(operation=op, contributing_parents=2 if op.endswith("crossover") else 1,
                  available_operations=kinds, failure_type=guidance["failure_type"],
                  operation_probabilities=dict(zip(kinds, map(float, probabilities))))
    if config.variation_decision_credit:
        parents = [expression_hash(parent_a)]
        partner = mate.expression_id if mate is not None else expression_hash(parent_b)
        if op.endswith("crossover") and partner != parents[0]:
            parents.append(partner)
        detail["decision_context"] = {
            "version": 1, "route": guidance.get("qualification_route", "unverified"),
            "failure_type": guidance["failure_type"], "operation": op,
            "parent_ids": parents, "generation": guidance["generation"],
            "batch_index": guidance["batch_index"],
        }
    if config.semantic_local_variation:
        detail.update(variation_channel="discovery" if op.startswith("discovery_") else "local",
                      parent_role=statistic_role(parent_a), child_role=statistic_role(tree))
    return tree


def _legal_variation(parent_a, parent_b, rng, config, statistics, detail, guidance=None):
    statistics = statistics if statistics is not None else Counter()
    detail = detail if detail is not None else {}
    if guidance is not None:
        return _diagnostic_edit(parent_a, parent_b, rng, config, statistics, detail, guidance)
    choices = legal_edits(parent_a, config)
    draw = rng.random()
    if draw < config.crossover_probability:
        cross = {}
        statistics["crossover_attempts"] += 1
        for target in _paths(parent_a):
            for source in _paths(parent_b):
                if expression_dimension(_at_path(parent_a, target)) != expression_dimension(_at_path(parent_b, source)):
                    continue
                tree = _replace(parent_a, target, _at_path(parent_b, source))
                try:
                    tree = canonical_tree(tree)
                    _semantic_valid(tree, config)
                except ValueError:
                    continue
                identifier = expression_hash(tree)
                if identifier not in {expression_hash(parent_a), expression_hash(parent_b)}:
                    cross[identifier] = tree
        if cross:
            tree = cross[sorted(cross)[int(rng.integers(len(cross)))]]
            statistics["crossover_changed"] += 1
            detail.update(operation="crossover", contributing_parents=2)
            return tree
        statistics["crossover_legal_fallbacks"] += 1
    elif draw >= config.crossover_probability + config.mutation_probability:
        statistics["explicit_copies"] += 1
        detail.update(operation="copy", contributing_parents=1)
        return parent_a
    if not choices:
        statistics["no_legal_edits"] += 1
        detail.update(operation="no_legal_edit", contributing_parents=1)
        return parent_a
    kinds = sorted(choices)
    base = dict(zip(("window", "field", "prune", "subtree"), config.mutation_weights))
    subtree = [kind for kind in kinds if kind in {"ordinary_subtree", "context_add", "context_replace"}]
    weights = np.asarray([base["subtree"] / len(subtree) if kind in subtree else base[kind] for kind in kinds])
    if weights.sum() == 0:
        statistics["zero_available_weight_fallbacks"] += 1
        weights[:] = 1.
    kind = str(rng.choice(kinds, p=weights / weights.sum()))
    tree = choices[kind][int(rng.integers(len(choices[kind])))]
    legacy_kind = "subtree" if kind in subtree else kind
    statistics[legacy_kind + "_attempts"] += 1
    statistics[legacy_kind + "_changed"] += 1
    statistics["legal_" + kind] += 1
    detail.update(operation=kind, contributing_parents=1, available_operations=kinds)
    return tree


def _variation(parent_a: Node, parent_b: Node, rng: np.random.Generator, config: Any,
               statistics=None, detail=None, *, guidance=None) -> Node:
    if _value(config, "legal_variation", False):
        return _legal_variation(parent_a, parent_b, rng, config, statistics, detail, guidance)
    crossover = float(_value(config, "crossover_probability", 0.6))
    mutation = float(_value(config, "mutation_probability", 0.3))
    copy = float(_value(config, "copy_probability", 0.1))
    draw = float(rng.random())
    if draw < crossover:
        parent_a_paths = _paths(parent_a)
        parent_b_paths = _paths(parent_b)
        for _ in range(24 if (_value(config, "semantic_generation", False) or _value(config, "constrained_templates", False)) else 1):
            target = parent_a_paths[int(rng.integers(len(parent_a_paths)))]
            source = parent_b_paths[int(rng.integers(len(parent_b_paths)))]
            replacement = _at_path(parent_b, source)
            if _value(config, "semantic_generation", False) and expression_dimension(_at_path(parent_a, target)) != expression_dimension(replacement):
                continue
            tree = _replace(parent_a, target, replacement)
            if _value(config, "semantic_generation", False) or _value(config, "constrained_templates", False):
                try:
                    _semantic_valid(tree, config)
                except ValueError:
                    continue
            return tree
        return parent_a
    if draw < crossover + mutation:
        if _value(config, "structured_mutation", False):
            kind = str(rng.choice(("window", "field", "prune", "subtree"), p=config.mutation_weights))
            tree = _structured_mutation(parent_a, kind, rng, config)
            if statistics is not None:
                statistics[kind + "_attempts"] += 1
                statistics[kind + "_changed"] += int(expression_hash(tree) != expression_hash(parent_a))
            return tree
        parent_paths = _paths(parent_a)
        target = parent_paths[int(rng.integers(len(parent_paths)))]
        tree = _replace(parent_a, target, _random_tree(rng, config))
        if _value(config, "constrained_templates", False):
            try:
                _semantic_valid(tree, config)
            except ValueError:
                return parent_a
        return tree
    if draw < crossover + mutation + copy:
        return parent_a
    raise ValueError("variation probabilities must cover the random draw")


def _training_evaluate(
    tree: Node, stage_data: Any, config: Any
) -> tuple[tuple[float, ...], bool, tuple[str, ...], Any]:
    """Evaluate one tree; forward labels are created only within this function."""
    custom = _value(config, "evaluate_candidate")
    stage = _value(stage_data, "stage")
    if stage is not None:
        from .config import STAGES
        walk_forward_train = stage.name == "walk_forward_train" and config.fitness_mode == "all_costs_sharpe"
        if stage != STAGES["train"] and not walk_forward_train:
            raise ValueError("search fitness requires the configured training stage")
    opens = _value(stage_data, "opens")
    labels = make_labels(opens, int(_value(config, "hold_days", 1))) if opens is not None else None
    if callable(custom):
        raw = custom(tree, stage_data, labels, config)
        if isinstance(raw, dict):
            values = next(
                (raw[key] for key in ("values", "factor_values", "training_values") if key in raw),
                None,
            )
            return (
                tuple(raw["score"]),
                bool(raw.get("eligible", True)),
                tuple(raw.get("reasons", ())),
                values, raw.get("direction"),
            )
        return tuple(raw), True, (), None, None
    features = _value(stage_data, "features")
    eligible = _value(stage_data, "eligible")
    quality = _value(stage_data, "quality_eligible")
    values = evaluate_tree(tree, features, eligible, cache=_value(config, "cache"), cache_bytes=int(_value(config, "cache_bytes", 268435456)))
    values = values.loc[opens.index]
    if config.semantic_local_variation:
        from .evaluator import _frame_fingerprint
        ranks = values.replace([np.inf, -np.inf], np.nan).rank(axis=1, method="average")
        aliases = stage_data.baseline_evidence.setdefault("rank_aliases", {})
        key = _frame_fingerprint(ranks)
        identifier = expression_hash(tree)
        previous = aliases.setdefault(key, identifier)
        # All fixed baselines still receive their predeclared admission checks.
        if previous != identifier and stage_data.baseline_evidence.get("ready"):
            stage_data.fitness_diagnostics[identifier] = {
                "exploration_validity_passed": False, "rank_alias_of": previous,
                "reasons": ["exact training rank alias before backtest"], "training_backtest_calls": 0}
            raise CandidateInvalidError("exact training rank alias before backtest")
    if config.fitness_mode == "all_costs_sharpe":
        from .cost_fitness import score_all_costs
        score, accepted, reasons, direction, diagnostics = score_all_costs(
            values, labels, stage_data, config, node_count(tree),
            **({"selection_key": expression_hash(tree)} if config.quality_diversity_elites else {}),
            **({"baseline_tree": tree} if config.baseline_guided_search or config.residual_input_scale == "percentile" else {}),
        )
        # Persist the evaluated formula so rejected candidates can be audited
        # after the run (previously only the expression hash survived).
        diagnostics.setdefault("candidate_expression", asdict(tree))
        stage_data.fitness_diagnostics[expression_hash(tree)] = diagnostics
        return score, accepted, reasons, values, direction
    score_config = dict(config) if isinstance(config, dict) else config.__dict__.copy()
    score_config["node_count"] = node_count(tree)
    if stage is not None:
        score_config["stage"] = stage
    score = score_training(values, labels, quality, score_config)
    return tuple(score.objective_vector), score.eligible, score.reasons, values, score.direction


def research_breeding_pool(candidates, diagnostics, config, *, elite_ids=(), repair_uses=0,
                          prefer_research=True):
    """Enforce the same measured parent classes at actual breeding time."""
    from .research import breeding_parent_class
    main, repairs = [], []
    repair_limit = config.research_parent_repair_capacity * config.exploration_parent_use_limit
    for candidate in candidates:
        kind = breeding_parent_class(candidate, diagnostics, config, elite_ids)
        if kind in {"elite", "research"}:
            main.append(candidate)
        elif kind == "repair" and repair_uses < repair_limit:
            repairs.append(candidate)
    return main if prefer_research and main else main + repairs


def search(stage_data: Any, config: Any, *, progress_callback=None, library_candidates=(), selection_data=None) -> SearchResult:
    from .config import SearchConfig
    from .search_budget import accounting_budget, validate_telemetry_search
    config = SearchConfig(**config) if isinstance(config, dict) else config
    if not isinstance(config, SearchConfig):
        raise TypeError("search config must be a SearchConfig or mapping")
    validate_telemetry_search(config.seed, stage_data,
                             accounting_enabled=config.search_backtest_budget is not None or config.incremental_variation_feedback)
    with accounting_budget(stage_data, config.search_backtest_budget,
                           separate_preparation=config.behavior_account_search,
                           enabled=config.search_backtest_budget is not None or config.incremental_variation_feedback):
        return _search(stage_data, config, progress_callback=progress_callback,
                       library_candidates=library_candidates, selection_data=selection_data)


def _search(stage_data: Any, config: Any, *, progress_callback=None, library_candidates=(), selection_data=None) -> SearchResult:
    """Run a deterministic GP search using one local random generator."""
    from .config import SearchConfig

    if isinstance(config, dict):
        config = SearchConfig(**config)
    elif not isinstance(config, SearchConfig):
        raise TypeError("search config must be a SearchConfig or mapping")
    if config.chronological_search:
        from .config import require_research_training
        require_research_training(_value(stage_data, "stage"), config)
        if selection_data is not None:
            raise ValueError("chronological search cannot access selection_data")
    rng = np.random.default_rng(int(_value(config, "seed", 42)))
    genetic_search = config.search_strategy == "genetic"
    # Control proposals have their own stream: ranking/checks cannot consume
    # its RNG or change the next formula. The sampler/grammar are the GA's.
    proposal_rng = np.random.default_rng(config.seed) if config.search_strategy == "random" else None
    control_proposals = []
    control_proposed_ids = set()
    control_draws = 0
    control_formation_stop = None
    population_size = int(_value(config, "population", 200))
    cost_mode = config.fitness_mode == "all_costs_sharpe"
    if config.behavior_diversity or config.layered_elites or config.dsr_diagnostics:
        from .config import STAGES
        from .config import require_research_training
        require_research_training(_value(stage_data, "stage"), config)
    generations = int(_value(config, "generations", 20))
    max_attempts = min(config.max_attempts, population_size * 50)
    cache: dict[str, tuple[tuple[Any, ...], bool, tuple[str, ...], Node, Any, int | None]] = {}
    values_by_id: dict[str, Any] = {}
    proposal_sources = {}
    proposal_parents = {}
    # Attempt bookkeeping is separate from the physical backtest ledger: every
    # proposal, cache hit, failure and retry is recorded even when it never
    # charged a backtest.
    from .attempts import make_event
    attempt_events: list[dict[str, Any]] = []
    failed_attempt_ids: set[str] = set()
    candidate_calls = {}
    rejected_formula_ids = set()
    evaluations = 0
    evaluation_budget = config.search_evaluation_budget
    from .search_budget import (current_budget, BacktestBudgetExhausted, backtest_category,
                                ResearchCycleBudget, research_cycle, record_cache_event, backtest_identity,
                                record_candidate_evaluation)
    backtest_budget = current_budget()
    if config.behavior_account_search:
        backtest_budget.preparing = True
    cycle_budget = ResearchCycleBudget(backtest_budget, config.research_cycle_budget_fraction) if config.research_cycle_budget_fraction else None
    batched = config.feedback_batch_size is not None
    reserve_feedback = False
    base_account_calls = (2 + int(config.cross_regime_elites or config.temporal_state_selection
                                 or config.exploration_incremental_pareto)
                          + int(config.required_execution_interval is not None))
    pair_queue = (list(pair_discovery_templates(config))
                  if config.pair_discovery_budget_fraction and not config.matched_template_prior else [])
    pair_call_cap = int((config.search_backtest_budget or 0) * config.pair_discovery_budget_fraction)
    pair_calls, pair_proposals = {}, []
    template_prior = ()
    template_prior_ids = set()
    evaluated_prior_ids = []
    empty_scheduled_batches = []
    last_scheduled_generation = 0

    reserve_decisions = []
    reserve_closures = []
    from .search_budget import CohortDemandCache, BudgetTailStagnation
    demand_cache = CohortDemandCache()
    tail_stagnation = BudgetTailStagnation(config.stagnation_patience)
    tail_stop_reason = None
    tail_generation_checks = []
    cohort_rejections = 0
    baseline_preparation = True

    def final_pending_reserve():
        return config.pending_state_validation_limit if config.demand_feedback_reserve and not baseline_preparation else 0

    def base_affordable(tree=None, identifier=None):
        if (config.demand_feedback_reserve and backtest_budget is not None
                and not baseline_preparation):
            return demand_affordable(tree, identifier)
        reserve = config.feedback_completion_reserve if reserve_feedback else 0
        return backtest_budget is None or backtest_budget.can_afford(base_account_calls + reserve)
    objective_width: int | None = None
    logs: list[dict[str, Any]] = []
    supplied = list(_value(config, "initial_trees", ()))
    robustness_checked: set[str] = set()
    cross_regime_checked: set[str] = set()
    base_scores = {}
    elite_archive = {}
    nomination_archive = {}
    first_checked_generation = {}
    elite_pool = []
    exploration_pool = []
    diagnostics = _value(stage_data, "fitness_diagnostics", {})
    exploration_parameter_backtests = 0
    learning_hard_cap = (int(config.search_backtest_budget * config.parameter_learning_fraction)
                         if config.decision_value_parameter_checks else config.exploration_parameter_backtest_budget)
    learning_soft_cap = min(config.exploration_parameter_backtest_budget, learning_hard_cap)
    learning_allowance = learning_soft_cap
    parameter_decisions, parameter_tasks, learning_probes = {}, [], set()
    frontier = FreshEditFrontier(config) if config.fresh_edit_parent_selection and genetic_search else None
    frontier_stale_generations = 0
    variation_feedback = None
    if config.diagnostic_variation:
        from .research import VariationFeedback
        variation_feedback = VariationFeedback(config)
    niche_archive = None
    if config.exploration_niches and genetic_search:
        from .research import ExplorationArchive
        niche_archive = ExplorationArchive(config, diagnostics)
    fixed_checked = ()
    baseline_report = {}
    exploration_slots = min(population_size - 1, max(1, int(np.ceil(population_size * config.exploration_fraction))))
    library_evidence = {}
    similarity_cache = {}
    selection_history = []
    best_checked_quality = float("-inf")
    stagnant_generations = 0
    seen_robust_elites = set()
    if config.cross_regime_elites:
        from .config import STAGES
        from .cost_fitness import regime_context, training_regime_context
        if not config.chronological_search and (selection_data is None or selection_data.stage != STAGES["validation"]):
            raise ValueError("cross-regime elite selection requires bounded 2025 data")
        if not config.chronological_search and selection_data.funding_events is None:
            raise ValueError("cross-regime elite selection requires 2025 accounting")
        train_context = training_regime_context(stage_data, config)
        if config.state_evidence_selection:
            from .cost_fitness import regime_coverage, cost_profile
            scoring_start = (stage_data.stage.start.to_period("Q") + 1).start_time
            if config.complete_state_coverage_preflight:
                from .cost_fitness import complete_state_coverage
                state_coverage = complete_state_coverage(train_context, stage_data.opens.loc[scoring_start:].index,
                                                        config, profile=cost_profile(config, 1))
                if not state_coverage["certification_feasible"] and config.state_coverage_policy == "require_complete":
                    raise ValueError("complete training-state certification is infeasible: "
                                     + "; ".join(state_coverage["blocking_reasons"]))
            else:
                state_coverage = regime_coverage(train_context, stage_data.opens.loc[scoring_start:].index,
                                                config.training_min_state_days, profile=cost_profile(config, 1))
        if not config.chronological_search:
            selection_context = regime_context(selection_data, thresholds=train_context["thresholds"])
    if config.quality_diversity_elites:
        from .cost_fitness import evaluate_cost_window
        from .daily_intraday.expression import history_days
        from .incremental import reference_evidence
        start = (stage_data.stage.start.to_period("Q") + 1).start_time
        end = stage_data.stage.end
        with backtest_category("reference_library"):
            if config.reference_factor:
                library_evidence.update({r["reference_id"]: (r["returns"], r["positions"])
                                         for r in reference_evidence(stage_data, config, start=start, end=end)})
            for candidate in library_candidates:
                if candidate.direction not in (-1, 1) or history_days(candidate.tree) > config.max_history:
                    raise ValueError("library candidate needs a frozen direction and sufficient warmup")
                values = evaluate_tree(candidate.tree, stage_data.features, stage_data.eligible).loc[stage_data.opens.index]
                with backtest_identity(reference_id=candidate.expression_id):
                    _, returns, positions = evaluate_cost_window(
                        values, stage_data, config, candidate.direction, start, end, include_positions=True,
                    )
                library_evidence[candidate.expression_id] = (returns, positions)

    def quality_select(items, limit):
        from .research import select_quality_diverse
        return select_quality_diverse(
            items, limit, stage_data.selection_evidence, library_evidence, config,
            comparison_cache=similarity_cache,
            diagnostics=diagnostics,
        )

    def diverse_select(items, limit):
        if limit <= 0:
            return []
        if config.behavior_diversity:
            from .research import select_behavior
            return select_behavior(items, limit, diagnostics, _cost_key, config.behavior_cell_capacity)
        return _select_cost_population(items, limit, config)

    def research_parent(pool, parent_diagnostics=None):
        if config.behavior_diversity:
            from .research import behavior_buckets
            buckets = behavior_buckets(pool, diagnostics, _cost_key)
            cells = sorted(buckets)
            pool = buckets[cells[int(rng.integers(len(cells)))]]
        return _tournament(pool, rng, config, parent_diagnostics)

    def fresh_random_tree(excluded):
        for _ in range(max_attempts):
            tree = canonical_tree(_random_tree(rng, config))
            if expression_hash(tree) not in excluded:
                return tree
        raise SearchFormationError("no fresh formula after diagnostic mutation exhaustion")

    def control_random_batch(size):
        """Independent bounded draws; score, parents and feedback never enter."""
        nonlocal control_draws, control_formation_stop
        batch = []
        for _ in range(max_attempts):
            if len(batch) >= size:
                break
            control_draws += 1
            try:
                tree = canonical_tree(_random_tree(proposal_rng, config))
                _semantic_valid(tree, config)
            except ValueError:
                continue
            identifier = expression_hash(tree)
            if identifier in control_proposed_ids or identifier in cache or identifier in template_prior_ids:
                continue
            control_proposed_ids.add(identifier)
            control_proposals.append(identifier)
            proposal_sources[identifier] = "random_control"
            batch.append(tree)
        if len(batch) < size:
            control_formation_stop = "bounded_fresh_proposal_attempts_exhausted"
        return batch

    def evaluate_pool(trees: Iterable[Node], generation: int) -> tuple[list[Candidate], list[Candidate], dict[str, Any]]:
        nonlocal evaluations, objective_width
        attempted = 0
        unique = 0
        hits = 0
        reasons: Counter[str] = Counter()
        structural: dict[str, Candidate] = {}
        for tree in trees:
            attempted += 1
            try:
                canonical = canonical_tree(tree)
                _semantic_valid(canonical, config)
            except Exception as exc:
                reasons[type(exc).__name__ + ": " + str(exc)] += 1
                attempt_events.append(make_event(
                    "formation_rejected", generation=generation,
                    reason=type(exc).__name__ + ": " + str(exc)))
                continue
            identifier = expression_hash(canonical)
            if identifier in rejected_formula_ids:
                record_cache_event(stage_data, kind='candidate_fitness', status='rank_alias_rejected', key=identifier, entry_id=identifier)
                attempt_events.append(make_event(
                    "rank_alias_rejected", candidate_id=identifier, generation=generation))
                reasons["exact training rank alias before backtest"] += 1
                continue
            if identifier in structural:
                record_cache_event(stage_data, kind='candidate_fitness', status='batch_duplicate', key=identifier, entry_id=identifier)
                attempt_events.append(make_event(
                    "duplicate_expression", candidate_id=identifier, generation=generation,
                    scope="batch"))
                hits += 1
                continue
            if identifier in cache:
                record_cache_event(stage_data, kind='candidate_fitness', status='hit', key=identifier, entry_id=identifier)
                attempt_events.append(make_event(
                    "cache_hit", candidate_id=identifier, generation=generation,
                    scope="cross_generation"))
                score, eligible, failure_reasons, cached_tree, values, direction = cache[identifier]
                hits += 1
                canonical = cached_tree
            else:
                if evaluation_budget is not None and evaluations >= evaluation_budget:
                    break
                if not base_affordable(canonical, identifier) or (cycle_budget and identifier not in cycle_budget.reservations
                        and not cycle_budget.can_spend_unreserved(base_account_calls)):
                    if config.demand_feedback_reserve:
                        continue  # A costly proposal cannot hide a later affordable independent one.
                    break
                unique += 1
                if config.matched_template_prior and generation >= 0:
                    proposal_sources.setdefault(identifier, "random_exploration" if generation else "initial_population")
                record_cache_event(stage_data, kind='candidate_fitness', status='miss', key=identifier, entry_id=identifier)
                evaluations += 1
                if identifier in template_prior_ids:
                    evaluated_prior_ids.append(identifier)
                before_calls = (backtest_budget.used + (backtest_budget.preparation_used if config.raw_account_reuse else 0)
                                if backtest_budget is not None else 0)
                before_search = backtest_budget.used if backtest_budget is not None else 0
                before_preparation = backtest_budget.preparation_used if backtest_budget is not None else 0
                evaluation_status, evaluation_error = 'complete', None
                try:
                    category = ("fixed_baselines" if generation == -1 else
                                proposal_sources.get(identifier, "random_exploration" if generation > 0 else "initial_population")
                                if batched else "base_fitness")
                    try:
                        with research_cycle(cycle_budget, identifier), backtest_category(category, candidate_id=identifier):
                            score, eligible, failure_reasons, values, direction = _training_evaluate(canonical, stage_data, config)
                    finally:
                        if proposal_sources.get(identifier) == "pair_discovery":
                            pair_calls[identifier] = (pair_calls.get(identifier, 0) + backtest_budget.used
                                + (backtest_budget.preparation_used if config.raw_account_reuse else 0) - before_calls)
                            if sum(pair_calls.values()) > pair_call_cap:
                                raise RuntimeError("pair discovery exceeded its base-account call cap")
                except BacktestBudgetExhausted as exc:
                    evaluation_status, evaluation_error = 'partial_budget_exhausted', type(exc).__name__
                    break  # Partial accounts never enter cache/selection.
                except CandidateInvalidError as exc:
                    evaluation_status, evaluation_error = 'invalid', type(exc).__name__
                    reasons[type(exc).__name__ + ": " + str(exc)] += 1
                    if frontier is not None or not genetic_search or diagnostics.get(identifier, {}).get("rank_alias_of"):
                        rejected_formula_ids.add(identifier)
                    continue
                except BaseException as exc:
                    evaluation_status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
                    evaluation_error = type(exc).__name__
                    raise
                finally:
                    if backtest_budget is not None:
                        search_calls = backtest_budget.used - before_search
                        preparation_calls = backtest_budget.preparation_used - before_preparation
                        evaluation = {'status': evaluation_status, 'error_type': evaluation_error,
                                      'search_calls': search_calls, 'preparation_calls': preparation_calls,
                                      'actual_calls': search_calls + preparation_calls}
                        record = diagnostics.setdefault(identifier, {})
                        record['training_evaluation'] = {'status': evaluation_status, 'error_type': evaluation_error}
                        candidate_calls[identifier] = candidate_calls.get(identifier, 0) + evaluation['actual_calls']
                        record['training_backtest_calls'] = candidate_calls[identifier]
                        record_candidate_evaluation(stage_data, identifier, evaluation)
                    if evaluation_status != 'complete':
                        attempt_events.append(make_event(
                            'evaluated', candidate_id=identifier, generation=generation,
                            status=evaluation_status, error_type=evaluation_error))
                        attempt_events.append(make_event(
                            'failed', candidate_id=identifier, generation=generation,
                            status=evaluation_status, error_type=evaluation_error))
                        failed_attempt_ids.add(identifier)
                    else:
                        if identifier in failed_attempt_ids:
                            attempt_events.append(make_event(
                                'retried', candidate_id=identifier, generation=generation))
                        attempt_events.append(make_event(
                            'evaluated', candidate_id=identifier, generation=generation,
                            status='complete'))
                    # Lineage records the real proposal origin and parents. A
                    # random initial individual legitimately has no parents.
                    lineage_record = diagnostics.setdefault(identifier, {}).setdefault(
                        "lineage", {"expression_hash": identifier})
                    lineage_record.setdefault("generation", generation)
                    lineage_record.setdefault("origin", proposal_sources.get(identifier) or (
                        "initial_population" if generation <= 0 else "random_exploration"))
                    if proposal_parents.get(identifier):
                        lineage_record["parents"] = list(proposal_parents[identifier])
                cache[identifier] = (score, eligible, tuple(failure_reasons), canonical, values, direction)
                base_scores[identifier] = (tuple(score), bool(eligible), tuple(failure_reasons))
            if values is not None:
                values_by_id[identifier] = {"values": values}
            score = tuple(score)
            if not score:
                raise ValueError("evaluator objective vector length must be positive")
            if objective_width is None:
                objective_width = len(score)
            elif len(score) != objective_width:
                raise ValueError(
                    "evaluator objective vector length mismatch: "
                    f"expected {objective_width}, got {len(score)} for {identifier}"
                )
            for reason in failure_reasons:
                reasons[str(reason)] += 1
            if score:
                structural[identifier] = Candidate(canonical, identifier, score, bool(eligible), tuple(failure_reasons), direction)
        valid = [candidate for candidate in structural.values() if candidate.eligible]
        exploratory = list(structural.values())
        return valid, exploratory, {
            "generation": generation,
            "attempted_trees": attempted,
            "unique_evaluations": unique,
            "cache_hits": hits,
            "invalid_reasons": dict(sorted(reasons.items())),
            "eligible_population": len(valid),
            **({"evaluation_budget_exhausted": evaluations >= evaluation_budget}
               if evaluation_budget is not None else {}),
            **({"backtest_budget": backtest_budget.report(), "backtest_budget_stopped": not base_affordable()}
               if backtest_budget is not None else {}),
        }

    def fill(trees: list[Node], generation: int, *, size=None) -> tuple[list[Candidate], list[Candidate], dict[str, Any]]:
        target_size = population_size if size is None else size
        attempts = 0
        all_valid: dict[str, Candidate] = {}
        all_exploratory: dict[str, Candidate] = {}
        aggregate = {"generation": generation, "attempted_trees": 0, "unique_evaluations": 0, "cache_hits": 0, "invalid_reasons": Counter(), "eligible_population": 0}
        pending = list(trees)
        def needs_more():
            if cost_mode:
                return len(all_exploratory) < target_size
            return len(all_valid) < target_size and (all_valid or len(all_exploratory) < target_size)

        while attempts < max_attempts and needs_more():
            if not pending:
                if frontier is not None or not genetic_search:
                    aggregate['formation_stop_reason'] = 'scheduled_proposals_exhausted'
                    break
                pending.append(_random_tree(rng, config))
            valid, exploratory, log = evaluate_pool(pending[:1], generation)
            pending = pending[1:]
            attempts += 1
            for candidate in valid:
                all_valid.setdefault(candidate.expression_id, candidate)
            for candidate in exploratory:
                all_exploratory.setdefault(candidate.expression_id, candidate)
            aggregate["attempted_trees"] += log["attempted_trees"]
            aggregate["unique_evaluations"] += log["unique_evaluations"]
            aggregate["cache_hits"] += log["cache_hits"]
            aggregate["invalid_reasons"].update(log["invalid_reasons"])
            if log.get("evaluation_budget_exhausted") or log.get("backtest_budget_stopped"):
                aggregate["evaluation_budget_exhausted"] = True
                aggregate["backtest_budget_stopped"] = log.get("backtest_budget_stopped", False)
                break
        aggregate["eligible_population"] = len(all_valid)
        aggregate["invalid_reasons"] = dict(sorted(aggregate["invalid_reasons"].items()))
        if frontier is not None or not genetic_search or config.matched_template_prior:
            aggregate['scheduled_proposals'] = len(trees)
            aggregate['batch_shortfall'] = max(0, target_size - len(all_exploratory))
        if needs_more() and not aggregate.get("evaluation_budget_exhausted") and frontier is None and genetic_search:
            raise SearchFormationError(
                f"could not form population: unique exploratory candidates "
                f"{len(all_exploratory)}/{target_size} after {attempts}/{max_attempts} attempts; "
                f"eligible candidates {len(all_valid)}/{population_size}; "
                f"reasons={aggregate['invalid_reasons']}"
            )
        return list(all_valid.values()), list(all_exploratory.values()), aggregate

    def pending_regime_calls(exclude=None):
        if not (config.decision_value_parameter_checks and config.cross_regime_elites):
            return 0
        return sum(identifier != exclude and identifier not in cross_regime_checked and cache[identifier][1]
                   for identifier in robustness_checked)

    def apply_training_parameter_stability(
        candidates: Iterable[Candidate], generation_log: dict[str, Any], *, check_all=False,
        exploration_checks=False, feedback_checks=False,
    ) -> list[Candidate]:
        nonlocal exploration_parameter_backtests
        items = list(candidates)
        generation_log.setdefault("parameter_stability_candidates", 0)
        generation_log.setdefault("parameter_stability_backtests", 0)
        if not _value(config, "training_parameter_stability", False):
            return items
        from .cost_fitness import training_parameter_stability

        unchecked = [
            candidate for candidate in sorted(items, key=_cost_key)
            if (candidate.eligible or exploration_checks) and candidate.expression_id not in robustness_checked
            and (config.layered_elites or any(
                _at_path(candidate.tree, path).window is not None
                for path in _paths(candidate.tree)
            ))
        ]
        if config.graded_exploration_feedback and not exploration_checks and not check_all:
            # Known incomplete state evidence cannot consume the unrestricted
            # admission path. Its parameter cohort uses the bounded learner.
            unchecked = [c for c in unchecked if stage_data.fitness_diagnostics.get(
                c.expression_id, {}).get("temporal_state", {}).get("admission_status") == "passed"]
        if exploration_checks:
            from .research import exploration_order, exploration_delta
            training_records = stage_data.fitness_diagnostics
            unchecked = [c for c in unchecked if training_records.get(c.expression_id, {}).get("exploration_validity_passed") is True
                         and (feedback_checks or _objective_value(training_records[c.expression_id].get("exploration_score", [None])[0]) > 0
                              or (not config.incremental_variation_feedback and
                                  (exploration_delta(training_records[c.expression_id]) or 0) > config.baseline_min_daily_improvement))]
            unchecked = exploration_order(unchecked, training_records, config)[:config.exploration_parameter_check_top_k]
        elif check_all:
            pass  # Every predeclared baseline receives the same admission checks.
        elif config.quality_diversity_elites:
            unchecked, _ = quality_select(unchecked, config.training_parameter_stability_top_k)
        else:
            unchecked = diverse_select(unchecked, config.training_parameter_stability_top_k) if config.behavior_diversity else unchecked[:config.training_parameter_stability_top_k]
        replacements: dict[str, Candidate] = {}
        for candidate in unchecked:
            identifier = candidate.expression_id
            diagnostics = stage_data.fitness_diagnostics.get(identifier)
            if not isinstance(diagnostics, dict):
                raise ValueError(f"missing base fitness diagnostics for {identifier}")
            baseline = diagnostics.get("scoring_period" if config.stability_mode == "continuous_leave_best_out"
                                       else "full_training_period")
            if not isinstance(baseline, dict):
                raise ValueError(f"missing 2024 baseline metrics for {identifier}")
            if backtest_budget is not None:
                from .incremental import neighboring_trees
                needed_calls = len(neighboring_trees(candidate.tree, config.parameter_perturbation)) * (
                    2 + int(config.required_execution_interval is not None))
                regime_calls = pending_regime_calls(identifier)
                regime_calls += int(config.decision_value_parameter_checks and config.cross_regime_elites
                                    and candidate.eligible and not exploration_checks
                                    and identifier not in cross_regime_checked)
                regime_calls += final_pending_reserve()
                if not backtest_budget.can_afford(needed_calls + regime_calls):
                    generation_log["parameter_check_budget_deferred"] = generation_log.get("parameter_check_budget_deferred", 0) + 1
                    continue
            if exploration_checks:
                from .incremental import neighboring_trees
                # Worst-case ledger-call count; no partial neighborhood is
                # allowed to masquerade as a complete parameter platform.
                needed = len(neighboring_trees(candidate.tree, config.parameter_perturbation)) * (
                    2 + int(config.required_execution_interval is not None))
                cap = learning_allowance if config.decision_value_parameter_checks else config.exploration_parameter_backtest_budget
                if exploration_parameter_backtests + needed > cap:
                    generation_log["exploration_parameter_budget_exhausted"] = True
                    continue
            with research_cycle(cycle_budget, identifier), backtest_category("parameter_neighbors", candidate_id=identifier):
                evidence = training_parameter_stability(
                    candidate.tree, candidate.direction, stage_data, config, baseline,
                )
            if exploration_checks:
                actual = int(evidence["backtest_count"])
                if actual < 0 or actual > needed:
                    raise ValueError("exploration parameter check exceeded its predeclared ledger-call bound")
                exploration_parameter_backtests += actual
                evidence["check_source"] = "feedback_completion" if feedback_checks else "bounded_exploration"
                generation_log["exploration_parameter_checks"] = generation_log.get("exploration_parameter_checks", 0) + 1
            from .cost_fitness import parameter_admission
            adjusted_score, eligible, failure_reasons = parameter_admission(
                candidate.score, candidate.eligible, candidate.reasons, evidence, config)
            diagnostics["training_parameter_stability"] = evidence
            if backtest_budget is not None:
                diagnostics["training_backtest_calls"] = diagnostics.get("training_backtest_calls", 0) + int(evidence["backtest_count"])
            if config.temporal_state_selection and "temporal_state" in diagnostics:
                temporal = diagnostics["temporal_state"]
                neighbor = evidence.get("neighbor_temporal_q25")
                from .temporal import selection_time_score
                base_time = selection_time_score(diagnostics) if config.state_risk_separation else temporal.get("score")
                if base_time is not None and not np.isfinite(base_time):
                    base_time = None
                temporal["selection_score"] = (min(base_time, neighbor) if evidence["applicable"]
                    and base_time is not None and neighbor is not None else
                    base_time if not evidence["applicable"] else None)
            diagnostics["score"] = list(adjusted_score)
            adjusted = replace(candidate, score=adjusted_score, eligible=eligible, reasons=failure_reasons)
            replacements[identifier] = adjusted
            score, _, _, tree, values, direction = cache[identifier]
            cache[identifier] = (
                adjusted_score, eligible, failure_reasons, tree, values, direction,
            )
            diagnostics["reasons"] = list(failure_reasons)
            robustness_checked.add(identifier)
            generation_log["parameter_stability_candidates"] += 1
            generation_log["parameter_stability_backtests"] += int(
                evidence["backtest_count"]
            )
        return [replacements.get(candidate.expression_id, candidate) for candidate in items]

    def select_layered(items, log, *, check_all=False):
        nonlocal elite_pool, exploration_pool, elite_archive
        merged = {c.expression_id: c for c in (*elite_archive.values(), *items)}
        # Proposals are compared using base scores before admission. Already
        # checked members recover their final score from cache below.
        proposals = [replace(c, score=base_scores[c.expression_id][0],
                             eligible=base_scores[c.expression_id][1],
                             reasons=base_scores[c.expression_id][2])
                     for c in merged.values()]
        checked = apply_training_parameter_stability(proposals, log, check_all=check_all)
        if config.exploration_robust_selection and not config.decision_value_parameter_checks:
            checked = apply_training_parameter_stability(checked, log, exploration_checks=True)
        if config.cross_regime_elites:
            from .cost_fitness import (cross_regime_evidence, evaluate_dual_window,
                                       funding_adverse_evidence, training_net_stability,
                                       aggregate_cost_score)
            from .daily_intraday.expression import node_count
            pending = [c for c in sorted(checked, key=_cost_key)
                       if c.eligible and c.expression_id in robustness_checked
                       and c.expression_id not in cross_regime_checked]
            log["cross_regime_candidates"] = 0
            to_check = pending if check_all else pending[:config.training_parameter_stability_top_k]
            for candidate in to_check:
                identifier = candidate.expression_id
                final_reserve = final_pending_reserve()
                if backtest_budget is not None and not backtest_budget.can_afford(1 + final_reserve):
                    log["regime_check_budget_deferred"] = log.get("regime_check_budget_deferred", 0) + 1
                    continue
                detail = {"passed": False, "reasons": []}
                before_regime = (backtest_budget.used + backtest_budget.preparation_used
                                 if backtest_budget is not None and config.raw_account_reuse else None)
                try:
                    train_values = cache[identifier][4]
                    if config.state_evidence_selection:
                        from .cost_fitness import training_regime_check
                        with research_cycle(cycle_budget, identifier), backtest_category("training_regime_checks", candidate_id=identifier):
                            detail = training_regime_check(train_values, stage_data, config,
                                                          candidate.direction, train_context)
                        if backtest_budget is not None:
                            actual = (backtest_budget.used + backtest_budget.preparation_used - before_regime
                                      if before_regime is not None else 1)
                            diagnostics[identifier]["training_backtest_calls"] = diagnostics[identifier].get("training_backtest_calls", 0) + actual
                        train_regime = detail["training_regimes"]
                    else:
                        train_start = (stage_data.stage.start.to_period("Q") + 1).start_time
                        with research_cycle(cycle_budget, identifier), backtest_category("training_regime_checks", candidate_id=identifier):
                            train_dual = evaluate_dual_window(
                                train_values, stage_data, config, candidate.direction,
                                train_start, stage_data.stage.end, include_positions=True)
                        if backtest_budget is not None:
                            actual = (backtest_budget.used + backtest_budget.preparation_used - before_regime
                                      if before_regime is not None else 1)
                            diagnostics[identifier]["training_backtest_calls"] = diagnostics[identifier].get("training_backtest_calls", 0) + actual
                        train_regime = cross_regime_evidence(
                            train_dual, stage_data, config, train_context, start=train_start)
                    if config.chronological_search and not config.state_evidence_selection:
                        reasons = [] if train_regime["passed"] else [
                            "3-day training gains depend on too few market states"]
                        detail.update(passed=not reasons, reasons=reasons,
                                      training_regimes=train_regime,
                                      selection_access=False)
                    elif not config.chronological_search:
                        selection_values = evaluate_tree(
                            candidate.tree, selection_data.features, selection_data.eligible,
                            cache_bytes=config.cache_bytes).loc[selection_data.opens.index]
                        selection_dual = evaluate_dual_window(
                            selection_values, selection_data, config, candidate.direction,
                            selection_data.stage.start, selection_data.stage.end,
                            include_positions=True)
                        selection_regime = cross_regime_evidence(
                            selection_dual, selection_data, config, selection_context,
                            start=selection_data.stage.start)
                        selection_trading = selection_dual["trading_net"]["metrics"]
                        selection_funded = selection_dual["all_costs"]["metrics"]
                        adverse = funding_adverse_evidence(selection_dual, config)
                        stability = training_net_stability(selection_dual["all_costs"]["returns"], config)
                        selection_score, selection_reasons = aggregate_cost_score(
                            list(stability["quarters"].values()), selection_funded,
                            config, node_count(candidate.tree), stability=stability)
                        reasons = list(selection_reasons)
                        if not train_regime["passed"] or not selection_regime["passed"]:
                            reasons.append("3-day gains depend on too few market states")
                        if (selection_trading["total_return"] <= 0 or
                                selection_trading["sharpe"] <= config.min_trading_net_sharpe):
                            reasons.append("2025 3-day trading-net edge is insufficient")
                        if not adverse["passed"]:
                            reasons.append("2025 adverse-funding return breaches limit")
                        detail.update(passed=not reasons, reasons=reasons,
                                      training_regimes=train_regime,
                                      selection_2025_regimes=selection_regime,
                                      selection_2025_trading_net=selection_trading,
                                      selection_2025_all_costs=selection_funded,
                                      selection_2025_adverse_funding=adverse,
                                      selection_2025_score=list(selection_score))
                        if not reasons:
                            base_score = cache[identifier][0]
                            adjusted = (min(_objective_value(base_score[0]), selection_score[0]),
                                        min(_objective_value(base_score[1]), selection_score[1]), base_score[2])
                            _, _, _, tree, values, direction = cache[identifier]
                            cache[identifier] = (adjusted, True, (), tree, values, direction)
                            stage_data.fitness_diagnostics[identifier]["score"] = list(adjusted)
                except ValueError as exc:
                    detail["reasons"] = [str(exc)]
                    if config.state_evidence_selection:
                        detail.update(status="invalid", research_only=False)
                if not detail["passed"]:
                    _, _, _, tree, values, direction = cache[identifier]
                    cache[identifier] = (cache[identifier][0], False, tuple(detail["reasons"]),
                                         tree, values, direction)
                stage_data.fitness_diagnostics[identifier]["cross_regime_selection"] = detail
                cross_regime_checked.add(identifier)
                log["cross_regime_candidates"] += 1
        final = []
        for candidate in checked:
            identifier = candidate.expression_id
            if identifier in robustness_checked and (not config.cross_regime_elites or identifier in cross_regime_checked):
                score, eligible, reasons, tree, _, direction = cache[identifier]
                if eligible:
                    final.append(Candidate(tree, identifier, score, eligible, reasons, direction))
        if config.nominate_checked_archive:
            for member in final:
                nomination_archive[member.expression_id] = member
                first_checked_generation.setdefault(member.expression_id, log["generation"])
        if config.quality_diversity_elites:
            elite_pool, selection = quality_select(final, population_size - exploration_slots)
            if niche_archive is not None:
                for identifier, record in selection.items():
                    diagnostics.setdefault(identifier, {})["elite_selection"] = record
            selection_history.append({"generation": log["generation"], "candidates": selection})
            log["similarity_rejections"] = sum("rejected" in row for row in selection.values())
            log["pending_parameter_checks"] = sum(c.eligible and c.expression_id not in robustness_checked for c in proposals)
        else:
            elite_pool = diverse_select(final, population_size - exploration_slots)
        elite_archive = {c.expression_id: c for c in elite_pool}
        # Separate ranking and reserved slots: an unchecked score never
        # displaces a checked elite. Nonelite parents retain base fitness.
        if niche_archive is not None:
            exploration_pool = niche_archive.update(
                proposals, log["generation"], set(elite_archive), population_size - len(elite_pool))
            log["exploration_archive"] = niche_archive.report(log["generation"])
            log["exploration_exits"] = dict(sorted(niche_archive.last_exits.items()))
            log["exploration_niches"] = dict(sorted(Counter(
                row["mechanism"] + "|" + row["failure_type"] for row in log["exploration_archive"]).items()))
        else:
            exploration_pool = diverse_select(
                [c for c in proposals if c.expression_id not in elite_archive],
                population_size - len(elite_pool),
            )
            if config.state_evidence_selection:
                from .research import exploration_state_evidence
                retained, unverified = [], 0
                for c in exploration_pool:
                    state = exploration_state_evidence(diagnostics.get(c.expression_id, {}), config)
                    if state.get("status") in {"failed", "invalid"}:
                        continue
                    if state.get("status") == "unverified":
                        if not state.get("research_only") or unverified >= config.state_evidence_exploration_capacity:
                            continue
                        unverified += 1
                    retained.append(c)
                exploration_pool = retained
        log["elite_population"] = len(elite_pool)
        log["exploration_population"] = len(exploration_pool)
        if config.state_evidence_selection:
            from .research import exploration_state_evidence
            log["state_unverified_exploration"] = sum(
                exploration_state_evidence(diagnostics.get(c.expression_id, {}), config).get("status") == "unverified"
                for c in exploration_pool)
        if config.separate_research_parent_pools:
            from .research import research_parent_class
            log["research_parent_pool"] = dict(Counter(research_parent_class(c, diagnostics, config)
                                                     for c in exploration_pool))
        if config.exploration_robust_selection:
            log["cumulative_exploration_parameter_backtests"] = exploration_parameter_backtests
            log["exploration_parameter_backtest_budget"] = config.exploration_parameter_backtest_budget
        return elite_pool + exploration_pool

    def refresh_feedback(lineage, log):
        if variation_feedback is None:
            return
        if config.incremental_variation_feedback:
            from .baselines import common_feedback_evidence
            rows = {**variation_feedback.pending,
                    **{r["child"]: r for r in lineage if r.get("first_evaluation")}}
            for child, row in rows.items():
                diagnostics.setdefault(child, {})["variation_common_evidence"] = common_feedback_evidence(
                    child, row["parents"], stage_data, config)
        variation_feedback.observe(lineage, diagnostics)
        log["diagnostic_variation_feedback"] = variation_feedback.report()

    def decision_feedback_jobs():
        from .baselines import common_feedback_evidence
        from .incremental import neighboring_trees
        from .research import parameter_decision, exploration_niche, exploration_platform
        jobs = []
        for child in sorted(set(cache) - robustness_checked | set(variation_feedback.pending)):
            if child not in cache:
                continue
            row = variation_feedback.pending.get(child, {})
            parents = row.get('parents', [])
            if child in robustness_checked and exploration_platform(diagnostics[child], config)['status'] == 'failed':
                continue
            base = base_scores[child]
            eligible = (base[1] and child not in robustness_checked
                        and diagnostics[child].get('cross_regime_selection', {}).get('passed', True))
            # Already certified children only need missing contributing parents.
            if child in robustness_checked and not parents:
                continue
            common = common_feedback_evidence(child, parents, stage_data, config, include_neighbors=False)
            decision = parameter_decision(child, parents, diagnostics, common, config, base_eligible=eligible)
            parameter_decisions[child] = decision
            reserved_cycle = cycle_budget is not None and child in cycle_budget.reservations
            if reserved_cycle:
                from .research import graded_research_allowed
                if graded_research_allowed(diagnostics[child], config):
                    decision = {**decision, 'purpose': 'learning_probe', 'quality': float(
                        diagnostics[child]['absolute_quality']), 'reserved_cycle': True}
                    parameter_decisions[child] = decision
            if decision['purpose'] == 'skip':
                continue
            needed_ids = [k for k in dict.fromkeys([child, *parents]) if k in cache and k not in robustness_checked]
            if decision['purpose'] == 'admission':
                needed_ids = [child]
            needed = sum(len(neighboring_trees(cache[k][3], config.parameter_perturbation))
                         * (2 + int(config.required_execution_interval is not None)) for k in needed_ids)
            # A remaining regime check is part of admission, not a surprise
            # extra call after spending the last available parameter budget.
            regime_cost = int(eligible and config.cross_regime_elites and child not in cross_regime_checked)
            purpose = decision['purpose']
            order = -1 if reserved_cycle else {'admission': 0, 'learning_progress': 1, 'learning_probe': 2}[purpose]
            gain = decision.get('absolute_gain', decision.get('base_delta_gain', 0.)) / decision.get('evidence_scale', 1.)
            if config.graded_exploration_feedback:
                gain = max(gain, decision.get('state_progress_credit', 0.))
            proximity = decision.get('absolute_lower_bound', decision.get('base_delta', 0.)) / decision.get('evidence_scale', 1.)
            priority = (order, -gain / max(1, needed), -proximity, -decision['quality'], child)
            jobs.append((priority, child, parents, needed_ids, needed, regime_cost))
        return jobs

    def demand_affordable(tree, identifier, *, parents=None):
        nonlocal cohort_rejections
        from .incremental import neighboring_trees
        from .search_budget import completion_demand, record_scheduling_decision
        tasks = []
        for _, child, _, needed_ids, _, regime_cost in decision_feedback_jobs():
            for key in needed_ids:
                tasks.append((('parameters', key), len(neighboring_trees(cache[key][3], config.parameter_perturbation))
                              * (2 + int(config.required_execution_interval is not None))))
            if regime_cost:
                tasks.append((('regime', child), regime_cost))
        for key in robustness_checked:
            if key not in cross_regime_checked and cache[key][1] and config.cross_regime_elites:
                tasks.append((('regime', key), 1))
        cycles = ({k: max(0, n - cycle_budget.calls_by_child.get(k, 0))
                   for k, n in cycle_budget.reservations.items()} if cycle_budget else {})
        parents = tuple(sorted(p for p in (proposal_parents.get(identifier, ()) if parents is None else parents)
                               if p in cache and p not in robustness_checked))
        state = (backtest_budget.used, backtest_budget.preparation_used, backtest_budget.limit,
                 backtest_budget.total_limit, tuple(sorted(tasks)), tuple(sorted(cycles.items())),
                 config.pending_state_validation_limit)

        def estimate():
            cohort_tasks = list(tasks)
            if tree is not None:
                # The same union as admission, before assigning parent credit.
                cohort = {identifier: tree, **{p: cache[p][3] for p in parents}}
                for key, node in cohort.items():
                    cohort_tasks.append((('parameters', key), len(neighboring_trees(node, config.parameter_perturbation))
                                         * (2 + int(config.required_execution_interval is not None))))
                if config.cross_regime_elites:
                    cohort_tasks.append((('regime', identifier), 1))
                cohort_tasks.append((('base', identifier), base_account_calls))
            demand = completion_demand(cohort_tasks, cycle_remaining=cycles,
                                       pending_calls=config.pending_state_validation_limit)
            required = demand['total_calls'] + (base_account_calls if tree is None else 0)
            affordable = backtest_budget.can_afford(required)
            return {'candidate_id': identifier, 'used': backtest_budget.used,
                    'remaining': backtest_budget.limit - backtest_budget.used,
                    'total_remaining': (backtest_budget.total_limit - backtest_budget.used - backtest_budget.preparation_used
                                        if backtest_budget.total_limit is not None else None),
                    'required_calls': required, 'affordable': affordable, 'demand': demand,
                    'reason': 'complete_cohort_affordable' if affordable else 'whole_cohort_or_pending_demand_unaffordable'}

        decision, fresh = demand_cache.check(state, (identifier, parents), estimate)
        if fresh:
            reserve_decisions.append(decision)
            record_scheduling_decision(stage_data, decision)
        if not decision['affordable'] and tree is not None:
            cohort_rejections += 1
        return decision['affordable']

    def affordable_frontier(choices, mates, parent):
        if not config.demand_feedback_reserve:
            return choices
        result = {}
        for operation, trees in choices.items():
            for tree in trees:
                identifier = expression_hash(tree)
                mate = mates.get((operation, identifier)) if operation.endswith('crossover') else None
                parents = [parent.expression_id] + ([mate.expression_id] if mate is not None else [])
                if demand_affordable(tree, identifier, parents=parents):
                    result.setdefault(operation, []).append(tree)
        return result

    def tail_state():
        return (evaluations, backtest_budget.used, backtest_budget.preparation_used,
                tuple(sorted(robustness_checked)), tuple(sorted(cross_regime_checked)),
                tuple(sorted(variation_feedback.pending)),
                tuple(sorted(cycle_budget.reservations.items())) if cycle_budget else ())

    def close_tail_generation(generation, before, rejections_before, started):
        nonlocal tail_stop_reason
        if not config.demand_feedback_reserve:
            return False
        from time import perf_counter_ns
        stopped = tail_stagnation.observe(before, tail_state(),
                                         budget_rejected=cohort_rejections > rejections_before)
        tail_generation_checks.append({'generation': generation,
            'new_evaluations': evaluations - before[0], 'cost_rejections': cohort_rejections - rejections_before,
            'stagnant_generations': tail_stagnation.stagnant, 'elapsed_ns': perf_counter_ns() - started})
        if stopped:
            tail_stop_reason = 'bounded_unaffordable_cohort_stagnation'
        return stopped

    def complete_decision_feedback(log, *, final=False):
        nonlocal learning_allowance
        from .incremental import neighboring_trees
        from .research import exploration_niche, exploration_platform
        learning_allowance = learning_hard_cap if final or (cycle_budget and cycle_budget.reservations) else learning_soft_cap
        jobs = decision_feedback_jobs()
        checked_before = len(robustness_checked)
        for _, child, parents, needed_ids, needed, regime_cost in sorted(jobs):
            decision = parameter_decisions[child]
            purpose = decision['purpose']
            # Earlier jobs can have certified a shared parent. Recompute the
            # whole-cohort estimate before reserving another check.
            needed_ids = [k for k in needed_ids if k not in robustness_checked]
            needed = sum(len(neighboring_trees(cache[k][3], config.parameter_perturbation))
                         * (2 + int(config.required_execution_interval is not None)) for k in needed_ids)
            if not needed_ids:
                refresh_feedback([], log)
                continue
            probe = log['generation'], exploration_niche(
                Candidate(cache[child][3], child, base_scores[child][0], False, (), cache[child][5]), diagnostics)[0]
            if purpose == 'learning_probe' and probe in learning_probes and not decision.get('reserved_cycle'):
                decision['deferred'] = 'probe_niche_already_sampled_this_generation'
                continue
            final_reserve = final_pending_reserve()
            if (not backtest_budget.can_afford(needed + regime_cost + pending_regime_calls(child) + final_reserve)
                    or (cycle_budget and child not in cycle_budget.reservations
                        and not cycle_budget.can_spend_unreserved(needed + regime_cost + pending_regime_calls(child)))):
                decision['deferred'] = 'whole_cohort_exceeds_remaining_real_budget'
                continue
            learning = purpose != 'admission'
            if learning and exploration_parameter_backtests + needed > learning_allowance:
                decision['deferred'] = 'bounded_learning_allowance'
                continue
            before = backtest_budget.used
            for identifier in needed_ids:
                score, eligible, reasons, tree, _, direction = cache[identifier]
                candidate = Candidate(tree, identifier, base_scores[identifier][0], eligible, reasons, direction)
                apply_training_parameter_stability([candidate], log, exploration_checks=learning,
                                                   feedback_checks=learning)
                if identifier in robustness_checked:
                    diagnostics[identifier]['training_parameter_stability']['decision_purpose'] = purpose
                refresh_feedback([], log)
                if child in robustness_checked and exploration_platform(diagnostics[child], config)['status'] == 'failed':
                    break
            if purpose == 'learning_probe':
                learning_probes.add(probe)
            parameter_tasks.append({'child': child, 'purpose': purpose, 'generation': log['generation'],
                                    'mechanism': probe[1],
                                    'completion': final, 'estimated_calls': needed,
                                    'actual_calls': backtest_budget.used - before, 'needed_ids': needed_ids})
        log['decision_parameter_checks'] = len(robustness_checked) - checked_before
        log['learning_parameter_calls'] = exploration_parameter_backtests
        log['learning_budget_borrowed'] = max(0, exploration_parameter_backtests - learning_soft_cap)
        log['feedback_pending_after_completion'] = len(variation_feedback.pending)

    def complete_pending_feedback(log, *, final=False):
        """Close affordable positive-quality comparisons, including archived children."""
        if not batched:
            return
        if config.decision_value_parameter_checks:
            return complete_decision_feedback(log, final=final)
        from .research import exploration_platform
        from .incremental import neighboring_trees
        pending = list(variation_feedback.pending.values())
        def priority(row):
            ready = all(p in robustness_checked for p in row["parents"])
            q = _objective_value(diagnostics.get(row["child"], {}).get("exploration_score", [None])[0])
            return not ready, -q, row["child"]
        for row in sorted(pending, key=priority):
            child = row["child"]
            if child not in variation_feedback.pending:
                continue
            needed_ids = [k for k in dict.fromkeys([child, *row["parents"]])
                          if k in cache and k not in robustness_checked]
            needed = sum(len(neighboring_trees(cache[k][3], config.parameter_perturbation))
                         * (2 + int(config.required_execution_interval is not None)) for k in needed_ids)
            if not backtest_budget.can_afford(needed):
                log["feedback_queue_budget_deferred"] = log.get("feedback_queue_budget_deferred", 0) + 1
                continue
            if exploration_parameter_backtests + needed > config.exploration_parameter_backtest_budget:
                log["feedback_queue_parameter_budget_deferred"] = log.get("feedback_queue_parameter_budget_deferred", 0) + 1
                continue
            for identifier in dict.fromkeys([child, *row["parents"]]):
                if identifier not in cache or identifier in robustness_checked:
                    continue
                score, eligible, reasons, tree, _, direction = cache[identifier]
                candidate = Candidate(tree, identifier, base_scores[identifier][0], eligible, reasons, direction)
                apply_training_parameter_stability([candidate], log, exploration_checks=True, feedback_checks=True)
                refresh_feedback([], log)
                # A failed child needs no further parent neighborhood replay.
                if child not in variation_feedback.pending:
                    break
                if exploration_platform(diagnostics[child], config)["status"] == "failed":
                    break
        log["feedback_pending_after_completion"] = len(variation_feedback.pending)

    def next_batch_affordable(generation):
        nonlocal current, exploratory_current
        if base_affordable():
            return True
        if not config.demand_feedback_reserve:
            return False
        # Reclaim only after completing committed work. Merely observing an
        # empty variation queue cannot release unchecked admission cohorts.
        before = backtest_budget.used
        checked_before = set(robustness_checked)
        pending_ids = tuple(variation_feedback.pending)
        closure = {'generation': generation, 'phase': 'demand_reserve_completion'}
        complete_pending_feedback(closure, final=True)
        if backtest_budget.used != before:
            items = {c.expression_id: c for c in (*current, *exploratory_current)}
            for identifier in set(pending_ids) | (robustness_checked - checked_before):
                if identifier in cache:
                    score, eligible, reasons, tree, _, direction = cache[identifier]
                    items[identifier] = Candidate(tree, identifier, score, eligible, reasons, direction)
            current = tuple(select_layered(items.values(), closure))
            exploratory_current = select_exploratory(items.values(), population_size)
            refresh_feedback([], closure)
            closure['backtest_budget'] = backtest_budget.report()
            reserve_closures.append(closure)
            # No extra generation/parent quota is created by draining evidence.
            for key in ('parameter_stability_backtests', 'parameter_stability_candidates'):
                logs[-1][key] = logs[-1].get(key, 0) + closure.get(key, 0)
            logs[-1]['cumulative_parameter_stability_candidates'] = len(robustness_checked)
            logs[-1]['cumulative_parameter_stability_backtests'] = (
                logs[-1].get('cumulative_parameter_stability_backtests', 0)
                + closure.get('parameter_stability_backtests', 0))
            logs[-1]['backtest_budget'] = backtest_budget.report()
        return base_affordable()

    def merge_batch_logs(batches):
        combined = dict(batches[-1])
        additive = ("attempted_trees", "unique_evaluations", "cache_hits", "parameter_stability_candidates",
                    "parameter_stability_backtests", "exploration_parameter_checks", "context_exploration_proposals",
                    "temporal_exploration_proposals", "random_exploration_proposals", "similarity_rejections",
                    "parameter_check_budget_deferred", "regime_check_budget_deferred",
                    "decision_parameter_checks", "batch_shortfall", "scheduled_proposals", "unfilled_breeding_slots",
                    "random_control_proposals", "pair_discovery_proposals", "batch_elapsed_ns")
        for key in additive:
            if any(key in b for b in batches):
                combined[key] = sum(b.get(key, 0) for b in batches)
        for key in ("mutation_statistics", "invalid_reasons", "effective_variation"):
            counts = Counter()
            for batch in batches:
                counts.update(batch.get(key, {}))
            combined[key] = dict(counts)
        combined["variation_lineage"] = [row for b in batches for row in b.get("variation_lineage", [])]
        combined["feedback_batches"] = [{k: b[k] for k in (
            "batch_index", "batch_size", "unique_evaluations", "cumulative_evaluations", "backtest_budget",
            "feedback_pending_after_completion", "exploration_parameter_checks") if k in b} for b in batches]
        combined.pop("batch_index", None)
        combined.pop("batch_size", None)
        combined["completed_batches"] = len(batches)
        return combined

    def log_research(log, current):
        nonlocal best_checked_quality, stagnant_generations
        if config.adaptive_variation and genetic_search:
            checked_quality = max((_objective_value(c.score[0]) for c in elite_pool), default=float("-inf"))
            best_checked_quality = max(best_checked_quality, checked_quality)
            new_ids = {c.expression_id for c in elite_pool} - seen_robust_elites
            seen_robust_elites.update(new_ids)
            log["new_robust_elites"] = len(new_ids)
            log["robust_elite_yield"] = len(new_ids) / max(1, log["unique_evaluations"])
            if new_ids:
                stagnant_generations = 0
            elif log["generation"] > 0 and log.get("last_batch", True):
                stagnant_generations += 1
            log["best_checked_quality"] = best_checked_quality if np.isfinite(best_checked_quality) else None
            log["stagnant_generations"] = stagnant_generations
            log["early_stop"] = stagnant_generations >= config.early_stop_patience
        log["cumulative_evaluations"] = evaluations
        if backtest_budget is not None:
            log["backtest_budget"] = backtest_budget.report()
            log["backtest_budget_stopped"] = not base_affordable()
        if evaluation_budget is not None:
            log["evaluation_budget"] = evaluation_budget
            log["evaluation_budget_exhausted"] = evaluations >= evaluation_budget
        if config.mechanism_context_templates or config.legal_variation:
            log["evaluated_position_patterns"] = len({d["position_membership_id"] for d in diagnostics.values()
                                                       if "position_membership_id" in d})
            log["context_candidates_evaluated"] = sum(context_roles(v[3]) is not None for v in cache.values())
        if _value(config, "intraday_daily_features", False):
            usage = Counter(field for entry in cache.values()
                            for field in required_fields(entry[3]) & PATH_FIELDS)
            log["intraday_field_usage"] = dict(sorted(usage.items()))
            log["intraday_candidates_evaluated"] = sum(
                bool(required_fields(entry[3]) & PATH_FIELDS) for entry in cache.values())
        log["cumulative_parameter_stability_candidates"] = len(robustness_checked)
        log["cumulative_parameter_stability_backtests"] = sum(
            entry.get("parameter_stability_backtests", 0) for entry in logs
        ) + log.get("parameter_stability_backtests", 0) + baseline_report.get("log", {}).get(
            "parameter_stability_backtests", 0)
        log["selected_eligible_population"] = sum(c.eligible for c in current)
        if config.behavior_diversity:
            from .research import behavior_buckets
            log["behavior_cells"] = len(behavior_buckets(current, diagnostics, _cost_key))

    if config.baseline_guided_search:
        from .baselines import fixed_baselines
        fixed = fixed_baselines(config)
        if evaluation_budget is not None and (evaluation_budget < len(fixed)
                or (evaluation_budget == len(fixed) and config.search_strategy != "baseline")):
            raise ValueError("search_evaluation_budget must cover every fixed baseline and leave discovery budget")
        stage_data.baseline_evidence.clear()
        stage_data.baseline_evidence.update(ready=False, fixed_ids={expression_hash(t) for t in fixed}, accounts=[],
                                           comparison_accounts={})
        if config.temporal_state_selection:
            stage_data.baseline_evidence["temporal_context"] = train_context
        if config.behavior_account_search:
            backtest_budget.preparing = True
        _, fixed_items, fixed_log = evaluate_pool(fixed, -1)
        if len(fixed_items) != len(fixed):
            raise ValueError("not every predeclared baseline could be evaluated")
        select_layered(fixed_items, fixed_log, check_all=True)
        if config.behavior_account_search:
            backtest_budget.preparing = False
        fixed_checked = tuple(Candidate(cache[i][3], i, cache[i][0], cache[i][1], cache[i][2], cache[i][5])
                              for i in stage_data.baseline_evidence["fixed_ids"]
                              if i in robustness_checked and (not config.cross_regime_elites or i in cross_regime_checked)
                              and cache[i][1])
        stage_data.baseline_evidence["accounts"] = [
            {"tree": c.tree, "expression_id": c.expression_id, "direction": c.direction,
             "score": c.score, "returns": stage_data.selection_evidence[c.expression_id][0]}
            for c in sorted(fixed_checked, key=_cost_key)]
        stage_data.baseline_evidence["ready"] = True
        baseline_report = {"predeclared_count": len(fixed), "fully_checked_pass_count": len(fixed_checked),
            "training_only": True, "log": fixed_log,
            "records": [{"expression_id": c.expression_id, "ast": asdict(c.tree), "direction": c.direction,
                         "score": list(cache[c.expression_id][0]),
                         "passed": c.expression_id in {item.expression_id for item in fixed_checked},
                         "reasons": list(cache[c.expression_id][2]),
                         "parameter_checked": c.expression_id in robustness_checked,
                         "regime_checked": c.expression_id in cross_regime_checked}
                        for c in sorted(fixed_items, key=lambda c: c.expression_id)]}
        if config.baseline_comparison_mode == "valid_accounts":
            baseline_report["valid_comparison_count"] = len(stage_data.baseline_evidence["comparison_accounts"])
            baseline_report["comparison_bank"] = [{"expression_id": a["expression_id"],
                "ast": asdict(a["tree"]), "direction": a["direction"], "score": list(a["score"])}
                for a in sorted(stage_data.baseline_evidence["comparison_accounts"].values(), key=lambda a: a["expression_id"])]
        # Population is seeded from this training-only bank, including rejected
        # structures as exploratory parents. No historical winner is inserted.
        supplied = [c.tree for c in sorted(fixed_items, key=lambda c: (
            not cache[c.expression_id][1], -_objective_value(cache[c.expression_id][0][0]), c.expression_id))]
        if progress_callback is not None:
            progress_callback({**fixed_log, "cumulative_evaluations": evaluations, "phase": "fixed_baselines"})
    baseline_preparation = False
    initial_mechanisms = []
    initial_prior = []
    if config.matched_template_prior:
        template_prior = matched_template_plan(config, stage_data.baseline_evidence["fixed_ids"])
        for source, tree in template_prior:
            identifier = expression_hash(tree)
            initial_prior.append(tree)
            template_prior_ids.add(identifier)
            proposal_sources[identifier] = source
            if source == "pair_discovery":
                pair_proposals.append(identifier)
    if config.matched_template_prior:
        valid_prior, exploratory_prior, prior_log = fill(initial_prior, 0, size=len(initial_prior))
        if evaluated_prior_ids != [expression_hash(tree) for tree in initial_prior]:
            raise ValueError("search budget could not evaluate the full precommitted template prior")
    if config.search_strategy == "random":
        supplied = control_random_batch(population_size - len(initial_prior))
    elif config.search_strategy == "baseline":
        supplied = []
    elif config.matched_template_prior:
        supplied = supplied[:population_size - len(initial_prior)]
    elif config.legal_variation:
        initial_mechanisms = fresh_mechanism_templates(config, cache, rng, exploration_slots)
        supplied = initial_mechanisms + supplied[:population_size - len(initial_mechanisms)]
    if config.enumerate_simple:
        from .economic_bank import simple_bank
        bank = list(simple_bank(search_terminals(config), config.windows))
        if not bank or len(bank) != population_size:
            raise ValueError("simple enumeration population must equal the full bank size")
        valid, exploratory, log = evaluate_pool(bank, 0)
        if evaluations != len(bank):
            raise ValueError("simple bank was not exhaustively evaluated")
    else:
        valid, exploratory, log = fill(supplied, 0, size=(
            0 if config.search_strategy == "baseline" else population_size - len(initial_prior)
        ))
    if config.matched_template_prior:
        valid = valid_prior + valid
        exploratory = exploratory_prior + exploratory
        for field in ("attempted_trees", "unique_evaluations", "cache_hits", "scheduled_proposals", "batch_shortfall"):
            log[field] += prior_log[field]
        log["invalid_reasons"] = dict(Counter(prior_log["invalid_reasons"]) + Counter(log["invalid_reasons"]))
        log["eligible_population"] = len(valid)
    if config.legal_variation and genetic_search:
        log["initial_mechanism_proposals"] = len(initial_mechanisms) + sum(
            source == "mechanism_template" for source, _ in template_prior
        )
    if config.decision_value_parameter_checks and config.search_strategy != "baseline":
        complete_pending_feedback(log)
    if config.layered_elites:
        current = select_layered(exploratory, log)
    else:
        exploratory = apply_training_parameter_stability(exploratory, log)
        valid = [candidate for candidate in exploratory if candidate.eligible]
        current = diverse_select(exploratory, population_size) if cost_mode else select_population(valid, population_size)
    exploratory_current = select_exploratory(exploratory, population_size)
    log_research(log, current)
    logs.append(log)
    if progress_callback is not None:
        progress_callback(dict(log))
    if cost_mode:
        print(f"generation 0: evaluations={evaluations}, eligible={sum(c.eligible for c in current)}/{population_size}", flush=True)
    batch_width = 1 if cycle_budget else min(population_size, config.feedback_batch_size or population_size)
    batch_sizes = tuple(min(batch_width, population_size - i) for i in range(0, population_size, batch_width))
    reserve_feedback = batched
    if config.search_strategy == "random":
        # Only the retained/checking pool uses outcomes. Every new proposal
        # is an independent grammar draw, without breeding or parent credit.
        for generation in range(1, generations):
            if (evaluation_budget is not None and evaluations >= evaluation_budget) or not next_batch_affordable(generation):
                break
            batch_logs = []
            log_offset = len(logs)
            for batch_index, batch_size in enumerate(batch_sizes):
                if (evaluation_budget is not None and evaluations >= evaluation_budget) or not next_batch_affordable(generation):
                    break
                offspring = control_random_batch(batch_size)
                if not offspring:
                    break
                _, proposals, log = fill(offspring, generation, size=len(offspring))
                log.update(batch_index=batch_index, batch_size=batch_size,
                           last_batch=batch_index == len(batch_sizes) - 1,
                           random_control_proposals=len(offspring), variation_lineage=[], parent_uses={})
                complete_pending_feedback(log)
                merged = {c.expression_id: c for c in (*current, *proposals)}
                current = tuple(select_layered(merged.values(), log))
                exploratory_current = select_exploratory((*exploratory_current, *proposals), population_size)
                log_research(log, current)
                logs.append(log)
                batch_logs.append(log)
                if progress_callback is not None:
                    progress_callback(dict(log))
                print(f"random batch generation {generation}: evaluations={evaluations}, "
                      f"eligible={sum(c.eligible for c in current)}/{population_size}", flush=True)
                if control_formation_stop:
                    break
            if not batch_logs:
                break
            if batched:
                logs[log_offset:] = [merge_batch_logs(batch_logs)]
            if control_formation_stop:
                break
    for generation in (range(1, generations) if genetic_search else ()):
        if (evaluation_budget is not None and evaluations >= evaluation_budget) or not next_batch_affordable(generation):
            break
        last_scheduled_generation = generation
        from time import perf_counter_ns
        generation_started = perf_counter_ns()
        generation_tail_state = tail_state() if config.demand_feedback_reserve else None
        generation_rejections = cohort_rejections
        batch_logs = []
        log_offset = len(logs)
        parent_uses, family_uses = Counter(), Counter()
        parent_pool_uses = Counter()
        parent_quality_uses = Counter()
        progress_before = {k for k, v in variation_feedback.outcomes.items() if v.get('productive') or v.get('progress')} if frontier is not None else set()
        discovery_used = 0
        for batch_index, batch_size in enumerate(batch_sizes):
            if (evaluation_budget is not None and evaluations >= evaluation_budget) or not next_batch_affordable(generation):
                break
            batch_started = perf_counter_ns() if config.demand_feedback_reserve else None
            variation_config = adaptive_search_config(config, stagnant_generations)
            generation_immigrants = min(population_size - 1, max(1, int(np.ceil(
                population_size * variation_config.exploration_fraction))))
            batch_start = sum(batch_sizes[:batch_index])
            immigrant_slots = ((batch_start + batch_size) * generation_immigrants // population_size
                               - batch_start * generation_immigrants // population_size)
            reserve_parent_ids = set()
            if cycle_budget is not None:
                from .research import research_parent_class, parent_family
                available = (*elite_pool, *niche_archive.active(generation))
                for c in available:
                    if (research_parent_class(c, diagnostics, config) == "research"
                            and parent_uses[c.expression_id] < config.exploration_parent_use_limit
                            and family_uses[parent_family(c, diagnostics)] < config.exploration_parent_use_limit):
                        choices, _ = frontier.plan(c, [c], set(cache) | rejected_formula_ids, 'local')
                        if choices:
                            reserve_parent_ids.add(c.expression_id)
                cycle_budget.active = bool(reserve_parent_ids)
                if cycle_budget.due():
                    immigrant_slots = 0
                elif backtest_budget.calls_by_category.get('random_exploration', 0) < .2 * backtest_budget.used:
                    immigrant_slots = 1
            parents = current if current else exploratory_current
            offspring: list[Node] = []
            variation_statistics = Counter()
            context_slots = 0
            temporal_slots = 0
            lineage = []
            known_position_patterns = {r["position_membership_id"] for r in diagnostics.values()
                                       if r.get("position_membership_id")}
            if config.layered_elites:
                fresh = set()
                pair_slots = 0
                if (immigrant_slots and pair_queue
                        and sum(pair_calls.values()) + base_account_calls <= pair_call_cap
                        and (cycle_budget is None or cycle_budget.can_spend_unreserved(base_account_calls))):
                    while pair_queue:
                        tree = pair_queue.pop(0)
                        identifier = expression_hash(tree)
                        if identifier in cache or identifier in rejected_formula_ids:
                            continue
                        offspring.append(tree)
                        fresh.add(identifier)
                        pair_proposals.append(identifier)
                        proposal_sources[identifier] = "pair_discovery"
                        pair_slots = 1
                        break
                need_contexts = len(offspring) < immigrant_slots or not pair_slots
                if config.matched_template_prior:
                    contexts = []
                elif config.legal_variation and need_contexts:
                    contexts = fresh_mechanism_templates(config, cache, rng, max(1, immigrant_slots // 2))
                elif not config.legal_variation and need_contexts:
                    contexts = [t for t in context_templates(config) if expression_hash(t) not in cache]
                    rng.shuffle(contexts)
                    contexts = contexts[:max(1, immigrant_slots // 2)]
                else:
                    contexts = []
                if not immigrant_slots:
                    contexts = []
                for tree in contexts:
                    if len(offspring) >= immigrant_slots:
                        break
                    try:
                        _semantic_valid(tree, config)
                    except ValueError:
                        continue
                    fresh.add(expression_hash(tree))
                    offspring.append(tree)
                    context_slots += int(context_roles(tree) is not None)
                    temporal_slots += int(temporal_roles(tree) is not None)
                for _ in range(max_attempts):
                    if len(offspring) >= immigrant_slots:
                        break
                    tree = _random_tree(rng, config)
                    try:
                        _semantic_valid(tree, config)
                    except ValueError:
                        continue
                    identifier = expression_hash(tree)
                    if identifier not in cache and identifier not in fresh:
                        fresh.add(identifier)
                        offspring.append(tree)
                    if len(offspring) == immigrant_slots:
                        break
                if len(offspring) < immigrant_slots:
                    if frontier is None:
                        raise SearchFormationError("could not reserve fresh exploration formula budget")
                    variation_statistics['scheduled_immigrant_shortfall'] = immigrant_slots - len(offspring)
                actual_immigrants = len(offspring)
            proposal_attempts = 0
            while len(offspring) < batch_size and proposal_attempts < max_attempts:
                proposal_attempts += 1
                def choose_parent():
                    pool = parents
                    if config.layered_elites:
                        pool = exploration_pool if rng.random() < variation_config.exploration_fraction else elite_pool
                        pool = pool or parents
                    evidence = diagnostics if pool is elite_pool else None
                    if config.temporal_state_selection:
                        from .research import training_order
                        contenders = [pool[int(i)] for i in rng.integers(0, len(pool), size=max(2, config.tournament_size))]
                        legacy = training_order(contenders, diagnostics, config)[0]
                        return parent_tournament_winner(contenders, diagnostics,
                                                        evidence is not None and config.parent_block_rank, legacy)
                    return (research_parent(pool, evidence) if config.behavior_diversity
                            else _tournament(pool, rng, config, evidence))
                if niche_archive is not None:
                    from .research import exploration_parent, exploration_niche, parent_family

                    def choose_niche_parent(reserved=None, allowed=None):
                        active = niche_archive.active(generation)
                        prefer_exploration = rng.random() < variation_config.exploration_fraction
                        pool = active if prefer_exploration else elite_pool
                        def available(items):
                            return [c for c in items if (allowed is None or c.expression_id in allowed)
                                    and parent_uses[c.expression_id] < config.exploration_parent_use_limit
                                    and family_uses[parent_family(c, diagnostics)] + int(
                                        reserved is not None and parent_family(c, diagnostics) == reserved
                                    ) < config.exploration_parent_use_limit]
                        preferred = available(pool)
                        fallback = available((*elite_pool, *active))
                        if config.separate_research_parent_pools:
                            fallback = research_breeding_pool(fallback, diagnostics, config, elite_ids=elite_archive,
                                repair_uses=parent_pool_uses["repair"])
                            allowed_ids = {c.expression_id for c in fallback}
                            pool = [c for c in preferred if c.expression_id in allowed_ids] or fallback
                        else:
                            pool = preferred or fallback
                        if not pool:
                            return None
                        if config.exploration_incremental_pareto:
                            from .research import supported_exploration
                            exploration = supported_exploration(
                                [c for c in pool if c.expression_id not in elite_archive], diagnostics, config)
                            pool = [c for c in pool if c.expression_id in elite_archive] + exploration
                        if not pool:
                            return None
                        # Choose an available niche before its training tournament.
                        cells = {}
                        for c in pool:
                            key = ("elite",) if c.expression_id in elite_archive else exploration_niche(c, diagnostics)
                            cells.setdefault(key, []).append(c)
                        keys = sorted(cells)
                        if config.exploration_opportunity_protection and not config.exploration_robust_selection:
                            priority = {k: min((niche_archive.opportunity_priority(c, generation, parent_uses)
                                                for c in cells[k] if c.expression_id not in elite_archive
                                                and niche_archive.opportunity_priority(c, generation, parent_uses) is not None),
                                               default=None) for k in keys}
                            measured = [v for v in priority.values() if v is not None]
                            if measured:
                                keys = [k for k in keys if priority[k] == min(measured)]
                        key = keys[int(rng.integers(len(keys)))]
                        bucket = cells[key]
                        if key != ("elite",):
                            return exploration_parent(bucket, diagnostics, config, rng, archive=niche_archive,
                                                      generation=generation, pending=parent_uses)
                        contenders = [bucket[int(i)] for i in rng.integers(0, len(bucket), size=max(2, config.tournament_size))]
                        from .research import training_order
                        return parent_tournament_winner(contenders, diagnostics, config.parent_block_rank,
                                                        training_order(contenders, diagnostics, config)[0])

                    fresh_plan = None
                    fresh_mates = {}
                    if frontier is not None:
                        excluded = set(cache) | rejected_formula_ids | {expression_hash(t) for t in offspring}
                        discovery_limit = max(1, int(np.ceil((population_size - generation_immigrants)
                                                             * config.mechanism_discovery_fraction)))
                        candidates = sorted({c.expression_id: c for c in (*elite_pool, *niche_archive.active(generation))
                            if parent_uses[c.expression_id] < config.exploration_parent_use_limit
                            and family_uses[parent_family(c, diagnostics)] < config.exploration_parent_use_limit}.values(),
                            key=lambda c: c.expression_id)
                        if config.separate_research_parent_pools:
                            candidates = research_breeding_pool(candidates, diagnostics, config,
                                elite_ids=elite_archive, repair_uses=parent_pool_uses["repair"], prefer_research=False)
                        if cycle_budget is not None and cycle_budget.due():
                            candidates = [c for c in candidates if c.expression_id in reserve_parent_ids]
                        channels = ['local']
                        if discovery_used < discovery_limit:
                            channels = (['discovery', 'local'] if (frontier_stale_generations >= config.stagnation_patience
                                        or rng.random() < config.mechanism_discovery_fraction)
                                        else ['local', 'discovery'])
                        plans = {}
                        for channel in channels:
                            for candidate in candidates:
                                partners = [p for p in candidates if p.expression_id == candidate.expression_id
                                    or family_uses[parent_family(p, diagnostics)] + int(
                                        parent_family(p, diagnostics) == parent_family(candidate, diagnostics))
                                        < config.exploration_parent_use_limit]
                                choices, mates = frontier.plan(candidate, partners, excluded, channel)
                                choices = affordable_frontier(choices, mates, candidate)
                                if choices:
                                    plans[candidate.expression_id] = choices, mates
                            if plans:
                                break
                        if not plans:
                            variation_statistics['fresh_frontier_exhausted'] += 1
                            break
                        parent_a = choose_niche_parent(allowed=set(plans))
                        if parent_a is not None:
                            fresh_plan, fresh_mates = plans[parent_a.expression_id]
                    else:
                        parent_a = choose_niche_parent()
                    if parent_a is None:
                        if frontier is not None:
                            variation_statistics['fresh_parent_quota_exhausted'] += 1
                            break
                        offspring.append(fresh_random_tree(set(cache) | {expression_hash(t) for t in offspring})
                                         if variation_feedback is not None else _random_tree(rng, config))
                        variation_statistics["parent_quota_immigrants"] += 1
                        continue
                    parent_b = (parent_a if frontier is not None else
                                choose_niche_parent(parent_family(parent_a, diagnostics)) or parent_a)
                else:
                    parent_a = choose_parent()
                    parent_b = choose_parent()
                if config.legal_variation:
                    detail = {}
                    guidance = None
                    if variation_feedback is not None:
                        from .research import exploration_niche
                        guidance = {"exclude_ids": set(cache) | rejected_formula_ids | {expression_hash(t) for t in offspring},
                                    "failure_type": exploration_niche(parent_a, diagnostics)[1],
                                    "feedback": variation_feedback}
                        if config.route_aware_variation_feedback:
                            from .baselines import feedback_route
                            guidance["qualification_route"] = feedback_route(diagnostics.get(parent_a.expression_id, {}), config)
                        if config.variation_decision_credit:
                            guidance.update(generation=generation, batch_index=batch_index)
                        if config.semantic_local_variation:
                            discovery_limit = max(1, int(np.ceil((population_size - generation_immigrants)
                                                                * config.mechanism_discovery_fraction)))
                            discovery = (discovery_used < discovery_limit
                                         and rng.random() < config.mechanism_discovery_fraction)
                            guidance["variation_channel"] = "discovery" if discovery else "local"
                        if frontier is not None:
                            guidance.update(fresh_choices=fresh_plan, fresh_mates=fresh_mates,
                                            variation_channel=channel)
                    tree = _variation(parent_a.tree, parent_b.tree, rng, variation_config, variation_statistics, detail,
                                      **({"guidance": guidance} if guidance is not None else {}))
                    if detail.get("operation") == "no_fresh_legal_edit":
                        if config.semantic_local_variation:
                            variation_statistics["exhausted_requested_channel"] += 1
                            continue
                        # No parent receives credit for a random replacement.
                        offspring.append(fresh_random_tree(guidance["exclude_ids"]))
                        variation_statistics["diagnostic_fresh_immigrants"] += 1
                        continue
                    if frontier is not None and detail.get('partner_id'):
                        parent_b = next(p for p in candidates if p.expression_id == detail['partner_id'])
                    contributors = [parent_a]
                    if detail.get("contributing_parents") == 2 and parent_b.expression_id != parent_a.expression_id:
                        contributors.append(parent_b)
                    child_id = expression_hash(tree)
                    if (config.demand_feedback_reserve and child_id not in cache
                            and not demand_affordable(tree, child_id,
                                parents=[c.expression_id for c in contributors])):
                        variation_statistics['unaffordable_cohort_before_parent_credit'] += 1
                        continue
                    contributor_classes = []
                    if config.separate_research_parent_pools:
                        from .research import breeding_parent_class
                        contributor_classes = [breeding_parent_class(c, diagnostics, config, elite_archive)
                                               for c in contributors]
                        repair_limit = config.research_parent_repair_capacity * config.exploration_parent_use_limit
                        if ("excluded" in contributor_classes or parent_pool_uses["repair"]
                                + contributor_classes.count("repair") > repair_limit):
                            variation_statistics["repair_breeding_quota_rejections"] += 1
                            continue
                        parent_pool_uses.update(contributor_classes)
                    if config.complete_state_coverage_preflight:
                        from .research import absolute_training_quality
                        qualities = [absolute_training_quality(diagnostics.get(c.expression_id, {}), config)
                                     for c in contributors]
                        parent_quality_uses.update("missing" if q is None else "positive" if q > 0
                                                   else "nonpositive" for q in qualities)
                    if detail.get("variation_channel") == "discovery":
                        discovery_used += 1
                    if niche_archive is not None:
                        for contributor in contributors:
                            parent_uses[contributor.expression_id] += 1
                            family_uses[parent_family(contributor, diagnostics)] += 1
                    child_id = expression_hash(tree)
                    if cycle_budget is not None and cycle_budget.due():
                        from .incremental import neighboring_trees
                        needed = len(neighboring_trees(tree, config.parameter_perturbation)) * (
                            2 + int(config.required_execution_interval is not None))
                        if child_id in cache or child_id in rejected_formula_ids:
                            variation_statistics['cycle_cached_edit'] += 1
                            continue
                        if (exploration_parameter_backtests + needed > learning_hard_cap
                                or not cycle_budget.reserve(child_id, base_account_calls + needed + int(config.cross_regime_elites))):
                            cycle_budget.release_reasons.append('whole_cohort_or_learning_cap_unaffordable')
                            cycle_budget.active = False
                    lineage.append({**detail, "parents": [c.expression_id for c in contributors],
                        "child": child_id, "ast_changed": child_id != parent_a.expression_id,
                        "proposal_index": len(offspring), "batch_index": batch_index,
                        "cached_before_proposal": child_id in cache or child_id in rejected_formula_ids})
                    if config.separate_research_parent_pools:
                        lineage[-1]["parent_pool_classes"] = contributor_classes
                        if config.route_aware_parent_budget:
                            from .research import parent_budget_evidence
                            evidence = [parent_budget_evidence(diagnostics[c.expression_id], config) for c in contributors]
                            if any(kind in {"research", "elite"} and not e["main_budget_eligible"]
                                   for kind, e in zip(contributor_classes, evidence)):
                                raise RuntimeError("main parent budget used without novelty/route evidence")
                            lineage[-1]["parent_budget_evidence"] = evidence
                    if config.complete_state_coverage_preflight:
                        lineage[-1]["parent_absolute_qualities"] = qualities
                    offspring.append(tree)
                elif config.structured_mutation:
                    offspring.append(_variation(parent_a.tree, parent_b.tree, rng, variation_config, variation_statistics))
                else:
                    offspring.append(_variation(parent_a.tree, parent_b.tree, rng, config))
            if not offspring:
                if config.scheduled_discovery_continuation:
                    empty_scheduled_batches.append({"generation": generation, "batch_index": batch_index,
                        "scheduled_slots": batch_size, "immigrant_slots": immigrant_slots,
                        "mutation_statistics": dict(variation_statistics), "search_calls_used": backtest_budget.used,
                        **({'batch_elapsed_ns': perf_counter_ns() - batch_started}
                           if config.demand_feedback_reserve else {})})
                    continue
                break
            for row in lineage:
                proposal_sources[row["child"]] = ("mechanism_discovery" if row.get("variation_channel") == "discovery"
                                                  else "parent_variation")
                proposal_parents[row['child']] = tuple(row['parents'])
            offspring_valid, offspring_exploratory, log = fill(
                offspring, generation, size=len(offspring) if batched else None)
            if batched:
                log.update(batch_index=batch_index, batch_size=batch_size,
                           last_batch=batch_index == len(batch_sizes) - 1,
                           discovery_variations=discovery_used)
                if frontier is not None:
                    log['unfilled_breeding_slots'] = batch_size - len(offspring)
            if config.structured_mutation:
                log["mutation_statistics"] = dict(variation_statistics)
            if config.legal_variation:
                first_proposals = {}
                for index, tree in enumerate(offspring):
                    first_proposals.setdefault(expression_hash(tree), index)
                novel_patterns = set()
                novel_children = set()
                # Immigrants can establish a pattern first too. Mutation does not
                # get opportunity credit for an alias of that earlier proposal.
                for tree in offspring:
                    child = expression_hash(tree)
                    pattern = diagnostics.get(child, {}).get("position_membership_id")
                    if child not in cache or not pattern:
                        continue
                    if pattern not in known_position_patterns and pattern not in novel_patterns:
                        novel_children.add(child)
                    novel_patterns.add(pattern)
                for row in lineage:
                    child = row["child"]
                    row["evaluated"] = child in cache or child in rejected_formula_ids
                    row["first_evaluation"] = (row["evaluated"] and not row["cached_before_proposal"]
                                               and first_proposals[child] == row["proposal_index"])
                    child_record = diagnostics.get(child, {})
                    child_pattern = child_record.get("position_membership_id")
                    row["position_novel"] = child in novel_children if child_pattern else None
                    parent_pattern = diagnostics.get(row["parents"][0], {}).get("position_membership_id")
                    row["position_changed"] = (child_pattern != parent_pattern if child_pattern and parent_pattern else None)
                    child_quality = child_record.get("exploration_score", child_record.get("score", (None,)))
                    parent_record = diagnostics.get(row["parents"][0], {})
                    parent_quality = parent_record.get("exploration_score", parent_record.get("score", (None,)))
                    row["quality_change"] = (float(child_quality[0] - parent_quality[0]) if
                        child_quality[0] is not None and parent_quality[0] is not None
                        and np.isfinite(child_quality[0]) and np.isfinite(parent_quality[0]) else None)
                    row["effective_offspring"] = bool(row["first_evaluation"] and row["ast_changed"]
                        and child in novel_children
                        and child_record.get("exploration_validity_passed") is True
                        and all(diagnostics.get(p, {}).get("position_membership_id") for p in row["parents"]))
                if niche_archive is not None:
                    niche_archive.record_lineage(lineage)
                log["variation_lineage"] = lineage
                log["effective_variation"] = {"proposals": len(lineage),
                    "ast_changes": sum(row["ast_changed"] for row in lineage),
                    "first_evaluations": sum(row["first_evaluation"] for row in lineage),
                    "position_measurements": sum(row["position_changed"] is not None for row in lineage),
                    "position_changes": sum(row["position_changed"] is True for row in lineage)}
                log["effective_variation"]["effective_offspring"] = sum(row["effective_offspring"] for row in lineage)
                log["parent_uses"] = dict(sorted(parent_uses.items()))
                log["parent_family_uses"] = dict(sorted(family_uses.items()))
                if config.complete_state_coverage_preflight:
                    log["parent_quality_uses"] = dict(parent_quality_uses)
                if config.separate_research_parent_pools:
                    log["parent_pool_uses"] = dict(parent_pool_uses)
                    log["repair_parent_use_limit"] = (config.research_parent_repair_capacity
                                                       * config.exploration_parent_use_limit)
            if config.layered_elites:
                log["random_exploration_proposals"] = ((actual_immigrants if frontier is not None else immigrant_slots)
                                                       - context_slots - temporal_slots - pair_slots)
                if config.pair_discovery_budget_fraction:
                    log["pair_discovery_proposals"] = pair_slots
                if config.legal_variation:
                    log["temporal_exploration_proposals"] = temporal_slots
                if config.mechanism_context_templates:
                    log["context_exploration_proposals"] = context_slots
            if config.adaptive_variation:
                log["variation_schedule"] = {
                    "mutation_probability": variation_config.mutation_probability,
                    "crossover_probability": variation_config.crossover_probability,
                    "copy_probability": variation_config.copy_probability,
                    "mutation_weights": list(variation_config.mutation_weights),
                    "exploration_fraction": variation_config.exploration_fraction,
                }
            if batched:
                refresh_feedback(lineage, log)
                complete_pending_feedback(log)
            if cost_mode:
                merged = {c.expression_id: c for c in (*current, *offspring_exploratory)}
                if config.layered_elites:
                    merged_valid = tuple(select_layered(merged.values(), log))
                else:
                    merged = {
                        candidate.expression_id: candidate
                        for candidate in apply_training_parameter_stability(merged.values(), log)
                    }
                    merged_valid = tuple(diverse_select(merged.values(), population_size))
            else:
                merged_valid = select_population(tuple(current) + tuple(offspring_valid), population_size)
            merged_exploratory = select_exploratory(tuple(exploratory_current) + tuple(offspring_exploratory), population_size)
            current = merged_valid
            refresh_feedback(lineage, log)
            if cycle_budget is not None:
                from .research import exploration_platform
                for child in list(cycle_budget.reservations):
                    record = diagnostics.get(child, {})
                    if child not in variation_feedback.pending:
                        outcome = variation_feedback.outcomes.get(child, {})
                        cycle_budget.finish(child, outcome.get('status', 'not_evaluated'))
                    elif exploration_platform(record, config)['status'] in {'passed', 'not_applicable', 'failed'}:
                        cycle_budget.finish(child, 'parameter_cohort_complete')
                log['research_cycle_budget'] = cycle_budget.report()
            if cost_mode and _value(config, "family_diversity", False):
                log["family_population"] = dict(Counter(
                    "+".join(sorted(expression_families(c.tree))) for c in current))
            exploratory_current = merged_exploratory
            log_research(log, current)
            if config.demand_feedback_reserve:
                log['batch_elapsed_ns'] = perf_counter_ns() - batch_started
            logs.append(log)
            batch_logs.append(log)
            if progress_callback is not None:
                progress_callback(dict(log))
            if cost_mode:
                print(f"generation {generation}: evaluations={evaluations}, eligible={sum(c.eligible for c in current)}/{population_size}", flush=True)
            if log.get("early_stop"):
                print(f"early stop: checked elite quality unchanged for {stagnant_generations} generations", flush=True)
                break
        if close_tail_generation(generation, generation_tail_state, generation_rejections, generation_started):
            if batched and batch_logs:
                logs[log_offset:] = [merge_batch_logs(batch_logs)]
            break
        if not batch_logs:
            if config.scheduled_discovery_continuation:
                continue  # Later declared generations reset parent quotas; never refill a failed edit.
            break
        if batched:
            logs[log_offset:] = [merge_batch_logs(batch_logs)]
        if frontier is not None:
            progress_after = {k for k, v in variation_feedback.outcomes.items() if v.get('productive') or v.get('progress')}
            frontier_stale_generations = 0 if progress_after - progress_before else frontier_stale_generations + 1
            logs[-1]['frontier_stale_generations'] = frontier_stale_generations
        if logs[-1].get("early_stop"):
            break

    completion_log = {}
    if batched and config.search_strategy != "baseline":
        completion_ids = tuple(variation_feedback.pending)
        completion_log = {"generation": logs[-1]["generation"], "phase": "feedback_completion"}
        complete_pending_feedback(completion_log, final=True)
        if config.decision_value_parameter_checks:
            completion_ids = tuple(set(completion_ids) | {t['child'] for t in parameter_tasks
                                                         if t['purpose'] == 'admission'})
        # Completed evidence still has to pass the normal elite admission path.
        items = {c.expression_id: c for c in current}
        for identifier in completion_ids:
            if identifier in cache:
                score, eligible, reasons, tree, _, direction = cache[identifier]
                items[identifier] = Candidate(tree, identifier, score, eligible, reasons, direction)
        current = select_layered(items.values(), completion_log)
        refresh_feedback([], completion_log)
        completion_log["backtest_budget"] = backtest_budget.report()
        logs[-1]["feedback_completion"] = completion_log
        # Keep the established cumulative counters inclusive of final closure.
        logs[-1]["cumulative_parameter_stability_candidates"] = len(robustness_checked)
        logs[-1]["cumulative_parameter_stability_backtests"] += completion_log.get("parameter_stability_backtests", 0)
        logs[-1]["parameter_stability_backtests"] += completion_log.get("parameter_stability_backtests", 0)
        logs[-1]["parameter_stability_candidates"] += completion_log.get("parameter_stability_candidates", 0)
        logs[-1]["backtest_budget"] = backtest_budget.report()
        logs[-1]["diagnostic_variation_feedback"] = variation_feedback.report()
    current = tuple(c for c in (elite_pool if config.layered_elites else current) if c.eligible)
    archive_report = None
    if getattr(config, "nominate_checked_archive", False):
        last_ids = {member.expression_id for member in current}
        pool = sorted(nomination_archive.values(), key=_cost_key)
        selection = {}
        if config.quality_diversity_elites and pool:
            pool, selection = quality_select(pool, len(pool))
        current = tuple(pool)
        archive_report = {
            "first_checked_generation": first_checked_generation,
            "last_elite_ids": sorted(last_ids),
            "recovered_ids": sorted({member.expression_id for member in current} - last_ids),
            "selection": selection,
        }
        if selection:
            # Shadow ranking for the same checked pool, with no feedback into search.
            objectives = [
                replace(member, score=(member.score[0], selection[member.expression_id]["novelty"],
                                       member.score[1], member.score[2]))
                for member in current
            ]
            archive_report["pareto_fronts"] = [
                [member.expression_id for member in sorted(front, key=_cost_key)]
                for front in nondominated_sort(objectives)
            ]
    if config.baseline_guided_search:
        # Keep the simpler checked representatives in the independent evidence
        # bank even if diversity/capacity removes them from breeding slots.
        current = tuple(sorted({c.expression_id: c for c in (*fixed_checked, *current)}.values(), key=_cost_key))
    if config.temporal_state_selection:
        from .research import training_order
        current, _ = quality_select(current, len(current))
        current = tuple(training_order(current, diagnostics, config))
    # A separate, training-ranked queue. It never enters elite_pool or breeding.
    pending_candidates = []
    pending_audit = {"limit": config.pending_state_validation_limit, "considered": [],
                     "selected": [], "certified": False, "ranking_feedback": False}
    if config.pending_state_validation_limit:
        from .temporal import pending_state_evidence, pending_regime_evidence
        from .cost_fitness import training_regime_check
        certified_ids = {c.expression_id for c in current}
        proposals = [Candidate(row[3], identifier, row[0], False, row[2], row[5])
                     for identifier, row in cache.items() if identifier not in certified_ids
                     and pending_state_evidence(diagnostics.get(identifier, {}), row[2], row[0], config)]
        # Freeze capacity BEFORE any additional state check; no refill on failure.
        proposals = sorted(proposals, key=_cost_key)[:config.pending_state_validation_limit]
        for candidate in proposals:
            identifier = candidate.expression_id
            pending_audit["considered"].append(identifier)
            if backtest_budget is not None and not backtest_budget.can_afford(1):
                diagnostics[identifier]["pending_state_validation"] = {"status": "budget_deferred", "certified": False}
                continue
            try:
                before_pending = (backtest_budget.used + backtest_budget.preparation_used
                                  if backtest_budget is not None and config.raw_account_reuse else None)
                with backtest_category("pending_state_risk_checks", candidate_id=identifier):
                    detail = training_regime_check(cache[identifier][4], stage_data, config,
                                                  candidate.direction, train_context)
                actual = (backtest_budget.used + backtest_budget.preparation_used - before_pending
                          if before_pending is not None else 1)
                diagnostics[identifier]["training_backtest_calls"] = diagnostics[identifier].get("training_backtest_calls", 0) + actual
                accepted = pending_regime_evidence(detail)
            except ValueError as exc:
                detail, accepted = {"status": "invalid", "reasons": [str(exc)]}, False
            diagnostics[identifier]["pending_state_validation"] = {
                "status": "awaiting_independent_validation" if accepted else "risk_rejected",
                "certified": False, "risk_check": detail}
            if accepted:
                pending_candidates.append(candidate)
                pending_audit["selected"].append(identifier)
        if backtest_budget is not None:
            logs[-1]["backtest_budget"] = backtest_budget.report()
    retained_values = {
        candidate.expression_id: values_by_id[candidate.expression_id]
        for candidate in (*current, *pending_candidates)
        if candidate.expression_id in values_by_id
    }
    research = {"pending_state_validation": pending_audit}
    if archive_report is not None:
        research["checked_archive"] = archive_report
    if cycle_budget is not None:
        for child in list(cycle_budget.reservations):
            cycle_budget.finish(child, 'incomplete_at_search_end')
        cycle_report = cycle_budget.report()
        outcomes = {k: variation_feedback.outcomes.get(k, {}) for k in cycle_budget.outcomes}
        cycle_report.update(
            complete_feedback=sum(v.get('status') in {'measured', 'absolute_measured'} for v in outcomes.values()),
            progress_records=sum(bool(v.get('progress')) for v in outcomes.values()),
            productive_records=sum(bool(v.get('productive')) for v in outcomes.values()),
            productive_per_100_real_search_calls=(100 * sum(bool(v.get('productive')) for v in outcomes.values())
                                                   / backtest_budget.used if backtest_budget.used else 0.),
            real_search_calls=backtest_budget.used,
            incomplete_cohorts=sum(v['status'] == 'incomplete_at_search_end' for v in cycle_budget.outcomes.values()))
        research['research_cycle_budget'] = cycle_report
    if config.complete_state_coverage_preflight:
        research["parent_quality_uses"] = dict(sum((Counter(log.get("parent_quality_uses", {}))
                                                    for log in logs), Counter()))
    if config.separate_research_parent_pools:
        research["parent_pool_policy"] = {
            "training_only": True, "research_first": True,
            "repair_archive_limit": config.research_parent_repair_capacity,
            "repair_uses_per_generation": config.research_parent_repair_capacity * config.exploration_parent_use_limit,
            "actual_parent_uses": dict(sum((Counter(log.get("parent_pool_uses", {})) for log in logs), Counter())),
            "independent_discovery_channel_unchanged": True,
            "research_credit_is_certification": False,
            "route_aware_parent_budget": config.route_aware_parent_budget,
            **({"main_requires_measured_low_library_similarity": True,
                "replacement_requires_positive_dual_base_bound": True,
                "absolute_parameter_stability_unchanged": True,
                "repair_reason_contributions": dict(Counter(reason for log in logs
                    for row in log.get("variation_lineage", []) for kind, evidence in zip(
                        row.get("parent_pool_classes", []), row.get("parent_budget_evidence", []))
                    if kind == "repair" for reason in evidence["reasons"]))}
               if config.route_aware_parent_budget else {})}
    research["search_strategy"] = {
        "name": config.search_strategy,
        "breeding_enabled": genetic_search,
        "proposal_sampler": "existing constrained random-tree grammar" if proposal_rng is not None else
                            "predeclared fixed baselines only" if not genetic_search else "genetic",
        "proposal_rng_independent_of_selection": proposal_rng is not None,
        "proposal_draws": control_draws,
        "unique_control_proposals": len(control_proposals),
        "proposal_expression_ids": control_proposals,
        "formation_stop": control_formation_stop,
        "stop_reason": ("fixed_bank_complete" if config.search_strategy == "baseline" else
                        tail_stop_reason if tail_stop_reason else
                        "base_evaluation_safety_cap" if evaluation_budget is not None and evaluations >= evaluation_budget else
                        "backtest_budget_or_admission_reserve" if not base_affordable() else
                        "checked_elite_stagnation" if config.scheduled_discovery_continuation and logs[-1].get("early_stop") else
                        control_formation_stop or ("generation_ceiling" if config.scheduled_discovery_continuation
                                                  else "generation_or_structural_limit")),
        "generation_ceiling": generations,
        "admission_checks": "shared base fitness, parameter, regime and diversity checks",
        "baseline_does_not_fill_unused_budget": config.search_strategy == "baseline",
    }
    if config.scheduled_discovery_continuation:
        research["scheduled_discovery"] = {"enabled": True,
            "last_scheduled_generation": last_scheduled_generation,
            "empty_batches": empty_scheduled_batches, "empty_batch_count": len(empty_scheduled_batches),
            "failed_edits_randomly_refilled": False, "parent_credit_for_independent_proposals": False}
    if config.pair_discovery_budget_fraction:
        research["pair_discovery"] = {"fraction": config.pair_discovery_budget_fraction,
            "base_account_call_cap": pair_call_cap, "actual_base_account_calls": sum(pair_calls.values()),
            "calls_by_expression": pair_calls, "proposal_expression_ids": pair_proposals,
            "untried_templates": len(pair_queue), "parents_required": False,
            "neighbor_and_state_calls": "shared bounded admission/learning budgets; outside this base-account subcap",
            "failed_edits_randomly_refilled": False, "certification_gates_unchanged": True}
    if config.matched_template_prior:
        research["matched_template_prior"] = {
            "proposals": [{"source": source, "expression_id": expression_hash(tree), "ast": asdict(tree)}
                          for source, tree in template_prior],
            "evaluated_expression_ids": evaluated_prior_ids,
        }
    if config.matched_template_prior or proposal_rng is not None:
        research["proposal_sources"] = dict(proposal_sources)
    if config.baseline_guided_search:
        research["baseline_search"] = baseline_report
    if config.temporal_robust_objective:
        research["temporal_robust_objective"] = {
            "training_only": True, "primary_units": "annualized_sharpe",
            "normalization": "sqrt(365) / each full training account's daily volatility",
            "aggregation": "min of dual-account lower quartiles across states and quarters",
            "penalties_applied_after_envelope": True,
            "cell_min_days": config.temporal_state_min_days,
            "min_blocks_per_state": config.temporal_state_min_blocks,
            "outcomes": dict(Counter(d.get("temporal_state", {}).get("admission_status", "unchecked")
                                     for d in diagnostics.values())),
            "certification": "shared search/oracle state gate; unknowns only in bounded exploration",
            "independent_test": False,
            **({"primary_units": "global annualized net Sharpe; conditional lower bound excluded",
                "state_pareto_objective": "conditional mean relative to same quarter, in Sharpe units",
                "loss_evidence": "joint quarter-stratified calendar max-t plus unchanged material-loss cap",
                "certification_requires_positive_time_bound": True}
               if config.state_risk_separation else {}),
        }
    if niche_archive is not None:
        research["exploration_policy"] = {
            "incremental_pareto": config.exploration_incremental_pareto,
            "parameter_platform_selection": config.exploration_robust_selection,
            "exploration_parameter_backtest_budget": config.exploration_parameter_backtest_budget,
            "exploration_parameter_backtests": exploration_parameter_backtests,
            "repair_capacity": config.exploration_repair_capacity,
            "opportunity_order": "within_supported_Pareto_front" if config.exploration_robust_selection else "legacy",
            "objectives": (["absolute_robust_quality", "min_dual_paired_mean_lower_bound", "temporal_state"]
                           if config.exploration_incremental_pareto else ["legacy_quality_then_time_then_increment"]),
            "comparison_classes": ["fixed_baseline", "incremental_child", "independent_discovery"],
            "opportunity_protection": config.exploration_opportunity_protection,
            "base_lifetime": config.exploration_candidate_lifetime,
            "maximum_age": config.exploration_max_age,
            "minimum_effective_offspring": config.exploration_min_effective_offspring,
            "effective_offspring": "first attributed evaluation with a globally new measured position family",
            "evaluation_budget": evaluation_budget,
            "budget_counts": "base fitness calls including invalid attempts; parameter/account replays reported separately",
            "training_only": True, "admission_gate_unchanged": True,
        }
    if variation_feedback is not None:
        research["diagnostic_variation"] = variation_feedback.report()
    if backtest_budget is not None:
        research["backtest_budget"] = backtest_budget.report()
    if config.demand_feedback_reserve:
        research['demand_feedback_reserve'] = {'enabled': True, 'cache_discount': False,
            'pending_capacity_reserved': config.pending_state_validation_limit,
            'default_fixed_reserve': config.feedback_completion_reserve,
            'decisions': reserve_decisions, 'completion_phases': reserve_closures,
            'tail_policy': {'version': 'bounded_cohort_tail_v1', 'patience_full_generations': config.stagnation_patience,
                            'grammar_exhaustion_proved': False, 'generation_checks': tail_generation_checks,
                            **demand_cache.report()}}
    if batched:
        research["feedback_schedule"] = {
            "batch_size": batch_width, "population": population_size,
            "age_and_parent_quotas_unit": "full generation", "completion_reserve": config.feedback_completion_reserve,
            "base_evaluation_safety_cap": evaluation_budget,
            "pending_at_end": len(variation_feedback.pending), "completion": completion_log,
            "stop_reason": tail_stop_reason or ("base_evaluation_safety_cap" if evaluation_budget is not None and evaluations >= evaluation_budget
                            else "backtest_budget_or_feedback_reserve" if not base_affordable()
                            else research["search_strategy"]["stop_reason"]),
        }
    if config.semantic_local_variation:
        research["semantic_variation"] = {
            "discovery_fraction_of_parent_variation": config.mechanism_discovery_fraction,
            "confirmation_pairs": [sorted(p) for p in sorted(_CONFIRMATION_PAIRS, key=lambda p: sorted(p))],
            "role_changing_edits": "separate bounded discovery channel",
            "rank_alias_rejections": sum("rank_alias_of" in d for d in diagnostics.values()),
        }
    if frontier is not None:
        research['fresh_edit_frontier'] = frontier.report()
        research['fresh_edit_frontier'].update(stagnation_generation_threshold=config.stagnation_patience,
                                               stale_generations=frontier_stale_generations,
                                               discovery_quota_unchanged=True)
    if config.decision_value_parameter_checks:
        research['decision_parameter_schedule'] = {
            'training_only': True, 'learning_soft_limit': learning_soft_cap,
            'learning_hard_limit': learning_hard_cap, 'learning_fraction': config.parameter_learning_fraction,
            'learning_calls': exploration_parameter_backtests,
            'borrowed_completion_calls': max(0, exploration_parameter_backtests - learning_soft_cap),
            'probe_limit': 'one per mechanism niche per full generation',
            'tasks': parameter_tasks, 'latest_decisions': parameter_decisions,
            'base_evidence_is_parameter_pass': False,
        }
    if config.quality_diversity_elites:
        research["quality_diversity"] = {
            "objectives": (["stability_adjusted_quality", "temporal_state", "return_novelty"]
                           if config.temporal_state_selection else ["stability_adjusted_quality", "return_novelty"]),
            "library_ids": sorted(library_evidence), "generations": selection_history,
        }
    if config.cross_regime_elites and config.chronological_search:
        research["cross_regime_selection"] = {
            "selection_access": False, "training_stage": asdict(stage_data.stage),
            "regime_thresholds_from_training": train_context["thresholds"],
            "checked_candidates": len(cross_regime_checked),
            **({"coverage_preflight": state_coverage,
                "outcomes": dict(Counter(d.get("cross_regime_selection", {}).get("status", "unchecked")
                                         for d in diagnostics.values())),
                "unverified_exploration_capacity": config.state_evidence_exploration_capacity}
               if config.state_evidence_selection else {}),
        }
    elif config.cross_regime_elites:
        research["cross_regime_selection"] = {
            "selection_stage": "2025", "final_test_stage": "2026",
            "selection_fingerprint": selection_data.fingerprint,
            "selection_accounting_fingerprint": selection_data.audit["accounting_fingerprint"],
            "regime_thresholds_from_2024": train_context["thresholds"],
            "checked_candidates": len(cross_regime_checked),
        }
    if config.dsr_diagnostics:
        from .research import dsr_report
        research["dsr"] = dsr_report(diagnostics, config.dsr_effective_trials, evaluations)
    if config.behavior_diversity:
        from .research import BEHAVIOR_BINS, behavior_cell
        research["behavior_bins"] = BEHAVIOR_BINS
        research["final_cells"] = {c.expression_id: behavior_cell(diagnostics.get(c.expression_id, {}).get("behavior", {})) for c in current}
    # Enrich lineage parents/source once the full proposal maps are final.
    for identifier, record in diagnostics.items():
        if not isinstance(record, dict):
            continue
        lineage_record = record.setdefault("lineage", {"expression_hash": identifier})
        if proposal_sources.get(identifier):
            lineage_record["origin"] = proposal_sources[identifier]
        if proposal_parents.get(identifier):
            lineage_record["parents"] = list(proposal_parents[identifier])
    return SearchResult(tuple(current), tuple(logs), evaluations, retained_values,
                        dict(_value(stage_data, "fitness_diagnostics", {})), research,
                        tuple(pending_candidates), tuple(attempt_events))


__all__ = [
    "Candidate", "CandidateInvalidError", "SearchResult", "SearchFormationError", "nondominated_sort",
    "crowding_distance", "select_population", "select_exploratory", "search",
]
