"""Predeclared simple structures and paired training-account improvement.

Legacy anchors require full admission; valid-account comparisons do not. This
compares two independent factor accounts, not an optimized factor portfolio.
"""
from dataclasses import asdict

import numpy as np
import pandas as pd

from .daily_intraday.expression import Node, expression_hash
from .daily_intraday.features import configured_external_fields, configured_path_fields


def fixed_baselines(config):
    if config.fixed_baseline_bank == "pressure_response_v1":
        from .pressure_response import research_bank
        return tuple(research_bank().values())
    from .evolution import search_terminals
    daily = {"return_1d", "range_relative", "body_relative", "volume_relative_20", "taker_base_ratio"}
    fields = sorted(search_terminals(config) if config.behavior_account_search else
                    (daily | configured_path_fields(config) | configured_external_fields(config))
                    & search_terminals(config))
    return tuple(tree for field in fields for tree in (
        Node(field), *(Node("rolling_mean_available", (Node(field),), window=w) for w in config.windows)))


def mean_evidence(returns, *, lags=10, z=1.0):
    """Conservative Bartlett HAC mean uncertainty, in daily return units."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("mean evidence requires complete finite daily returns")
    if type(lags) is not int or lags < 1 or not np.isfinite(z) or z <= 0:
        raise ValueError("invalid mean uncertainty parameters")
    centered = x - x.mean()
    variance = float(np.mean(centered ** 2))
    long_run = variance
    for lag in range(1, min(lags, len(x) - 1) + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / len(x))
        long_run += 2 * (1 - lag / (lags + 1)) * covariance
    se = float(np.sqrt(max(variance, long_run, 0.0) / len(x)))
    return {"daily_mean": float(x.mean()), "standard_error": se,
            "lower_bound": float(x.mean() - z * se), "days": len(x), "hac_lags": lags}


def paired_improvement(candidate_returns, baseline_returns, config):
    if (not isinstance(candidate_returns, pd.Series) or not isinstance(baseline_returns, pd.Series)
            or not candidate_returns.index.equals(baseline_returns.index)
            or candidate_returns.index.has_duplicates):
        raise ValueError("paired factor accounts must have exactly matching daily dates")
    if len(candidate_returns) < config.min_overlap_days:
        raise ValueError("insufficient paired accounting days")
    delta = candidate_returns - baseline_returns
    evidence = mean_evidence(delta, lags=config.net_hac_lags, z=config.net_lcb_z)
    sigma = float(candidate_returns.std(ddof=0))
    evidence.update(minimum_daily_improvement=config.baseline_min_daily_improvement,
                    passed=evidence["lower_bound"] > config.baseline_min_daily_improvement,
                    paired_account=True, portfolio_optimization=False)
    evidence["sharpe_units"] = (float(np.sqrt(365) *
        (evidence["lower_bound"] - config.baseline_min_daily_improvement) / sigma) if sigma > 1e-12 else 0.0)
    return evidence


def choose_anchor(tree, accounts):
    from .evolution import _economic_groups, terminal_fields
    fields = terminal_fields(tree)
    exact = [a for a in accounts if terminal_fields(a["tree"]) == fields]
    matching = exact or [a for a in accounts if any(
        fields | terminal_fields(a["tree"]) <= group for group in _economic_groups())]
    # Strongest fully checked compatible baseline; never choose a weak parent
    # to make a child look better. This ordering uses training evidence only.
    return min(matching, key=lambda a: (-a["score"][0], a["expression_id"])) if matching else None


def register_comparison(tree, dual, data, config, direction):
    """Keep certified fixed accounts independently of their elite eligibility."""
    bank = data.baseline_evidence
    identifier = expression_hash(tree)
    if (config.baseline_comparison_mode != "valid_accounts" or bank.get("ready")
            or identifier not in bank.get("fixed_ids", set())):
        return
    funded, trading = (dual[k]["returns"] for k in ("all_costs", "trading_net"))
    if (not isinstance(funded.index, pd.DatetimeIndex) or funded.index.has_duplicates
            or not funded.index.equals(trading.index) or len(funded) < config.min_overlap_days
            or not funded.index.equals(pd.date_range(funded.index[0], funded.index[-1]))):
        raise ValueError("comparison accounts need matching complete dates")
    conservative = min(mean_evidence(r, lags=config.net_hac_lags,
                                      z=config.net_lcb_z)["lower_bound"] for r in (funded, trading))
    from .cost_fitness import cost_profile
    bank.setdefault("comparison_accounts", {})[identifier] = {
        "tree": tree, "expression_id": identifier, "direction": direction,
        "score": (conservative,), "returns": funded.copy(), "trading_returns": trading.copy(),
        "profile": asdict(cost_profile(config, direction)),
        **({"positions": dual["all_costs"]["positions"]} if config.separate_parameter_evidence else {})}


def qualification_evidence(tree, dual, data, config, incremental, reference_comparisons=()):
    """Freeze a route from measured training behavior, never formula names or OOS."""
    identifier = expression_hash(tree)
    if identifier in data.baseline_evidence.get("fixed_ids", set()):
        return {"route": "fixed_baseline", "increment_required": False, "status": "frozen"}
    from .selection import trading_similarity
    accounts = data.baseline_evidence.get("comparison_accounts", {})
    if not data.baseline_evidence.get("ready") or not accounts:
        raise ValueError("qualification route requires a frozen nonempty comparison bank")
    rows = []
    for key, account in sorted(accounts.items()):
        for scenario, baseline in (("all_costs", account["returns"]),
                                   ("trading_net", account["trading_returns"])):
            if not dual[scenario]["returns"].index.equals(baseline.index):
                raise ValueError("qualification accounts need identical training calendars")
            if account.get("positions") is None or dual[scenario].get("positions") is None:
                raise ValueError("qualification route requires measured positions")
            if not baseline.notna().all():
                raise ValueError("qualification reference contains missing returns")
            if float(baseline.std(ddof=0)) <= 1e-12:
                # A certified flat/cash account has no defined correlation and
                # cannot itself establish behavioral novelty or duplication.
                continue
            comparison = trading_similarity(dual[scenario]["returns"], baseline,
                dual[scenario]["positions"], account["positions"], config)
            rows.append({"reference_id": key, "scenario": scenario, **comparison})
    rows.extend({"source": "factor_library", **r} for r in reference_comparisons)
    if not rows:
        raise ValueError("qualification route has no informative behavioral comparisons")
    replacement = any(r["too_similar"] for r in rows)
    if replacement and not incremental.get("anchor"):
        raise ValueError("similar structure has no certified frozen replacement anchor")
    return {"route": "replacement" if replacement else "independent",
        "increment_required": replacement, "status": "frozen", "comparisons": rows,
        "return_correlation_limit": config.return_correlation_limit,
        "position_overlap_limit": config.position_overlap_limit,
        "negative_correlation_policy": "complementary, as in trading_similarity",
        "training_only": True, "validation_feedback": False}


def requires_increment(entry):
    """Legacy banks retain their delta tests; new routes must be explicit."""
    route = entry.get("qualification")
    if route is None:
        return bool(entry.get("anchor"))
    if route.get("status") != "frozen" or route.get("route") not in {"fixed_baseline", "replacement", "independent"}:
        raise ValueError("invalid frozen qualification route")
    required = route["route"] == "replacement"
    if bool(route.get("increment_required")) != required or (required and not entry.get("anchor")):
        raise ValueError("qualification route conflicts with frozen increment requirement")
    return required


def comparison_spec(tree, bank):
    from .evolution import context_roles
    roles = context_roles(tree)
    signal = roles[0] if roles else tree
    anchor = choose_anchor(signal, list(bank.get("comparison_accounts", {}).values()))
    return {"mode": "simple_anchor" if anchor else "cash_discovery",
            "anchor_id": anchor["expression_id"] if anchor else None,
            "anchor_direction": anchor["direction"] if anchor else None,
            "accounting_period": {"start": str(anchor["returns"].index[0].date()),
                                  "end": str(anchor["returns"].index[-1].date())} if anchor else None,
            "anchor_profile": dict(anchor["profile"]) if anchor and anchor.get("profile") else None,
            "selection_reason": "strongest valid compatible fixed account" if anchor else "no valid compatible account"}


def feedback_route(record, config):
    """Use the admission commitment, never infer independence from an AST/anchor."""
    if not config.route_aware_variation_feedback:
        return "legacy"
    qualification = record.get("qualification")
    if qualification is None:
        return "unverified"
    requires_increment({"qualification": qualification,
                        "anchor": record.get("baseline_incremental", {}).get("anchor")})
    return qualification["route"]


def behavior_account_identity(values, dual, data, config, direction):
    """Exact training ranks AND weighted accounts; membership signs are insufficient."""
    import hashlib
    import json
    from .evaluator import _frame_fingerprint
    from .cost_fitness import cost_profile
    if any(dual[k].get("positions") is None for k in ("all_costs", "trading_net")):
        raise ValueError("behavior identity requires complete weighted positions")
    ranks = values.loc[data.opens.index].where(data.eligible.reindex_like(values.loc[data.opens.index]))
    ranks = ranks.replace([np.inf, -np.inf], np.nan).rank(axis=1, method="average")
    payload = {"training": data.fingerprint, "accounting": data.audit.get("accounting_fingerprint"),
               "stage": [str(data.stage.start), str(data.stage.end)],
               "profile": asdict(cost_profile(config, direction)),
               "ranks": _frame_fingerprint(ranks),
               "eligibility": _frame_fingerprint(data.eligible.astype(float))}
    for k in ("all_costs", "trading_net"):
        payload[k] = {"positions": _frame_fingerprint(dual[k]["positions"]),
                      "returns": _frame_fingerprint(dual[k]["returns"].to_frame("return"))}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def deduplicate_behavior_bank(entries):
    """Choose representatives on training data before any independent outcomes.

    Distinct routes/anchor obligations remain distinct hypotheses. Sources retain
    every arm/formula commitment, including candidates replaced by the representative.
    """
    from .daily_intraday.expression import node_count
    from .cli import _tree
    groups = {}
    for key, entry in entries.items():
        identity = entry.get("behavior_account_id")
        obligation = (entry.get("qualification", {}).get("route"),
                      entry.get("anchor", {}).get("expression_id") if requires_increment(entry) else None)
        group = (identity, obligation) if identity else ("unmerged", key)
        groups.setdefault(group, []).append((key, entry))
    out, aliases = {}, {}
    for group in groups.values():
        representative, entry = min(group, key=lambda kv: (
            node_count(_tree(kv[1]["candidate"]["ast"])),
            -float(kv[1]["candidate"]["score"][0]), kv[0]))
        item = dict(entry)
        if entry.get("behavior_account_id"):
            item["source_candidates"] = [{"bank_key": key, "candidate": e["candidate"],
                                           "arms": e["arms"], "qualification": e.get("qualification"),
                                           "anchor": e.get("anchor")} for key, e in sorted(group)]
            item["arms"] = sorted({arm for _, e in group for arm in e["arms"]})
            item["representative_rule"] = "training only: shortest formula, then score, then frozen key"
        out[representative] = item
        aliases.update({key: representative for key, _ in group})
    return out, aliases


def remember_feedback_account(tree, dual, data, config, direction, *, parent_id=None):
    """Retain already certified training returns; never serialize these caches."""
    if not config.incremental_variation_feedback or tree is None or dual is None:
        return
    from .cost_fitness import cost_profile
    item = {"tree": tree, "profile": asdict(cost_profile(config, direction)),
            "fingerprint": data.audit.get("accounting_fingerprint"),
            "returns": {k: dual[k]["returns"].copy() for k in ("all_costs", "trading_net")}}
    cache = data.baseline_evidence.setdefault("feedback_accounts", {})
    if parent_id is None:
        cache.setdefault(expression_hash(tree), {}).update(item)
    else:
        cache.setdefault(parent_id, {}).setdefault("neighbors", {})[expression_hash(tree)] = item


def common_feedback_evidence(child_id, parent_ids, data, config, *, include_neighbors=True):
    """Compare entire measured parent/child platforms to the child's frozen anchor.

    Admission specifications are untouched. Baseline parents are evaluated
    against the same real account, including a measured self difference when
    they are the anchor. Missing or incompatible accounts never become zero.
    """
    from .evolution import context_roles, terminal_fields, _economic_groups
    diagnostics, bank = data.fitness_diagnostics, data.baseline_evidence
    spec = diagnostics.get(child_id, {}).get("baseline_incremental", {}).get("comparison_spec")
    route = feedback_route(diagnostics.get(child_id, {}), config)
    absolute = route in {"independent", "fixed_baseline"}
    if route == "unverified":
        return {"status": "pending", "reason": "missing frozen training qualification"}
    if not absolute and (not spec or spec.get("mode") != "simple_anchor"):
        return {"status": "independent_discovery", "training_only": True}
    anchor = bank.get("comparison_accounts", {}).get(spec.get("anchor_id")) if spec else None
    cache = bank.get("feedback_accounts", {})
    child = cache.get(child_id)
    if (not absolute and anchor is None) or child is None:
        return {"status": "pending", "reason": "missing certified common accounts"}
    if not child.get("profile") or not child.get("fingerprint"):
        return {"status": "pending", "reason": "missing certified accounting identity"}
    chosen = comparison_spec(child["tree"], bank) if not absolute else None
    if not absolute and any(chosen.get(k) != spec.get(k) for k in ("anchor_id", "anchor_direction", "anchor_profile", "accounting_period")):
        return {"status": "incomparable", "reason": "frozen strongest anchor no longer matches"}
    results = {}
    for identifier in (child_id, *parent_ids):
        item = cache.get(identifier)
        evidence = diagnostics.get(identifier, {}).get("training_parameter_stability")
        if item is None or (include_neighbors and evidence is None):
            return {"status": "pending", "reason": "unmeasured parameter platform"}
        if item.get("profile") != child.get("profile") or item.get("fingerprint") != child.get("fingerprint"):
            return {"status": "incomparable", "reason": "parent direction, costs or accounting data differ"}
        roles = context_roles(item["tree"])
        fields = terminal_fields(roles[0] if roles else item["tree"])
        anchor_fields = terminal_fields(anchor["tree"]) if not absolute else fields
        if not absolute and fields != anchor_fields and not any(fields | anchor_fields <= group for group in _economic_groups()):
            return {"status": "incomparable", "reason": "no compatible common mechanism"}
        samples = [item]
        if include_neighbors and evidence.get("applicable", True):
            variants = evidence.get("variants", [])
            neighbors = item.get("neighbors", {})
            if (not variants or evidence.get("all_absolute_neighbors_valid") is not True
                    or any(v["expression_id"] not in neighbors for v in variants)):
                return {"status": "pending", "reason": "incomplete certified neighborhood"}
            samples.extend(neighbors[v["expression_id"]] for v in variants)
        measurements = []
        try:
            for sample in samples:
                if sample["profile"] != child["profile"] or sample["fingerprint"] != child["fingerprint"]:
                    raise ValueError("neighbor changed direction, costs or accounting data")
                if absolute:
                    if any(not sample["returns"][k].index.equals(child["returns"][k].index)
                           for k in ("all_costs", "trading_net")):
                        raise ValueError("absolute feedback accounts have different calendars")
                    paired = {k: mean_evidence(sample["returns"][k], lags=config.net_hac_lags, z=config.net_lcb_z)
                              for k in ("all_costs", "trading_net")}
                else:
                    paired = {k: paired_improvement(sample["returns"][k], baseline, config)
                              for k, baseline in (("all_costs", anchor["returns"]),
                                                  ("trading_net", anchor["trading_returns"]))}
                measurements.append(paired)
        except ValueError as exc:
            return {"status": "incomparable", "reason": str(exc)}
        platforms = {k: min(measurements[0][k]["lower_bound"],
                           float(np.quantile([m[k]["lower_bound"] for m in measurements[1:]], .25)))
                     if len(measurements) > 1 else measurements[0][k]["lower_bound"]
                     for k in ("all_costs", "trading_net")}
        results[identifier] = {("absolute_lower_bound" if absolute else "delta"): min(platforms.values()), "accounts": platforms,
                              "scale": max(m[k]["standard_error"] for m in measurements for k in platforms)}
    return {"status": "absolute_measured" if absolute else "measured",
            "qualification_route": route, "comparison_spec": dict(spec) if spec else None, "platforms": results,
            "parameter_platform": include_neighbors,
            "training_only": True, "additional_backtests": 0}


def incremental_objective(tree, returns, data, config, score, *, anchor_id=None, frozen_spec=None,
                          dual=None, direction=None):
    bank = data.baseline_evidence
    identifier = expression_hash(tree)
    if (not config.baseline_guided_search or not bank.get("ready")
            or (anchor_id is None and frozen_spec is None and identifier in bank["fixed_ids"])):
        return score, (), {"kind": "fixed_baseline"} if config.baseline_guided_search else {}
    spec = None
    if config.baseline_comparison_mode == "valid_accounts":
        spec = frozen_spec if frozen_spec is not None else comparison_spec(tree, bank)
        if config.exploration_incremental_pareto:
            from .cost_fitness import cost_profile
            if direction not in (-1, 1):
                raise ValueError("incremental exploration requires a frozen direction")
            profile = asdict(cost_profile(config, direction))
            if frozen_spec is None:
                spec = {**spec, "candidate_profile": profile}
            elif spec.get("candidate_profile") != profile:
                raise ValueError("neighbor direction or cost rules differ from the frozen comparison")
        if spec["mode"] == "cash_discovery":
            return score, (), {"kind": "independent_discovery", "anchor": None,
                                "comparison_spec": dict(spec), "portfolio_optimization": False}
        if spec["mode"] != "simple_anchor" or not spec.get("anchor_id"):
            raise ValueError("invalid frozen comparison specification")
        anchor_id = spec["anchor_id"]
        accounts = list(bank.get("comparison_accounts", {}).values())
    else:
        accounts = bank["accounts"]
    anchor = (next((a for a in accounts if a["expression_id"] == anchor_id), None)
              if anchor_id is not None else choose_anchor(tree, accounts))
    if anchor is None:
        return (min(score[0], 0.0), *score[1:]), ("no fully checked compatible baseline",), {
            "kind": "incremental_child", "passed": False, "anchor": None}
    if config.exploration_incremental_pareto:
        if dual is None or direction not in (-1, 1):
            raise ValueError("incremental exploration requires both certified accounts and a frozen direction")
        if spec is None or spec.get("anchor_direction") != anchor["direction"]:
            raise ValueError("frozen comparison direction differs from the fixed account")
        if not anchor.get("profile") or spec.get("anchor_profile") != anchor["profile"]:
            raise ValueError("frozen fixed-account cost rules have changed")
        common_rules = lambda p: {k: v for k, v in p.items() if k != "factor_direction"}
        if common_rules(profile) != common_rules(anchor["profile"]):
            raise ValueError("candidate and fixed account use different execution or cost rules")
        funded, trading = (dual[k]["returns"] for k in ("all_costs", "trading_net"))
        if (not funded.index.equals(trading.index) or not funded.equals(returns)
                or not anchor["returns"].index.equals(anchor["trading_returns"].index)):
            raise ValueError("dual paired accounts must use the same funded ledger and daily dates")
        period = {"start": str(funded.index[0].date()), "end": str(funded.index[-1].date())}
        if spec.get("accounting_period") != period:
            raise ValueError("paired accounts differ from the frozen accounting period")
        accounts = {name: paired_improvement(dual[name]["returns"], baseline, config)
                    for name, baseline in (("all_costs", anchor["returns"]),
                                           ("trading_net", anchor["trading_returns"]))}
        weaker = min(accounts, key=lambda name: (accounts[name]["lower_bound"], name))
        evidence = {**accounts[weaker], "accounts": accounts, "weaker_account": weaker,
                    "lower_bound": min(a["lower_bound"] for a in accounts.values()),
                    "sharpe_units": min(a["sharpe_units"] for a in accounts.values()),
                    "passed": all(a["passed"] for a in accounts.values()),
                    "candidate_direction": direction, "accounting_period": period,
                    "dual_account": True}
    else:
        evidence = paired_improvement(returns, anchor["returns"], config)
    record = {"kind": "incremental_child", **evidence,
              "anchor": {"expression_id": anchor["expression_id"], "ast": asdict(anchor["tree"]),
                         "direction": anchor["direction"], "score": list(anchor["score"])}}
    if spec is not None:
        record["comparison_spec"] = dict(spec)
    if config.separate_parameter_evidence:
        # Keep both ledgers' delta evidence for Pareto/competitive replacement.
        # Route qualification applies the admission rule after behavior is known.
        return score, (), record
    # Baselines and children must retain the same primary quality estimand.
    # Delta is an admission condition and an additional lower-tail objective,
    # not a replacement that would compare parent quality with child excess.
    adjusted = (score[0] if evidence["passed"] else min(score[0], 0.0),
                min(score[1], evidence["sharpe_units"]), *score[2:])
    return adjusted, (
        () if evidence["passed"] else ("paired net improvement over fixed baseline is insufficient",)), record
