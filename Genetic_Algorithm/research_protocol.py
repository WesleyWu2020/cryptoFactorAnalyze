"""Fixed-baseline independent evidence or legacy feature-control experiments.

Baseline mode freezes candidate banks before independent promotion-account
tests. Past-only feature displacement remains an optional diagnostic.

Past-only block displacement is an empirical negative control, not an exact
permutation p-value: slow effects and nonstationarity can survive displacement.
No future feature rows, price randomization, circular feature wrap or 2026
access. Independent statistical resampling applies only to evaluation returns.
"""
from dataclasses import asdict, replace
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import read_verified_manifest, write_artifact
from .config import load_config
from .data import load_stage, _canonical_frame
from .daily_intraday.evaluator import evaluate_tree
from .daily_intraday.expression import Node, expression_hash
from .daily_intraday.features import configured_path_fields, stage_fields
from .evolution import search, Candidate, _cost_key
from .walk_forward import (fold_schedule, chronological_training_stages,
    _chronological_runtime_hashes, _chronological_source_snapshot, _require_search_history,
    _candidate_commitment, _screen_chronological_candidate, run_chronological_walk_forward)


ARMS = ("daily", "intraday", "mixed")


def arm_configs(config):
    if not (config.chronological_search and config.chronological_promotion
            and config.constrained_templates and not config.adaptive_variation
            and config.intraday_daily_features and not config.initial_trees):
        raise ValueError("protocol requires constrained chronological search, promotion, fixed budgets and no seeds from winners")
    return {arm: replace(config, search_space=arm, require_intraday_feature=False,
                         intraday_sampling_probability={"daily": 0.0, "intraday": 1.0, "mixed": .5}[arm])
            for arm in ARMS}


def block_lags(dates, *, seed, block_days=30, min_lag=31, max_lag=60):
    dates = pd.DatetimeIndex(dates)
    if dates.empty or not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise ValueError("placebo requires a complete daily calendar")
    if type(block_days) is not int or block_days < 1 or not 0 < min_lag <= max_lag:
        raise ValueError("invalid past-only displacement bounds")
    # Epoch-anchored blocks: cutoff truncation does not change any earlier lag.
    blocks = dates.asi8 // (86400 * 10**9) // block_days
    return np.asarray([int(np.random.default_rng(np.random.SeedSequence([seed, int(b)])).
                           integers(min_lag, max_lag + 1)) for b in blocks])


def placebo_data(data, lags):
    dates = data.eligible.index
    lags = np.asarray(lags)
    if lags.shape != (len(dates),) or not np.issubdtype(lags.dtype, np.integer) or (lags <= 0).any():
        raise ValueError("placebo lags must be strictly positive daily offsets")
    source_rows = np.arange(len(dates)) - lags
    features = {}
    digest = hashlib.sha256((data.fingerprint + "past-block-placebo-v1").encode())
    for name, frame in sorted(data.features.items()):
        if not frame.index.equals(dates) or not frame.columns.equals(data.eligible.columns):
            raise ValueError("placebo feature axes differ")
        values = frame.to_numpy(dtype=float)[np.maximum(source_rows, 0)].copy()
        values[source_rows < 0] = np.nan
        shifted = pd.DataFrame(values, index=dates, columns=frame.columns)
        features[name] = shifted
        digest.update(_canonical_frame(name, shifted))
    return replace(data, features=features, fingerprint=digest.hexdigest(),
                   reference_features=data.features, fitness_diagnostics={},
                   reference_evidence=data.reference_evidence, selection_evidence={}, baseline_evidence={},
                   audit={**data.audit, "candidate_placebo": {"version": "past-block-placebo-v1",
                       "lag_min": int(lags.min()), "lag_max": int(lags.max()),
                       "lag_sha256": hashlib.sha256(lags.tobytes()).hexdigest(),
                       "base_fingerprint": data.fingerprint,
                       "accounting_pool_library_and_regimes": "unchanged"}})


def best_checked_score(result):
    scores = [float(c.score[0]) for c in result.candidates if c.eligible]
    if any(not np.isfinite(s) or s <= 0 for s in scores):
        raise ValueError("invalid checked search score")
    return max(scores, default=None)


def displacement_support(data, config):
    """Do not mistake loss of raw observation support for a null result."""
    minute = next(f for f in configured_path_fields(config) if f.startswith('realized_vol_'))
    records = {}
    quarters = data.opens.index.to_period('Q')
    for q in quarters.unique():
        pool = data.quality_eligible.loc[quarters == q]
        for name in ('close', minute):
            finite = data.features[name].reindex_like(pool).notna() & pool
            cells = int(pool.to_numpy().sum())
            days = int(pool.any(axis=1).sum())
            record = {'cell_coverage': int(finite.to_numpy().sum()) / max(1, cells),
                      'day_coverage': int(finite.sum(axis=1).ge(config.min_pairs).sum()) / max(1, days)}
            records[f'{q}:{name}'] = record
            if (not cells or record['cell_coverage'] < config.min_cell_coverage
                    or record['day_coverage'] < config.min_day_coverage):
                raise ValueError(f'placebo raw support is insufficient: {q}:{name}; cannot treat this as no alpha')
    return records


def empirical_gate(score, maxima, *, alpha=.05, expected_repeats=19):
    if len(maxima) != expected_repeats or expected_repeats < 1:
        raise ValueError("incomplete placebo bank; cannot pass candidates")
    if not np.isfinite(score) or score <= 0 or not 0 < alpha < 1:
        raise ValueError("invalid empirical gate inputs")
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in maxima):
        raise ValueError("invalid placebo result; cannot silently discard it")
    # No eligible candidate is a completed search with no positive winner;
    # this is distinct from an exception, which terminates the protocol.
    exceedances = sum(v is not None and v >= score for v in maxima)
    rate = (1 + exceedances) / (1 + len(maxima))
    return {"passed": rate <= alpha, "exceedance_rate": rate,
            "exceedances": exceedances, "repeats": len(maxima), "alpha": alpha,
            "scope": "maximum across all three search arms per replicate",
            "exact_p_value": False}


def baseline_trees(config, ablations=()):
    daily = ("return_1d", "range_relative", "body_relative", "volume_relative_20", "taker_base_ratio")
    trees = []
    for field in (*daily, *sorted(configured_path_fields(config))):
        for window in (None, 20, 40):
            tree = Node(field) if window is None else Node("rolling_mean_available", (Node(field),), window=window)
            trees.append((f"{field}:mean={window}", tree))
    for tree in ablations:
        trees.append((f"ablation:whole:{expression_hash(tree)[:16]}", tree))
        for number, branch in enumerate(tree.children):
            trees.append((f"ablation:branch{number}:{expression_hash(tree)[:16]}", branch))
    return tuple(trees)


def calibrated_baselines(training, config, trees):
    from factor_common.labels import make_labels
    from factor_common.metrics import _daily_ic
    labels = make_labels(training.opens, config.hold_days).where(training.quality_eligible)
    quarters = training.opens.index.to_period("Q")
    usable = training.opens.index + pd.Timedelta(days=1 + config.hold_days) <= quarters.end_time.normalize()
    labels.loc[~usable] = np.nan
    first = quarters[0]
    records, candidates = [], []
    cutoff = training.stage.start + pd.Timedelta(days=200)
    for name, tree in trees:
        values = evaluate_tree(tree, training.features, training.eligible).loc[training.opens.index]
        truncated = evaluate_tree(tree, {k: v.loc[:cutoff] for k, v in training.features.items()},
                                  training.eligible.loc[:cutoff])
        prefix = values.loc[:cutoff]
        truncated = truncated.reindex_like(prefix)
        if not prefix.isna().equals(truncated.isna()) or not np.allclose(
                prefix, truncated, equal_nan=True, rtol=1e-12, atol=1e-12):
            raise ValueError(f"baseline cutoff causality failed: {name}")
        delta = (prefix - truncated).abs().to_numpy()
        diff = float(np.nanmax(delta)) if np.isfinite(delta).any() else 0.0
        daily = _daily_ic(values.where(training.quality_eligible), labels)
        daily = daily.loc[daily.n_pairs.ge(config.min_pairs) & daily.rank_ic.notna()]
        calibration = daily.loc[pd.to_datetime(daily.date).dt.to_period("Q").eq(first), "rank_ic"].mean()
        direction = 1 if calibration > 0 else -1
        valid = np.isfinite(calibration) and calibration != 0
        candidate = Candidate(tree, expression_hash(tree), (0.0,), direction=direction)
        records.append({"name": name, "ast": asdict(tree), "expression_id": candidate.expression_id,
                        "direction": direction if valid else None, "direction_quarter": str(first),
                        "calibration_ic": float(calibration) if valid else None,
                        "max_abs_diff": diff, "status": "committed" if valid else "no_calibration"})
        if valid:
            candidates.append((name, candidate))
    return records, candidates


def run_protocol(h5, root, config, *, first_outer="2025-07-01", last_outer="2025-12-31",
                 repeats=None, alpha=None, null_seed=1049, ablations=(), smoke=False):
    if config.baseline_guided_search:
        from .baseline_protocol import run_baseline_protocol
        if alpha is not None:
            config = replace(config, evidence_alpha=float(alpha))
        return run_baseline_protocol(h5, root, config, first_outer=first_outer, last_outer=last_outer,
                                     diagnostic_repeats=0 if repeats is None else repeats,
                                     null_seed=null_seed, smoke=smoke)
    repeats = 19 if repeats is None else repeats
    alpha = .05 if alpha is None else alpha
    if type(repeats) is not int or repeats < 1 or not 0 < alpha < 1 or null_seed < 0:
        raise ValueError("invalid placebo protocol settings")
    if not smoke and (repeats < 19 or 1 / (repeats + 1) > alpha):
        raise ValueError("formal gate needs at least 19 replicates and sufficient exceedance resolution")
    if config.max_history < 240:
        raise ValueError("protocol needs 240 history days for past-only displacement and warmup")
    configs = arm_configs(config)
    folds = fold_schedule(first_outer, last_outer)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    runtime = _chronological_runtime_hashes()
    sources = _chronological_source_snapshot(h5, config, folds)
    input_manifest = Path(h5).resolve().parent / 'snapshot.json'
    frozen_inputs = read_verified_manifest(input_manifest) if input_manifest.is_file() else None
    if frozen_inputs and frozen_inputs['snapshot_stats'] != sources:
        raise ValueError('private protocol inputs changed before commitment')
    from .incremental import reference_library_snapshot
    from .runtime_snapshot import verify_runtime_snapshot
    library = reference_library_snapshot(config)
    frozen_runtime = verify_runtime_snapshot(Path(__file__).resolve().parents[1])
    plan = write_artifact(root / "experiment.json", {
        "kind": "feature_and_search_bias_controls", "arms": {k: asdict(v) for k, v in configs.items()},
        "folds": [{"train": asdict(chronological_training_stages(t, config)[0]),
                   "promotion": asdict(chronological_training_stages(t, config)[1])} for t, _, _ in folds],
        "search_budget": "same population, generations, RNG seed and proposal limits; no adaptive early stop",
        "null": {"repeats": repeats, "alpha": alpha, "seed": null_seed, "block_days": 30,
                 "min_lag": 31, "max_lag": 60, "pooled_maximum": list(ARMS),
                 "interpretation": "empirical historical placebo control, not an exact permutation test"},
        "baseline_trees": [{"name": n, "ast": asdict(t)} for n, t in baseline_trees(config, ablations)],
        "runtime_hashes": runtime, "source_stats": sources, "reference_library": library,
        "runtime_snapshot_sha256": frozen_runtime['sha256'] if frozen_runtime else None,
        "input_snapshot_sha256": frozen_inputs['sha256'] if frozen_inputs else None,
        "uses_2026": False, "unseen_claim_permitted": False,
        "smoke_only": smoke, "baseline_results_feed_search": False,
    }, immutable=True)
    plan_hash = read_verified_manifest(plan)['sha256']
    def guard():
        if runtime != _chronological_runtime_hashes() or sources != _chronological_source_snapshot(h5, config, folds):
            raise ValueError("protocol runtime or inputs changed")
        if reference_library_snapshot(config) != library or read_verified_manifest(plan)['sha256'] != plan_hash:
            raise ValueError("protocol library or commitment changed")
        if frozen_runtime and verify_runtime_snapshot(Path(__file__).resolve().parents[1]) != frozen_runtime:
            raise ValueError("private protocol runtime changed")
        if frozen_inputs and read_verified_manifest(input_manifest)['sha256'] != frozen_inputs['sha256']:
            raise ValueError('private protocol input commitment changed')
    cached, gate_documents = {}, []
    finished_searches = 0
    total_searches = len(folds) * len(ARMS) * (repeats + 1)
    def phase(name, number):
        write_artifact(root / 'progress.json', {'phase': name, 'fold': number,
            'finished_searches': finished_searches, 'total_searches': total_searches,
            'plan_sha256': plan_hash})
    (root / "status.txt").write_text("running\n")
    try:
        # Finish all search comparisons and gate commitments before examining
        # baseline promotion results or selecting an arm from later outcomes.
        for number, (train, _, _) in enumerate(folds, 1):
            train, promotion = chronological_training_stages(train, config)
            folder = root / f"controls_{number:02d}"
            folder.mkdir()
            guard()
            phase('load_training', number)
            print(f"controls fold {number}: load {train.start.date()}..{train.end.date()}", flush=True)
            data = load_stage(h5, train, config.max_history, stage_fields(config), include_accounting=True, bounded_intraday=True)
            _require_search_history(data, config)
            phase('support_preflight', number)
            schedules = [block_lags(data.eligible.index, seed=null_seed + number * 10000 + r)
                         for r in range(repeats)]
            support = []
            for lags in schedules:
                panel = placebo_data(data, lags)
                support.append(displacement_support(panel, config))
                del panel
            write_artifact(folder / 'support_preflight.json', {'observed': displacement_support(data, config),
                'placebos': support, 'status': 'complete'}, immutable=True)
            phase('baseline_calibration', number)
            baseline_records, _ = calibrated_baselines(data, config, baseline_trees(config, ablations))
            write_artifact(folder / "baseline_commitment.json", {"candidates": baseline_records,
                           "train": asdict(train), "promotion": asdict(promotion)}, immutable=True)
            observed = {}
            def run_search(panel, cfg, label):
                nonlocal finished_searches
                guard()
                phase(label, number)
                print(f"controls fold {number}: {label}", flush=True)
                support = displacement_support(panel, cfg)
                def progress(entry):
                    write_artifact(root / "progress.json", {"fold": number, "phase": label,
                        "completed_generations": entry['generation'] + 1, "target_generations": cfg.generations,
                        "finished_searches": finished_searches, "total_searches": total_searches,
                        "evaluations": entry['cumulative_evaluations'], "plan_sha256": plan_hash})
                result = search(panel, cfg, progress_callback=progress)
                guard()
                write_artifact(folder / f"{label}.json", {"fingerprint": panel.fingerprint,
                    "raw_support": support,
                    "evaluations": result.evaluations, "generations": result.generation_log,
                    "best_checked_score": best_checked_score(result),
                    "candidates": [_candidate_commitment(c) for c in result.candidates]}, immutable=True)
                finished_searches += 1
                phase(label + ':complete', number)
                return result
            for arm, cfg in configs.items():
                panel = replace(data, fitness_diagnostics={}, selection_evidence={})
                observed[arm] = run_search(panel, cfg, f"observed_{arm}")
            maxima = []
            for replicate in range(repeats):
                lags = schedules[replicate]
                maximum = None
                # Same lag schedule and search RNG across arms and replicas;
                # randomness comes from displacement, not changing budgets.
                for arm, cfg in configs.items():
                    panel = placebo_data(data, lags)
                    result = run_search(panel, cfg, f"null_{replicate + 1:02d}_{arm}")
                    score = best_checked_score(result)
                    if score is not None:
                        maximum = score if maximum is None else max(maximum, score)
                    del result, panel
                maxima.append(maximum)
                write_artifact(folder / f"null_max_{replicate + 1:02d}.json", {
                    "maximum": maximum, "replicate": replicate + 1,
                    "lag_sha256": hashlib.sha256(lags.tobytes()).hexdigest()}, immutable=True)
            gates = {}
            for arm, result in observed.items():
                records = {c.expression_id: empirical_gate(c.score[0], maxima, alpha=alpha,
                            expected_repeats=repeats) for c in result.candidates}
                accepted = tuple(c for c in result.candidates if records[c.expression_id]['passed'] and not smoke)
                # Smoke can verify execution, but can never deliver admitted factors.
                cached[(str(train.start.date()), arm)] = (data.fingerprint, replace(result,
                    candidates=accepted, research_diagnostics={**result.research_diagnostics,
                        "search_level_gate": {"records": records, "smoke_only": smoke,
                                              "plan_sha256": plan_hash}}))
                gates[arm] = {"observed_count": len(result.candidates), "gate_pass_count": len(accepted), "records": records}
            write_artifact(folder / "search_gate.json", {"pooled_null_maxima": maxima, "arms": gates,
                           "plan_sha256": plan_hash, "status": "complete"}, immutable=True)
            gate_documents.append(str(folder / "search_gate.json"))
            del data, observed
        # Now assess fixed baseline directions on each untouched promotion quarter.
        for number, (train, _, _) in enumerate(folds, 1):
            train, promotion = chronological_training_stages(train, config)
            folder = root / f"controls_{number:02d}"
            commitments = read_verified_manifest(folder / "baseline_commitment.json")
            guard()
            phase('baseline_promotion', number)
            data = load_stage(h5, promotion, config.max_history, stage_fields(config), include_accounting=True, bounded_intraday=True)
            baseline_cfg = replace(config, validation_parameter_stability=False, cross_regime_elites=False,
                                   horizon_diagnostics=False, exposure_residual_mode="off")
            from .cli import _tree
            evidence = []
            for item in commitments['candidates']:
                if item['direction'] is None:
                    evidence.append(item)
                    continue
                c = Candidate(_tree(item['ast']), item['expression_id'], (0.0,), direction=item['direction'])
                record = _screen_chronological_candidate(c, data, baseline_cfg, None)
                evidence.append({**record, "name": item['name'], "diagnostic_only": True})
            guard()
            write_artifact(folder / "baseline_promotion.json", {"candidates": evidence,
                "commitment_sha256": commitments['sha256'], "status": "complete",
                "search_feedback": False, "uses_2026": False}, immutable=True)
            del data
        gate_commitment = write_artifact(root / "gates_commitment.json", {
            "plan_sha256": plan_hash, "gates": {p: read_verified_manifest(p)['sha256'] for p in gate_documents},
            "uses_2026": False}, immutable=True)
        results = {}
        for arm, cfg in configs.items():
            phase('quarterly_evaluation:' + arm, 0)
            def retrieve(data, requested, arm=arm):
                guard()
                for path in gate_documents:
                    if read_verified_manifest(path)['sha256'] != read_verified_manifest(gate_commitment)['gates'][path]:
                        raise ValueError("search gate changed")
                fingerprint, result = cached[(str(data.stage.start.date()), arm)]
                if requested != configs[arm] or fingerprint != data.fingerprint:
                    raise ValueError("cached training result does not match committed inputs")
                return result
            results[arm] = run_chronological_walk_forward(h5, root / f"arm_{arm}", cfg,
                first_test_start=first_outer, last_test_end=last_outer,
                search_runner=retrieve, research_commitment=gate_commitment)
        guard()
        summaries = {arm: read_verified_manifest(r['artifact']) for arm, r in results.items()}
        output = write_artifact(root / "summary.json", {"status": "complete", "uses_2026": False,
            "unseen_claim_permitted": False, "smoke_only": smoke, "plan_sha256": plan_hash,
            "arms": {arm: {"summary": results[arm]['artifact'], "passed": s['passed'],
                      "all_costs_portfolio": s['all_costs_portfolio'],
                      "folds": [{k: f[k] for k in ('shortlist_count', 'promotion_count', 'selected_count')} for f in s['folds']]}
                     for arm, s in summaries.items()}, "gate_files": gate_documents,
            "baseline_files": [str(root / f"controls_{i:02d}/baseline_promotion.json") for i in range(1, len(folds) + 1)]}, immutable=True)
        (root / "status.txt").write_text("complete\n")
        phase('complete', len(folds))
        return output
    except Exception as exc:
        write_artifact(root / "failure.json", {"status": "failed", "error": str(exc)}, immutable=True)
        (root / "status.txt").write_text("failed\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--first-outer', default='2025-07-01')
    parser.add_argument('--last-outer', default='2025-12-31')
    parser.add_argument('--repeats', type=int, help='displaced searches: default 0 in baseline mode, 19 in legacy mode')
    parser.add_argument('--null-seed', type=int, default=1049)
    parser.add_argument('--alpha', type=float, help='override independent evidence alpha in baseline mode')
    parser.add_argument('--ablations')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    from .cli import _tree
    ablations = tuple(_tree(c['ast']) for c in read_verified_manifest(args.ablations)['candidates']) if args.ablations else ()
    result = run_protocol(args.h5, args.run_dir, load_config(args.config), first_outer=args.first_outer,
                          last_outer=args.last_outer, repeats=args.repeats, alpha=args.alpha,
                          null_seed=args.null_seed, ablations=ablations, smoke=args.smoke)
    print(json.dumps({"status": "complete", "artifact": str(result)}), flush=True)


if __name__ == '__main__':
    main()
