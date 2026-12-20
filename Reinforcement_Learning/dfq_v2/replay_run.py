"""Weight-scheme replay: the same ordered candidates under every weighting rule.

``archive_replay`` works on an archived v1 run directory (``config.json`` +
``market_snapshot.h5`` + ``dfq_*``/``random_*`` arm folders). For every arm and
every non-zero checkpoint it reports the 2025 validation IC of five weighting
schemes over *identical membership*: the search-time Adam weights (``C``), the
initial five plus only positive-weight new members (``K``), sign*1 (``Se``), the
audit's fixed 10 % overlay (``As``) and the v2 anchored fit (``anchor_fit``,
which requires replaying the accepts). The 2026-12-08 audit only covered the
1024 and 4096 checkpoints.

``control_paired_delta`` replays a recorded action sequence through
``IncrementalPool`` and records the paired incremental IC of every accept. The
level-reward control never logged that field, and replaying with the delta
reward reproduces the identical pool, so the control's candidate quality can be
measured on the same scale as the delta-reward ablation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..grammar import Grammar
from ..market import Stage, validation_pearson
from ..pool import normalize
from ..runner import dump
from . import replay, variants
from .pool2 import IncrementalPool
from .run import build_pool, init_pool

SCHEMES = ("C", "K", "Se", "As", "anchor_fit")
CONFIGS = Path(__file__).resolve().parent / "configs"


class PanelCache:
    """Evaluate each distinct frozen member once, then re-weight cheaply."""

    def __init__(self, stage, grammar):
        self.stage = stage
        self.grammar = grammar
        self.eligible = stage.eligible.to_numpy()
        self.panels: dict[tuple, np.ndarray] = {}

    def panel(self, member) -> np.ndarray:
        key = tuple(member["rpn"])
        values = self.panels.get(key)
        if values is None:
            node = self.grammar.parse_rpn(("BEG", *member["rpn"], "SEP"))
            if node.record() != member["ast"] or node.formula() != member["formula"]:
                raise ValueError("frozen AST, RPN and formula disagree")
            values = normalize(self.stage.evaluator(node).to_numpy(dtype=float), self.eligible, fill=True)
            self.panels[key] = values
        return values

    def ic(self, members) -> float | None:
        if not members:
            return None
        total = np.zeros(self.eligible.shape)
        for member in members:
            total += float(member["weight"]) * np.where(self.eligible, self.panel(member), 0.0)
        import pandas as pd

        frame = pd.DataFrame(normalize(total, self.eligible, fill=True),
                             index=self.stage.evaluator.eligible.index,
                             columns=self.stage.evaluator.eligible.columns)
        return validation_pearson(frame, self.stage)


def _arm_dirs(run: Path):
    return sorted(p for p in run.iterdir() if p.is_dir() and (p / "candidates.jsonl").exists()
                  and not p.name.endswith(".aborted"))


def _checkpoints(arm: Path) -> dict[int, list[dict]]:
    out = {}
    for path in sorted(arm.glob("pool_*.json")):
        payload = json.loads(path.read_text())
        out[int(payload["token_steps"])] = payload["members"]
    return out


def anchored_weights(stage, grammar, variant, events, steps) -> dict[int, dict[str, float]]:
    """Replay the accepts with ``anchor_fit``; snapshot ``name -> weight`` per step.

    A checkpoint at ``s`` tokens is the pool state after every episode whose
    terminal ``token_step`` is ``<= s``: episodes that straddle the checkpoint
    contribute no accept, so the snapshot is taken *before* applying the first
    episode that ends after ``s``. Steps past the last recorded terminal event
    reuse the final state (the archived arms stop up to one partial episode
    short of the nominal budget).
    """
    pool = build_pool(stage, variant)
    init_pool(pool, grammar)
    snapshots: dict[int, dict[str, float]] = {}

    def snapshot():
        return {m["name"]: float(w) for m, w in zip(pool.freeze(), pool.weights, strict=True)}

    pending = sorted(int(step) for step in steps)
    cumulative = 0
    for event, node, cost in replay.episodes(events, grammar):
        recorded = event.get("token_step")
        position = int(recorded) if recorded is not None else cumulative + cost
        while pending and position > pending[0]:
            snapshots[pending.pop(0)] = snapshot()
        if node is not None:
            try:
                pool.propose(node)
            except (ValueError, IndexError):
                pass
        cumulative = position
    for step in pending:
        snapshots[step] = snapshot()
    return snapshots


def archive_replay(run: Path, out: Path, data: Path | None = None) -> dict:
    run, out = Path(run), Path(out)
    config = json.loads((run / "config.json").read_text())
    grammar = Grammar(config["max_tokens"], config["window_copies"])
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "config.json", {"source": str(run), "max_tokens": config["max_tokens"],
                               "window_copies": config["window_copies"],
                               "validation": config["stages"]["validation"], "schemes": SCHEMES})
    stage = Stage(run / "market_snapshot.h5", config, "validation")
    stage.evaluator.cache_size = 2048
    cache = PanelCache(stage, grammar)

    base = json.loads((run / "initial_pool.json").read_text())["members"]
    base_names = {m["name"] for m in base}
    base_weight = {m["name"]: float(m["weight"]) for m in base}
    baseline = cache.ic(base)
    variant = variants.load(CONFIGS / "anchor_fit.json")

    rows = []
    names_by_arm = {}
    for arm in _arm_dirs(run):
        checkpoints = _checkpoints(arm)
        steps = sorted(s for s in checkpoints if s > 0)
        events = replay.load_events(arm / "candidates.jsonl")
        snapshots = anchored_weights(stage, grammar, variant, events, steps)
        names_by_arm[arm.name] = {s: [m["name"] for m in checkpoints[s]] for s in steps}
        for step in steps:
            members = checkpoints[step]
            for scheme in SCHEMES:
                if scheme == "anchor_fit":
                    weights = snapshots.get(step) or {}
                    if not all(m["name"] in weights for m in members):
                        continue
                    candidate = [{**m, "weight": weights[m["name"]]} for m in members]
                else:
                    candidate = replay.scheme_weights(members, scheme, base_names=base_names,
                                                      base_weight=base_weight)
                rows.append({"arm": arm.name, "strategy": arm.name.split("_")[0],
                             "seed": int(arm.name.split("_")[1]), "step": step, "scheme": scheme,
                             "members": len(candidate), "ic": cache.ic(candidate),
                             "sum_abs_weight": float(sum(abs(m["weight"]) for m in candidate)),
                             "nonzero_weight": int(sum(1 for m in candidate if m["weight"] != 0))})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "archive_weight_schemes.csv", index=False)
    pivot = frame.pivot_table(index=["arm", "step"], columns="scheme", values="ic")
    summary = {
        "source": str(run), "baseline_step0_ic": baseline,
        "steps": sorted({r["step"] for r in rows}), "schemes": list(SCHEMES),
        "mean_by_scheme": {k: float(v) for k, v in pivot.mean().items()},
        "delta_vs_baseline": {k: float(v - baseline) for k, v in pivot.mean().items()},
        "mean_by_scheme_step": {str(step): {k: float(v) for k, v in row.items()}
                                for step, row in pivot.groupby(level="step").mean().iterrows()},
        "positive_count": {k: int((pivot[k] > baseline).sum()) for k in pivot.columns},
        "rows": len(pivot),
    }
    dump(out / "archive_weight_summary.json", _finite(summary))
    return {"summary": summary, "csv": str(out / "archive_weight_schemes.csv")}


def control_paired_delta(run: Path, out: Path, fold: int) -> dict:
    """Paired incremental IC of every accept for a level-reward arm set."""
    run, out = Path(run), Path(out)
    payload = json.loads((run / "folds" / f"fold{fold}" / "search" / "window_result.json").read_text())
    search = run / "folds" / f"fold{fold}" / "search"
    variant = json.loads((search / "variant.json").read_text())
    from . import windows
    stage = windows.stage_for(variant, v1_data(), "fit", tuple(payload["fit_window"]))
    grammar = Grammar(variant["max_tokens"], variant["window_copies"])
    rows = []
    for arm in _arm_dirs(search):
        if not arm.name.startswith("dfq"):
            continue
        events = replay.load_events(arm / "candidates.jsonl")
        nodes = replay.nodes_from_events(events, grammar)
        probe = variants.with_stages({**variant, "reward_mode": "delta"}, variant["stages"])
        pool = build_pool(stage, probe)
        init_pool(pool, grammar)
        accepted = []
        for node in nodes:
            event = pool.propose(node)
            if event.get("reason") in {"accepted", "accepted_with_eviction"}:
                accepted.append(event)
        delta = np.array([e["paired_delta_train_pearson_ic"] for e in accepted
                          if e.get("paired_delta_train_pearson_ic") is not None])
        level = np.array([e["combination_train_pearson_ic"] for e in accepted])
        rows.append({"arm": arm.name, "fold": fold, "accepted": len(accepted),
                     "delta_positive": float((delta > 0).mean()) if len(delta) else None,
                     "delta_mean": float(delta.mean()) if len(delta) else None,
                     "delta_median": float(np.median(delta)) if len(delta) else None,
                     "level_mean": float(level.mean()) if len(level) else None,
                     "median_abs_delta_over_level": (float(np.median(np.abs(delta))) / float(level.mean())
                                                     if len(delta) and level.mean() else None)})
    frame = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / f"control_paired_delta_fold{fold}.csv", index=False)
    return {"rows": rows}


def _finite(obj):
    """Replace NaN/inf with None so the summary stays strict JSON."""
    if isinstance(obj, dict):
        return {key: _finite(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(value) for value in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.floating,)):
        return _finite(float(obj))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def v1_data() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "crypto_quant.h5"
