"""Anchored-weight replay that fits on 2024 only and scores 2025 afterwards.

The v2 helper (``dfq_v2.replay_run.anchored_weights``) was handed the *validation*
``Stage`` and replayed ``pool.propose`` against it, so the anchored fit read 2025
labels while nominally measuring a 2024 decision. This module splits the two
responsibilities so the split is structural rather than a promise:

* :func:`fit_snapshots` takes a data path and a **fit window** and never sees a
  later panel. Every weight it returns is a function of rows inside that window.
* :func:`score_snapshots` takes an already frozen ``{name: weight}`` map plus a
  separate scoring stage and evaluates it.

Accounting rule for checkpoints
    A checkpoint at ``s`` tokens is the pool state after every episode whose
    terminal ``token_step`` is ``<= s``. An episode that straddles ``s``
    contributes no accept to that checkpoint — its accept lands at the episode's
    real end, never at the nominal checkpoint. Rows where that rule leaves the
    archived membership unreconstructable are reported with a reason instead of
    being approximated, so the report can state the real denominator.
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
from ..dfq_v2 import grammar2, replay, windows
from ..dfq_v2.pool2 import IncrementalPool


def v2_variant(config: dict, *, weight_mode: str = "refit_all",
               reward_mode: str = "level") -> dict:
    """An archived v1 config promoted to the v2 schema without changing a knob."""
    variant = json.loads(json.dumps(config))
    variant["weight_mode"] = weight_mode
    variant["anchor_scale"] = None
    variant["reward_mode"] = reward_mode
    variant.setdefault("completion_mask", False)
    variant.setdefault("folds", [])
    return variant


# --- fit phase ------------------------------------------------------------

def fit_snapshots(variant: dict, data: Path, fit_window, events, steps, *,
                  pool_factory=None) -> dict:
    """Replay ``events`` on ``fit_window`` only; snapshot ``name -> weight`` per step.

    ``pool_factory(stage, variant)`` defaults to the v2 incremental pool with the
    v1 knobs. The stage is built from ``data`` + ``fit_window``; no scoring panel
    is constructed here, so this call cannot read a label outside its window.
    """
    from .run3 import build_pool, init_pool

    factory = pool_factory or build_pool
    stage = windows.stage_for(variant, data, "fit", tuple(fit_window), cache=256)
    grammar = grammar2.make_grammar(variant)
    pool = factory(stage, variant)
    init_pool(pool, grammar)

    pending = sorted(int(step) for step in steps)
    snapshots: dict[int, dict] = {}
    token = 0.0
    applied = 0
    terminals: list[dict] = []

    def capture(step: int, *, imputed: bool) -> None:
        frozen = pool.freeze()
        snapshots[step] = {
            "weights": {m["name"]: float(w) for m, w in zip(frozen, pool.weights, strict=True)},
            "order": [m["name"] for m in frozen],
            "formulas": {m["name"]: m["formula"] for m in frozen},
            "applied_accepts": applied,
            "token_position": token,
            "imputed": imputed,
        }

    for event, node, cost in replay.episodes(events, grammar):
        recorded = event.get("token_step")
        position = float(recorded) if recorded is not None else token + cost
        while pending and position > pending[0]:
            capture(pending.pop(0), imputed=False)
        terminals.append({"token_step": position, "reason": event.get("reason"),
                          "has_node": node is not None})
        if node is not None:
            try:
                pool.propose(node)
            except (ValueError, IndexError):
                pass
            applied += 1
        token = position
    for step in pending:
        capture(step, imputed=True)
    return {"snapshots": snapshots, "terminals": terminals, "token_steps": token,
            "applied_accepts": applied, "fit_window": list(fit_window),
            "initial": pool.freeze(), "replay_template": terminate_gaps(terminals, steps)}


def terminate_gaps(terminals: list[dict], steps) -> dict:
    """How far each checkpoint sits from a real accept, and why.

    ``last_terminal_before_s`` is the token position of the last episode that
    ended at or before the checkpoint. A checkpoint whose nominal budget exceeds
    the recorded trajectory is *imputed*: its state is the final pool, which is
    only valid if nothing accepted after it.
    """
    out = {}
    for step in steps:
        before = [t for t in terminals if t["token_step"] <= step]
        accepted = [t for t in before if t["has_node"]]
        out[int(step)] = {"episodes_through": len(before), "accepted_through": len(accepted),
                          "last_terminal": before[-1]["token_step"] if before else None,
                          "last_accept": accepted[-1]["token_step"] if accepted else None}
    return out


# --- scoring phase --------------------------------------------------------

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
        frame = pd.DataFrame(normalize(total, self.eligible, fill=True),
                             index=self.stage.evaluator.eligible.index,
                             columns=self.stage.evaluator.eligible.columns)
        return validation_pearson(frame, self.stage)


def score_snapshots(cache: PanelCache, snapshots: dict, archived: dict[int, list[dict]]) -> list[dict]:
    """Score frozen weights; nothing here can change a weight."""
    rows = []
    for step, members in sorted(archived.items()):
        snapshot = snapshots.get(step)
        weights = snapshot["weights"] if snapshot else {}
        missing = [m["formula"] for m in members if m["name"] not in weights]
        if missing:
            rows.append({"step": step, "members": len(members), "missing": len(missing),
                         "status": "unreconstructable", "ic": None,
                         "reason": "replayed pool lacks " + "; ".join(sorted(set(missing))[:2])})
            continue
        candidate = [{**m, "weight": weights[m["name"]]} for m in members]
        rows.append({"step": step, "members": len(candidate), "missing": 0,
                     "status": "ok", "reason": None, "ic": cache.ic(candidate)})
    return rows


# --- archived run ---------------------------------------------------------

def arm_dirs(run: Path) -> list[Path]:
    return sorted(p for p in run.iterdir()
                  if p.is_dir() and (p / "candidates.jsonl").exists() and not p.name.endswith(".aborted"))


def checkpoints(arm: Path) -> dict[int, list[dict]]:
    out = {}
    for path in sorted(arm.glob("pool_*.json")):
        payload = json.loads(path.read_text())
        out[int(payload["token_steps"])] = payload["members"]
    return out


def replay_archive(source: Path, out: Path, *, data: Path, fit_window, score_window,
                   schemes=("C", "As", "anchor_fit")) -> dict:
    """Every arm, every non-zero checkpoint, every scheme: one row per cell."""
    from .run3 import build_pool

    source, out, data = Path(source), Path(out), Path(data)
    config = json.loads((source / "config.json").read_text())
    variant = v2_variant(config)
    grammar = Grammar(config["max_tokens"], config["window_copies"])
    out.mkdir(parents=True, exist_ok=False)
    base = json.loads((source / "initial_pool.json").read_text())["members"]
    base_names = {m["name"] for m in base}
    base_weight = {m["name"]: float(m["weight"]) for m in base}
    score_stage = windows.stage_for(variant, data, "score", tuple(score_window), cache=1024)
    cache = PanelCache(score_stage, grammar2.make_grammar(variant))

    rows, ledger, fit_audit = [], [], []
    for arm in arm_dirs(source):
        marks = checkpoints(arm)
        steps = sorted(s for s in marks if s > 0)
        events = replay.load_events(arm / "candidates.jsonl")
        fitted = fit_snapshots(variant, data, fit_window, events, steps, pool_factory=build_pool)
        for step, snapshot in sorted(fitted["snapshots"].items()):
            archived_names = [m["name"] for m in marks[step]]
            gap = [abs(float(m["weight"]) - snapshot["weights"].get(m["name"], np.nan))
                   for m in marks[step]]
            fit_audit.append({
                "arm": arm.name, "step": step,
                "order_identical": archived_names == snapshot["order"],
                "max_abs_weight_gap": float(np.nanmax(gap)) if gap else None,
                "applied_accepts": snapshot["applied_accepts"],
                "token_position": snapshot["token_position"],
                "imputed": snapshot["imputed"],
                "archived_members": len(archived_names),
                "replayed_members": len(snapshot["order"]),
                **{f"gap_{k}": v for k, v in fitted["replay_template"][step].items()},
            })
        scored = score_snapshots(cache, fitted["snapshots"], {s: marks[s] for s in steps})
        for row in scored:
            ledger.append({"arm": arm.name, "strategy": arm.name.split("_")[0],
                           "seed": int(arm.name.split("_")[1]), **row})
        for step in steps:
            members = marks[step]
            for scheme in schemes:
                if scheme == "anchor_fit":
                    row = next(r for r in scored if r["step"] == step)
                    if row["status"] != "ok":
                        rows.append({"arm": arm.name, "step": step, "scheme": scheme,
                                     "members": len(members), "ic": None,
                                     "status": "unreconstructable", "reason": row["reason"]})
                        continue
                    weights = fitted["snapshots"][step]["weights"]
                    candidate = [{**m, "weight": weights[m["name"]]} for m in members]
                else:
                    candidate = replay.scheme_weights(members, scheme, base_names=base_names,
                                                      base_weight=base_weight)
                rows.append({"arm": arm.name, "step": step, "scheme": scheme,
                             "members": len(candidate), "ic": cache.ic(candidate),
                             "status": "ok", "reason": None})
    frame = pd.DataFrame(rows)
    audit = pd.DataFrame(fit_audit)
    checkpoint_ledger = pd.DataFrame(ledger)
    frame.to_csv(out / "archive_weight_schemes.csv", index=False)
    audit.to_csv(out / "fit_audit.csv", index=False)
    checkpoint_ledger.to_csv(out / "checkpoint_ledger.csv", index=False)
    ok = checkpoint_ledger["status"] == "ok"
    summary = {
        "source": str(source), "fit_window": list(fit_window), "score_window": list(score_window),
        "data": str(data),
        "checkpoint_rows": int(len(checkpoint_ledger)),
        "expected_rows": int(sum(len(checkpoints(a)) - 1 for a in arm_dirs(source))),
        "reconstructable": int(ok.sum()),
        "unreconstructable": int((~ok).sum()),
        "reasons": checkpoint_ledger.loc[~ok, "reason"].astype(str).str.slice(0, 40)
        .value_counts().to_dict(),
        "order_identical_share": float(audit["order_identical"].mean()) if len(audit) else None,
        "weights_reproduced": int((audit["max_abs_weight_gap"].fillna(9) < 1e-12).sum()),
        "by_scheme": {k: {"mean_ic": float(v["ic"].mean()), "rows": int(v["ic"].notna().sum())}
                      for k, v in frame.groupby("scheme")},
        "mean_by_scheme_step": {
            k: {str(s): float(x) for s, x in v.set_index("step")["ic"].groupby(level=0).mean().items()}
            for k, v in frame.groupby("scheme")},
    }
    dump(out / "archive_weight_summary.json", _finite(summary))
    return {"summary": summary, "frame": frame, "audit": audit,
            "ledger": checkpoint_ledger}


def _finite(obj):
    if isinstance(obj, dict):
        return {str(key): _finite(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(value) for value in obj]
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
