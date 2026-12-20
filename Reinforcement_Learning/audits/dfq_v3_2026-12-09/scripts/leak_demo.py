"""Does the anchored fit read 2025 labels?

Runs the same archived candidate sequence twice through the **v2** helper
(``dfq_v2.replay_run.anchored_weights``), which is handed a validation ``Stage``:

* once with the real 2025 labels,
* once with the 2025 label panel permuted inside each day.

If the fitted weights move, the "2024 decision" was reading 2025. The same
sequence is then replayed through ``dfq_v3.anchor_replay.fit_snapshots``, which
builds its own 2024 stage and takes no scoring panel at all.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from Reinforcement_Learning.dfq_v2 import grammar2, replay, windows          # noqa: E402
from Reinforcement_Learning.dfq_v2.replay_run import anchored_weights        # noqa: E402
from Reinforcement_Learning.dfq_v3 import anchor_replay as A                 # noqa: E402


def permute_labels(stage, seed=20261209):
    """Shuffle the label cross-section inside every day."""
    rng = np.random.default_rng(seed)
    frame = stage.labels.to_numpy()
    out = frame.copy()
    for row in range(frame.shape[0]):
        finite = np.flatnonzero(np.isfinite(frame[row]))
        if len(finite) > 1:
            out[row, finite] = frame[row, rng.permutation(finite)]
    stage.labels = stage.labels.copy()
    stage.labels.iloc[:, :] = np.nan
    stage.labels = type(stage.labels)(
        out, index=stage.labels.index, columns=stage.labels.columns)
    return stage


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else
                  "Reinforcement_Learning/runs/dfq_2024_train_2026_heldout")
    data = Path(sys.argv[2] if len(sys.argv) > 2 else source / "market_snapshot.h5")
    out = Path(sys.argv[3] if len(sys.argv) > 3 else
               "Reinforcement_Learning/audits/dfq_v3_2026-12-09/leak")
    out.mkdir(parents=True, exist_ok=True)

    config = json.loads((source / "config.json").read_text())
    variant = A.v2_variant(config)
    grammar = grammar2.make_grammar(variant)
    arm = source / "dfq_41"
    events = replay.load_events(arm / "candidates.jsonl")
    steps = [1024, 2048, 3072, 4096]

    # --- v2 path: validation stage handed straight into the fit ---
    plain = windows.stage_for(variant, data, "validation", config["stages"]["validation"])
    weights_a = anchored_weights(plain, grammar, variant, events, steps)

    shifted = windows.stage_for(variant, data, "validation", config["stages"]["validation"])
    permute_labels(shifted)
    weights_b = anchored_weights(shifted, grammar, variant, events, steps)

    v2_rows = []
    for step in steps:
        a, b = weights_a.get(step, {}), weights_b.get(step, {})
        gaps = [abs(a[n] - b.get(n, np.nan)) for n in a]
        changed = [n for n in a if not np.isclose(a[n], b.get(n, np.nan), atol=1e-12)]
        v2_rows.append({"step": step, "members": len(a), "changed": len(changed),
                        "max_abs_gap": float(np.nanmax(gaps)) if gaps else 0.0})

    # --- v3 path: 2024 fit only, no scoring panel exists ---
    fit = A.fit_snapshots(variant, data, config["stages"]["train"], events, steps)
    v3_rows = []
    for step in steps:
        snap = fit["snapshots"][step]
        v3_rows.append({"step": step, "members": len(snap["order"]),
                        "imputed": snap["imputed"],
                        "weights_sha256": _digest(snap["weights"])})

    payload = {"source": str(source), "data": str(data),
               "v2_validation_stage_fit": v2_rows,
               "v3_fit_window_only": v3_rows}
    (out / "leak_demo.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _digest(weights: dict) -> str:
    import hashlib
    text = json.dumps({k: round(v, 12) for k, v in sorted(weights.items())}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


if __name__ == "__main__":
    main()
