"""What changed after the design was frozen, and why.

``prereg.json`` records the digest of every file that existed when it was written.
Several of those files were then edited, and a few modules were added. Re-freezing
after results exist would defeat the purpose of a pre-registration, so the frozen
file is left exactly as written and this delta is recorded next to it instead.

Two kinds of change are listed, and they are not the same thing:

``bug``        the implementation did not compute the registered quantity. Fixing
               it changes a number, never a threshold or a question.
``structural`` the comparison itself changed. Exactly one entry is of this kind —
               the negative control's baseline — and it is recorded in full below.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import common

REASONS = {
    "Reinforcement_Learning/dfq_v4/__init__.py": (
        "bug", "added a hashlib.file_digest shim so the frozen runner works on the 3.10 analysis "
               "interpreter; no behaviour change on the repository venv"),
    "Reinforcement_Learning/dfq_v4/power.py": (
        "bug", "power_for('prove_at_least') was Phi(e/SE - z) - Phi(-z), which returns 0.45 when the "
               "true effect equals the floor; correct is Phi((e - floor)/SE - z), which returns alpha. "
               "Also aligned each segment to its observed span instead of padding the nominal window "
               "with NaN. The registered question, alpha, power target and block lengths are unchanged"),
    "Reinforcement_Learning/dfq_v4/folds.py": (
        "bug", "ledger-gap start date was ambiguous; now stage.start. Added resummarise() so the "
               "summary can be rebuilt from certified ledgers without rerunning a backtest"),
    "Reinforcement_Learning/dfq_v4/ftm.py": (
        "bug", "added resummarise() and a reproduction check that recomputes v3's own interval "
               "convention on the original leg"),
    "Reinforcement_Learning/dfq_v4/negcontrol.py": (
        "structural", "see negative_control_baseline below"),
    "Reinforcement_Learning/dfq_v4/verify.py": (
        "bug", "compared full and truncated panels column-for-column after a truncation that "
               "legitimately changes the column set; now compares on the intersection and names "
               "the columns that exist only in the full read"),
    "Reinforcement_Learning/dfq_v4/__main__.py": ("bug", "print formatting of a list-valued summary"),
    "Reinforcement_Learning/dfq_v4/data5m.py": (
        "structural", "the first version's probe looked for a column named open_time/time; the store "
                      "calls it 'date', so every probe returned an error and G5/G6 passed vacuously on "
                      "an empty observation list. Rewritten to aggregate month partitions against "
                      "klines_daily directly and to require a real observation. G7_vintage was added in "
                      "the same edit because the manifest's source_store_sha256 was already known (from "
                      "the read-only prep) to differ from the h5 on disk. No threshold was relaxed: G2 "
                      "(>= 0.995 match) and G3 (>= 0.95 complete) are the registered values, and the "
                      "vacuous G5/G6 were replaced by measured versions, not dropped"),
    "Reinforcement_Learning/dfq_v4/prereg_delta.py": (
        "added", "this audit trail; it did not exist when the design was frozen"),
    "Reinforcement_Learning/dfq_v4/mech5m.py": (
        "added", "the mechanism experiment module. The prereg froze the *policy* (which experiment, "
                 "which bar, which controls, which bar to clear); the code implementing it was "
                 "written afterwards"),
    "Reinforcement_Learning/dfq_v4/audit.py": (
        "added", "audit of the inherited v3 products; no design decision"),
}

NEGATIVE_CONTROL = {
    "what": "the acceptance baseline of the label negative control",
    "first_version": ("the run's own step-0 pool, i.e. the five declared formulas with weights "
                      "fitted on the *permuted* fit labels"),
    "changed_to": ("the real fold's initial_pool.json (weights fitted on the real labels), with the "
                   "permuted step-0 pool kept as a separate arm named noise_initial"),
    "when": "after the first valid negative-control run, before the reported numbers",
    "why": ("with the permuted-weight baseline, the paired difference conflated two effects: what the "
            "search adds on noise, and how far a noise-fitted baseline moves the book. The gate the "
            "round is testing defines 'initial' as the real five-formula pool, so comparing against a "
            "noise-fitted version tests a different hypothesis"),
    "disclosure": ("both readings are reported and neither is discarded: "
                   "noise_dfq - initial (real baseline) and noise_dfq - noise_initial, plus "
                   "noise_initial - initial, which is the baseline-drift measurement that turned out "
                   "to be the round's largest negative-control effect"),
    "thresholds_changed": False,
}


def execute(run: Path = common.RUNS) -> dict:
    prereg = json.loads((run / "prereg.json").read_text())
    frozen = prereg.get("code") or {}
    now = common.digests()
    changed = sorted(k for k in frozen if k in now and frozen[k] != now[k])
    removed = sorted(set(frozen) - set(now))
    added = sorted(set(now) - set(frozen))
    payload = {
        "frozen_prereg_sha256": common.sha256_file(run / "prereg.json"),
        "frozen_code_combined": prereg.get("code_combined"),
        "current_code_combined": common.combined(now),
        "changed_after_freeze": [{"file": k, "kind": REASONS.get(k, ("unrecorded", ""))[0],
                                  "reason": REASONS.get(k, ("unrecorded", "no reason recorded"))[1]}
                                 for k in changed],
        "added_after_freeze": [{"file": k, "kind": REASONS.get(k, ("unrecorded", ""))[0],
                                "reason": REASONS.get(k, ("unrecorded", "no reason recorded"))[1]}
                               for k in added],
        "removed_after_freeze": removed,
        "negative_control_baseline": NEGATIVE_CONTROL,
        "thresholds_changed_after_freeze": False,
        "questions_changed_after_freeze": False,
        "note": ("the frozen prereg.json is not rewritten; this file is the audit trail "
                 "for what moved after it was sealed"),
    }
    common.dump(run / "prereg_delta.json", payload)
    return payload


if __name__ == "__main__":
    print(json.dumps(execute(), indent=2, ensure_ascii=False))
