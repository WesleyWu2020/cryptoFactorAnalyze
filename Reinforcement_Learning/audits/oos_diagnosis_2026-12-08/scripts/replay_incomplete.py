"""Replay incomplete episodes through the grammar to see how close they came to a complete formula."""
import json, sys, statistics as st
from pathlib import Path
from collections import Counter

ROOT = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze")
sys.path.insert(0, str(ROOT))
from Reinforcement_Learning.grammar import Grammar  # noqa: E402

RUN = ROOT / "Reinforcement_Learning/runs/dfq_2024_train_2026_heldout"
g = Grammar(max_tokens=20, window_copies=10)

depth_at_end = Counter()
extra_needed = Counter()
rows = []
for strat in ("dfq", "random"):
    for seed in (41, 42, 43, 44, 45):
        with (RUN / f"{strat}_{seed}" / "candidates.jsonl").open() as f:
            for line in f:
                e = json.loads(line)
                if e.get("formula") is not None:
                    continue
                stack = []
                ids = e["action_ids"]
                for a in ids:
                    g.push(stack, a)
                d = len(stack)            # 1 => complete, >1 => items still on stack
                depth_at_end[d] += 1
                # minimum extra tokens to close: each outstanding panel needs
                # either a unary op (1 token) or a binary op with an existing panel
                rows.append({"arm": f"{strat}_{seed}", "depth": d, "tokens": len(ids),
                             "reason": e.get("reason")})

n = len(rows)
print(f"incomplete episodes: {n}")
print("stack depth at termination:", dict(sorted(depth_at_end.items())))
print()
print("If leftover stack depth is d, a closing formula needs d-1 binary joins at minimum")
print("(each join = 1 operator token; leaves already present).")
for d, c in sorted(depth_at_end.items()):
    print(f"  depth {d:>2}: {c:>4} episodes ({100*c/n:>5.1f}%)  needs >= {d-1} extra tokens")
print()
budget = Counter()
for r in rows:
    need = 20 + (r["depth"] - 1)
    budget[need] += 1
print("max_tokens needed to make the episode length-feasible:", dict(sorted(budget.items())))
print()
print("tokens used at termination:", Counter(r["tokens"] for r in rows))
print()
print(f"median leftover depth = {st.median([r['depth'] for r in rows])}")
print(f"share with depth <= 3 (<= 2 closers away): "
      f"{100*sum(1 for r in rows if r['depth'] <= 3)/n:.1f}%")
print(f"share with depth <= 5: {100*sum(1 for r in rows if r['depth'] <= 5)/n:.1f}%")
