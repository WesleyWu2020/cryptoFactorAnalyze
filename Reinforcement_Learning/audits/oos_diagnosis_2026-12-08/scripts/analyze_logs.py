"""Read-only analysis of the delivered DFQ four-stage run candidate logs."""
import json, sys, statistics as st
from pathlib import Path
from collections import Counter, defaultdict

RUN = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze/Reinforcement_Learning/runs/dfq_2024_train_2026_heldout")
seeds = [41, 42, 43, 44, 45]

def load(arm_dir):
    events = []
    with (arm_dir / "candidates.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            if e["formula"] is not None:
                events.append(e)
    return events

rows = {}
for strat in ("dfq", "random"):
    for s in seeds:
        d = RUN / f"{strat}_{s}"
        rows[(strat, s)] = {"events": load(d), "summary": json.load(open(d / "summary.json"))}

print("=" * 78)
print("A. TERMINAL EVENT / BUDGET ACCOUNTING (per arm)")
print("=" * 78)
hdr = f"{'arm':>10} {'term':>5} {'complete':>8} {'unique':>6} {'accept':>6} {'len_incomp':>10} {'%tok_waste':>10} {'mean_tok/term':>13}"
print(hdr)
tot = defaultdict(int)
for k, v in rows.items():
    ev = v["events"]; su = v["summary"]
    n_term = su["terminal_events"]
    tik = sum(1 for e in ev if e.get("reason") == "length_incomplete")
    # token waste: tokens spent on episodes that never produced a complete formula
    comp = su["completed_formulas"]
    tokens = su["token_steps"]
    waste = 1 - sum(e.get("token_step", 0) for e in ev if e.get("reason") != "length_incomplete") / tokens
    print(f"{k[0]+str(k[1]):>10} {n_term:>5} {comp:>8} {su['unique_formulas']:>6} "
          f"{su['reasons'].get('accepted',0):>6} {su['reasons'].get('length_incomplete',0):>10} "
          f"{100*waste:>9.1f}% {tokens/n_term:>13.2f}")
    for r, c in su["reasons"].items():
        tot[r] += c
    tot["_term"] += n_term; tot["_tok"] += tokens; tot["_comp"] += comp
print("\nTOTAL reasons:", dict(tot))

print()
print("=" * 78)
print("B. REWARD STRUCTURE ON ACCEPTED EVENTS")
print("=" * 78)
acc = [e for v in rows.values() for e in v["events"] if e.get("reason") in ("accepted", "accepted_with_eviction")]
print(f"accepted events: {len(acc)}")
rew = [e["reward"] for e in acc]
lev = [e["combination_train_pearson_ic"] for e in acc]
delta = [e["delta_combination_train_pearson_ic"] for e in acc if e["delta_combination_train_pearson_ic"] is not None]
prev = [e["previous_combination_train_pearson_ic"] for e in acc if e["previous_combination_train_pearson_ic"] is not None]
def d(x): return f"mean={st.mean(x):+.6f} sd={st.pstdev(x):.6f} min={min(x):+.6f} max={max(x):+.6f}"
print("reward (= combination IC level) ", d(rew))
print("previous combination IC       ", d(prev))
print("delta combination IC          ", d(delta))
print(f"\n|delta| / level ratio (median): {st.median([abs(x) for x in delta]) / st.mean(lev):.4f}"
      f"   -> marginal signal is ~{100*st.median([abs(x) for x in delta])/st.mean(lev):.1f}% of the reward's own scale")
# how much of reward variance is explained by the level vs the delta
try:
    import numpy as np
    r = np.array([e["reward"] for e in acc]); dd = np.array([e["delta_combination_train_pearson_ic"] for e in acc], dtype=float)
    m = np.isfinite(dd)
    print(f"corr(reward, delta) = {np.corrcoef(r[m], dd[m])[0,1]:+.4f}")
    ic = np.array([e["single_train_pearson_ic"] for e in acc], dtype=float); mi = np.isfinite(ic)
    print(f"corr(reward, candidate single IC) = {np.corrcoef(r[mi], ic[mi])[0,1]:+.4f}")
    print(f"corr(delta, candidate single IC)  = {np.corrcoef(dd[m & mi], ic[m & mi])[0,1]:+.4f}")
    ap = np.array([e.get("pool_size", np.nan) for e in acc], dtype=float); mp = np.isfinite(ap)
    print(f"corr(reward, pool_size) = {np.corrcoef(r[mp], ap[mp])[0,1]:+.4f}")
    print(f"corr(delta, pool_size)  = {np.corrcoef(dd[m & mp], ap[m & mp])[0,1]:+.4f}")
except Exception as exc:  # pragma: no cover
    print("corr failed:", exc)

print()
print("=" * 78)
print("C. REJECTION/FAILURE REWARDS vs ACCEPTED REWARDS (what PPO is actually told)")
print("=" * 78)
allr = defaultdict(list)
for v in rows.values():
    for e in v["events"]:
        allr[e.get("reason")].append(e.get("reward"))
for r, vals in sorted(allr.items(), key=lambda kv: -len(kv[1])):
    vals = [x for x in vals if x is not None]
    if not vals:
        print(f"{r:>32} n={len(allr[r]):>4}  reward=n/a"); continue
    print(f"{r:>32} n={len(allr[r]):>4}  reward distinct={sorted(set(round(x,4) for x in vals))[:4]}")

print()
print("=" * 78)
print("D. POOL GROWTH vs CAPACITY, and train-IC monotonicity")
print("=" * 78)
for k in (("dfq", 41), ("dfq", 42), ("random", 41)):
    kinds = ["dfq", "random"]
    path = RUN / f"{k[0]}_{k[1]}"
    for cp in (0, 1024, 2048, 3072, 4096):
        p = json.load(open(path / f"pool_{cp:06d}.json"))
        if cp in (0, 4096):
            print(f"{k[0]}_{k[1]} step {cp:>4}: members={len(p['members'])}  sum|w|={sum(abs(m['weight']) for m in p['members']):.4f}")
    ev = [e for e in rows[k]["events"] if e.get("reason") in ("accepted", "accepted_with_eviction")]
    inc = [e["delta_combination_train_pearson_ic"] for e in ev]
    pos = sum(1 for x in inc if x is not None and x > 0)
    print(f"   accepted={len(ev)}  delta>0 in {pos}  "
          f"first level={ev[0]['previous_combination_train_pearson_ic']:.6f} last level={ev[-1]['combination_train_pearson_ic']:.6f}")
    print()

print("=" * 78)
print("E. WARMUP COST FROM WINDOW NESTING")
print("=" * 78)
# window warmup: a windowed op needs its window minus 1 prior rows, and nesting sums them
WIN = {"Lag": 1, "Delta": 1, "TsPct": 1, "TsMean": 1, "TsStd": 1, "TsMin": 1, "TsMax": 1, "TsSum": 1, "TsCorr": 1}
def warmup(node):
    """rows of history required before the first finite value"""
    if not isinstance(node, dict):
        return 0
    name = node["name"]
    if name not in WIN:
        return max([warmup(a) for a in node["args"] if isinstance(a, dict)] or [0])
    args = node["args"]
    w = args[-1]
    inner = max([warmup(a) for a in args[:-1] if isinstance(a, dict)] or [0])
    return inner + int(w)   # nested windows add
def depth(node):
    if not isinstance(node, dict): return 0
    name = node["name"]
    if name not in WIN: return max([depth(a) for a in node["args"] if isinstance(a, dict)] or [0])
    return 1 + max([depth(a) for a in node["args"] if isinstance(a, dict)] or [0])

wu = {"dfq": [], "random": []}
for k, v in rows.items():
    for e in v["events"]:
        if e.get("reason") != "accepted": continue
        ast_rec = None
        # formula string parse is unavailable here; use pool snapshots instead (below)
    p = json.load(open(RUN / f"{k[0]}_{k[1]}" / "pool_004096.json"))
    for m in p["members"]:
        wu[k[0]].append((warmup(m["ast"]), depth(m["ast"])))
for s, vals in wu.items():
    if not vals: continue
    warms = [w for w, _ in vals]; deps = [d_ for _, d_ in vals]
    print(f"{s:>7}: n={len(vals)}  warmup(rows) median={st.median(warms):.0f} p90={sorted(warms)[int(.9*len(warms))]} max={max(warms)}"
          f"   window-op nesting depth median={st.median(deps):.0f} max={max(deps)}")
print("\nNOTE: history_start=2023-07-05, train starts 2024-01-01 -> only ~180 rows of warm-up available.")
