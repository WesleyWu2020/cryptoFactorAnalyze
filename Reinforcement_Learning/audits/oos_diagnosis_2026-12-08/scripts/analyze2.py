"""Second pass: budget accounting, coverage, dedupe, and the reward-vs-quality test."""
import json, statistics as st
from pathlib import Path
from collections import Counter

RUN = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze/Reinforcement_Learning/runs/dfq_2024_train_2026_heldout")
seeds = [41, 42, 43, 44, 45]
arms = [(s, k) for s in ("dfq", "random") for k in seeds]

def events(strat, seed):
    out = []
    with (RUN / f"{strat}_{seed}" / "candidates.jsonl").open() as f:
        for line in f:
            out.append(json.loads(line))
    return out

print("=" * 78)
print("F. PER-EPISODE LENGTH AND TOKEN EFFICIENCY")
print("=" * 78)
print(f"{'arm':>9} {'episodes':>8} {'complete%':>10} {'tok/ep':>7} {'tok per complete formula':>25} {'end=SEP':>8}")
for st_, sd in arms:
    ev = events(st_, sd)
    lens = []
    prev = 0
    cum = [e["token_step"] for e in ev]
    lens = [b - a for a, b in zip([0] + cum[:-1], cum)]
    comp = sum(1 for e in ev if e["formula"] is not None)
    sep = sum(1 for e in ev if e.get("end") == "sep")
    print(f"{st_+str(sd):>9} {len(ev):>8} {100*comp/len(ev):>9.1f}% {st.mean(lens):>7.2f} "
          f"{st.mean(lens)*len(ev)/max(comp,1):>25.1f} {sep:>8}")

print()
print("=" * 78)
print("G. COVERAGE OF RETAINED MEMBERS (raw IC valid days; train window ~341 mature dates)")
print("=" * 78)
for strat in ("dfq", "random"):
    days = []
    for s in seeds:
        for e in events(strat, s):
            if e.get("reason") == "accepted" and e.get("raw_ic_valid_days") is not None:
                days.append(e["raw_ic_valid_days"])
    if not days: continue
    days.sort()
    n = len(days)
    q = lambda p: days[min(n-1, int(p*n))]
    print(f"{strat:>7}: n={n}  p10={q(.1)} p25={q(.25)} median={q(.5)} p75={q(.75)} p90={q(.9)} max={days[-1]}")
    print(f"         members with <25% of train dates: {sum(1 for d in days if d < 85)}/{n}"
          f"   <10%: {sum(1 for d in days if d < 34)}/{n}")

print()
print("=" * 78)
print("H. ACCEPTED MEMBERS WHOSE DELTA <= 0 (still admitted, still rewarded, never removed)")
print("=" * 78)
for strat in ("dfq", "random"):
    acc = [e for s in seeds for e in events(strat, s) if e.get("reason") in ("accepted", "accepted_with_eviction")]
    d = [e["delta_combination_train_pearson_ic"] for e in acc if e["delta_combination_train_pearson_ic"] is not None]
    print(f"{strat:>7}: accepted={len(acc)}  with delta available={len(d)}  delta<=0: {sum(1 for x in d if x <= 0)}"
          f" ({100*sum(1 for x in d if x <= 0)/len(d):.1f}%)  "
          f"mean delta={st.mean(d):+.6f}  sd={st.pstdev(d):.6f}")

print()
print("=" * 78)
print("I. FORMULA DEDUPE ACROSS THE WHOLE RUN")
print("=" * 78)
allf = {}
for strat in ("dfq", "random"):
    fs = [e["formula"] for s in seeds for e in events(strat, s) if e.get("reason") == "accepted"]
    allf[strat] = fs
    print(f"{strat:>7}: accepted events={len(fs)}  distinct formulas={len(set(fs))}")
both = set(allf["dfq"]) & set(allf["random"])
print(f"distinct formulas shared by both arms: {len(both)}")
allform = set(allf['dfq']) | set(allf['random'])
print(f"distinct formulas across both arms: {len(allform)}")
top = Counter(allf["dfq"] + allf["random"]).most_common(5)
print("most repeated formulas:")
for f, c in top:
    print(f"  x{c} {f[:110]}")

print()
print("=" * 78)
print("J. IS 'reward' A RELIABLE PROXY FOR 'the candidate is good'?")
print("=" * 78)
import numpy as np
acc = [(strat, e) for strat in ("dfq", "random") for s in seeds for e in events(strat, s)
       if e.get("reason") in ("accepted", "accepted_with_eviction")]
rew = np.array([e["reward"] for _, e in acc])
delta = np.array([e["delta_combination_train_pearson_ic"] if e["delta_combination_train_pearson_ic"] is not None
                  else np.nan for _, e in acc])
pool = np.array([e.get("pool_size", np.nan) for _, e in acc], dtype=float)
sic = np.array([e["single_train_pearson_ic"] if e["single_train_pearson_ic"] is not None
                else np.nan for _, e in acc], dtype=float)
m = np.isfinite(delta) & np.isfinite(pool) & np.isfinite(sic)
print(f"n usable = {m.sum()}")
for name, x in (("pool_size", pool[m]), ("delta", delta[m]), ("single_ic", sic[m])):
    print(f"  corr(reward, {name:>9}) = {np.corrcoef(rew[m], x)[0,1]:+.4f}")
# regression: reward ~ a + b*pool_size
A = np.column_stack([np.ones(m.sum()), pool[m]])
coef, *_ = np.linalg.lstsq(A, rew[m], rcond=None)
pred = A @ coef
ss_res = ((rew[m]-pred)**2).sum(); ss_tot = ((rew[m]-rew[m].mean())**2).sum()
print(f"  reward = {coef[0]:.5f} + {coef[1]:.6f} * pool_size   R^2 = {1-ss_res/ss_tot:.4f}")
A2 = np.column_stack([A, delta[m]])
coef2, *_ = np.linalg.lstsq(A2, rew[m], rcond=None)
pred2 = A2 @ coef2
print(f"  + delta term: coef_delta = {coef2[2]:.6f}  R^2 = {1-((rew[m]-pred2)**2).sum()/ss_tot:.4f}")
print()
print("Interpretation target: how many of the reward's sd is genuinely about the new candidate?")
print(f"  sd(reward) = {rew.std():.6f}; sd(delta) = {np.nanstd(delta):.6f}; ratio = {np.nanstd(delta)/rew.std():.3f}")
