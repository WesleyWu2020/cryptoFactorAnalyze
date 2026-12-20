"""Candidate-level test: does the searched pool contain any member with genuine
independent 2025 predictive power that the whole-pool-mean IC criterion cannot see?

For every distinct member admitted in the 4096 pools:
  single   : standalone 2025 Pearson IC of the normalized formula
  marginal : mean daily paired IC of  blend(A, f, w=0.10) - IC(A)   [same paired days]
  t        : HAC(3)-flavoured t of the daily marginal series (plain mean/sd*sqrt(n/3))
  redund   : mean daily |rho| with the A composite
  cover    : share of validation days with a usable cross-section of f
"""
import json, sys
from pathlib import Path

ROOT = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze")
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from Reinforcement_Learning.grammar import Grammar, Evaluator
from Reinforcement_Learning.market import Stage, _eligible, validation_pearson
from Reinforcement_Learning.pool import normalize, daily_ic, finite_mean
from Reinforcement_Learning.mining import marginal as M

RUN = ROOT / "Reinforcement_Learning/runs/dfq_2024_train_2026_heldout"
config = json.loads((RUN / "config.json").read_text())
grammar = Grammar(config["max_tokens"], config["window_copies"])

val = Stage(RUN / "market_snapshot.h5", config, "validation")
print("valid", val.data_summary(), flush=True)
eligible = val.eligible.to_numpy()
labels = val.labels.to_numpy()
sample = val.sample

base0 = json.loads((RUN / "dfq_41" / "pool_000000.json").read_text())["members"]
A_panel = val.values([base0], grammar)
A_num = A_panel.to_numpy()
A_ic_daily = daily_ic(A_num[sample], labels[sample])[0]

members = {}
for strat in ("dfq", "random"):
    for seed in config["seeds"]:
        for m in json.loads((RUN / f"{strat}_{seed}" / "pool_004096.json").read_text())["members"]:
            members.setdefault(m["formula"], m)
init_names = {m["name"] for m in base0}
added = [m for f, m in members.items() if m["name"] not in init_names]
print(f"distinct added members across the 10 step-4096 pools: {len(added)}")

def signif(series):
    x = series[np.isfinite(series)]
    if len(x) < 10: return float("nan"), float("nan")
    # effective n ~ n/3 for 3-day overlapping labels
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x) / 3))
    return float(x.mean()), float(t)

rows = []
import contextlib, io
for i, m in enumerate(added):
    node = grammar.parse_rpn(("BEG", *m["rpn"], "SEP"))
    with contextlib.redirect_stdout(io.StringIO()):
        raw = val.evaluator(node).to_numpy(dtype=float)
    z = normalize(raw, eligible, fill=True)
    single = finite_mean(daily_ic(z[sample], labels[sample])[0])
    blend = 0.9 * np.where(np.isfinite(A_num), A_num, 0.0) + 0.1 * np.where(np.isfinite(z), z, 0.0)
    ic_b = daily_ic(blend[sample], labels[sample])[0]
    ic_a = A_ic_daily
    ok = np.isfinite(ic_b) & np.isfinite(ic_a)
    series = np.full_like(ic_a, np.nan)
    series[ok] = ic_b[ok] - ic_a[ok]
    mu, t = signif(series)
    # redundancy: mean daily |corr| with A
    pair = np.isfinite(z) & np.isfinite(A_num) & eligible
    zc = np.where(pair, z, np.nan); ac = np.where(pair, A_num, np.nan)
    rho = daily_ic(zc[sample], ac[sample])[0]
    redund = float(np.nanmean(np.abs(rho))) if np.isfinite(rho).any() else float("nan")
    cover = float(np.isfinite(z[sample]).sum(axis=1).__gt__(2).mean())
    rows.append({"formula": m["formula"], "single": single, "marginal": mu, "t": t,
                 "redundancy": redund, "coverage": cover})
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(added)}", flush=True)

df = pd.DataFrame(rows)
df.to_csv("/sessions/modest-nice-bell100733/mnt/outputs/dfq_oos/member_2025_scan.csv", index=False)
print()
print(f"A (2025 full-year IC) = {float(np.nanmean(A_ic_daily)):.6f}")
print(f"members scanned = {len(df)}")
print(f"standalone single IC  : mean={df.single.mean():+.4f} sd={df.single.std():.4f} "
      f"p90={df.single.quantile(.9):+.4f} max={df.single.max():+.4f}")
print(f"marginal (blend A+10%): mean={df.marginal.mean():+.5f} sd={df.marginal.std():.5f} "
      f"max={df.marginal.max():+.5f}")
print(f"  positive: {(df.marginal>0).sum()}/{len(df)}   t>1.96: {(df.t>1.96).sum()}   t<-1.96: {(df.t<-1.96).sum()}")
print(f"redundancy with A     : median={df.redundancy.median():.3f} p10={df.redundancy.quantile(.1):.3f}")
print(f"coverage              : median={df.coverage.median():.3f}  >=0.95: {(df.coverage>=0.95).sum()}")
print()
print("would pass the implemented-but-unused mining.gate.selection_gate rules (marginal CI, residual CI, redundancy<0.70, coverage>=0.95)?")
print("  redundancy < 0.70 :", int((df.redundancy < 0.70).sum()))
print("  coverage  >= 0.95 :", int((df.coverage >= 0.95).sum()))
print("  |t| > 1.96        :", int((df.t.abs() > 1.96).sum()))
print("  all three         :", int(((df.redundancy < 0.70) & (df.coverage >= 0.95) & (df.t.abs() > 1.96)).sum()))
print()
print("top 8 by |t| on the 2025 marginal (retrospective, not a selection result):")
print(df.reindex(df.t.abs().sort_values(ascending=False).index).head(8)[
    ["single", "marginal", "t", "redundancy", "coverage", "formula"]].to_string(index=False, max_colwidth=60))
