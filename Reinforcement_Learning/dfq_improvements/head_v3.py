"""DFQ v3: information-ceiling diagnostics and corrected A2 validation.

Priority 1 diagnostics
----------------------
* standalone 2024 full-cost net for every frozen candidate (selection gate);
* 2025/2026 full-pool paired net increments and PPO-vs-random permutation
  tests (random draws from the 291-candidate pool);
* walk-forward linear/GBM information-ceiling check on the same D2 features;
* cost/weight decomposition of the 2026 IC-gate passers.

Priority 2 validation
---------------------
* A2 new-member magnitude is 10% of the base *gross* score weight
  (``0.1 * sum(abs(weight))``), not 10% of the mean member weight;
* candidates must pass the 2024 standalone full-cost net gate before the
  diversity pass;
* primary family gate is a paired daily full-cost net block-bootstrap max-t,
  with IC max-t retained as an auxiliary gate and MDE/power reported;
* a trailing signal-smoothing comparison (5/10/20 days) is run on the head.

The search and Full rescore are reused unchanged from the v2 run
(``dfq_robust_head_2026_12_15``); this module verifies their hashes and records
them in ``prereg.json``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import joint, joint_head, net_eval, robust_head as rh
from Reinforcement_Learning.dfq_robustness import annual, common, evaluate, selection
from Reinforcement_Learning.pool import daily_ic, normalize

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_head_v3_2026_12_15"
SOURCE = joint_head.RUN
VERSION = joint_head.VERSION
SEEDS = joint.SEEDS
ARM_POLICY = joint.ARM_POLICY
START = common.START
TRAIN_END = joint_head.TRAIN_END
VAL_START = annual.VALIDATION
VAL_END = joint_head.VAL_END
TEST_START = annual.TEST
TEST_END = joint_head.TEST_END
DIVERSITY = joint_head.DIVERSITY
NET_BLOCK = 5
NET_DRAWS = 10000
NET_ECONOMIC_FLOOR = 2.0
SMOOTH_WINDOWS = (5, 10, 20)
MDE_Z = 1.959963984540054 + 0.8416212335729143  # two-sided 5%, 80% power


def _source_paths():
    return {"frozen_candidates.json": SOURCE / "frozen_candidates.json",
            "full_scores.json": SOURCE / "full_scores.json",
            "shortlist.json": SOURCE / "shortlist.json",
            "search_arms.csv": SOURCE / "search_arms.csv"}


def _source_hashes():
    return {name: runner.digest(path) for name, path in _source_paths().items() if path.exists()}


def _source_shortlist():
    return runner.load(SOURCE / "shortlist.json")


def _base_members():
    return _source_shortlist()["base"]


def _minimal_row(row):
    keys = ("key", "arm", "formula", "ast", "rpn", "direction", "family", "lead", "skeleton")
    return {key: row.get(key) for key in keys}


def _member(row):
    return {"name": f"{row['arm']}_{row['key'][:8]}", "formula": row["formula"],
            "ast": row["ast"], "rpn": row["rpn"],
            "weight": float(np.sign(row["direction"]) * 0.1)}


def _public_base(base):
    return [{key: member.get(key) for key in ("name", "formula", "ast", "rpn", "weight")}
            for member in base]


def _seed_base(seed):
    return [{"name": f"{arm}_{index:03d}", "formula": row["formula"], "ast": row["ast"],
             "rpn": row["rpn"], "weight": float(np.sign(row["direction"]) * 0.1)}
            for arm in ARM_POLICY for index, row in enumerate(
                sorted([r for r in seed if r["arm"] == arm], key=lambda r: r["rank_in_arm"]), 1)]


def _code_hashes():
    files = joint.code_hashes()
    for name in ("net_eval.py", "head_v3.py", "ceiling.py", "diagnostics.py"):
        path = Path(__file__).resolve().parent / name
        if path.exists():
            files[str(path.relative_to(ROOT))] = runner.digest(path)
    return files


# ----------------------------------------------------------------- registration
def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shortlist = _source_shortlist()
    base = _public_base(shortlist["base"])
    magnitudes = net_eval.magnitude_stats(base)
    info = joint_head.snapshot_info()
    design = {
        "registered_on": "2026-12-15",
        "scope": "historical development: 2024 candidate gate, 2025 validation, 2026 check",
        "data_version": VERSION,
        "data": info,
        "source_run": str(SOURCE.relative_to(ROOT)),
        "source_artifacts": _source_hashes(),
        "search_and_rescore": "reused unchanged from source run (291 frozen candidates)",
        "candidate_pool": 291,
        "priority1_diagnostics": {
            "information_ceiling": "ridge and histogram gradient boosting on the same 23 D2 features; "
                                   "cross-sectional rank features and rank labels; 5-day embargo; "
                                   "periods 2024H2 (fit 2024H1), 2025 (fit 2024), 2026 (fit 2024-2025)",
            "ppo_marginal_value": "2025/2026 full-pool monthly delta-IC permutations (v1 2025 rolling "
                                  "scores and recomputed 2026 at the old magnitude) plus the v2 "
                                  "shortlist PPO-minus-random paired daily net series",
            "cost_decomposition": "standalone and old/new A2 decomposition for 2026 IC passers",
        },
        "priority2_changes": {
            "magnitude_old": magnitudes["old"],
            "magnitude_new": magnitudes["new"],
            "magnitude_rule": "0.1 * sum(abs(base weight)) (10% of base gross score weight)",
            "standalone_gate": "2024 standalone long-short full-cost mean net bp/day > 0, applied "
                               "to the 37 frozen v2 shortlist candidates (post-diversify)",
            "primary_endpoint": "paired daily full-cost net bp/day (all costs) on the A2 combined "
                                "account vs base; 5-day circular block bootstrap within calendar months, "
                                "10,000 draws, one-sided family max-t across coverage-qualified members",
            "economic_floor": "mean net >= +2 bp/day and 90% block-bootstrap lower bound > 0",
            "ic_gate": "rolling monthly delta-IC max-t retained as auxiliary (10,000 draws, 5-day blocks)",
            "mde": "MDE(80% power, two-sided 5%) = 2.8016 * block-bootstrap SE; power(+2bp/day) reported",
            "smoothing": "causal trailing rolling mean 5/10/20 days for top-5 per arm, new magnitude",
            "coverage": "monthly coverage >= 0.70, >=15 IC days, all 12/11 months valid",
        },
        "diversity": {**asdict(DIVERSITY),
                      "order": "global greedy by (-robust_reward, len(rpn), key, arm), after standalone gate"},
        "robust_head": {"tau": "80th percentile of 2024 Full rewards (training candidates only)",
                        "rule": "unchanged from v2 (dispersion, sign_break, tail_excess penalty)"},
        "inference": "2025 and 2026 are historical checks; no untouched-forward claim",
        "code": _code_hashes(),
    }
    path = out / "prereg.json"
    if path.exists():
        prior = runner.load(path)
        a = {key: value for key, value in prior.items() if key != "code"}
        b = {key: value for key, value in design.items() if key != "code"}
        if a != b:
            raise RuntimeError("v3 registration changed")
        return prior
    runner.dump(path, design)
    (out / "prereg.sha256").write_text(runner.digest(path) + "\n")
    return design


# ---------------------------------------------------------------- net diagnostics
def _merge_frames(existing, new):
    if existing is None:
        return new
    return pd.concat([existing, new]).drop_duplicates("key", keep="last")


def _save_slice(path, frame):
    frame.to_csv(path, index=False)


def diagnose_net(out=RUN, workers=2, limit=None):
    """2024 standalone full-cost net for the frozen v2 shortlist (gate input)."""
    out = Path(out)
    folder = out / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    registration(out)
    base = _public_base(_base_members())
    shortlist = _source_shortlist()
    rows = [_minimal_row(item) for item in shortlist["accepted"]]
    if limit:
        rows = rows[:int(limit)]
    path = folder / "standalone_2024.csv"
    existing = pd.read_csv(path) if path.exists() else None
    done = set(existing["key"]) if existing is not None else set()
    pending = [row for row in rows if row["key"] not in done]
    if not pending:
        print(f"standalone_2024: exists ({len(done)})", flush=True)
        return folder
    started = time.perf_counter()
    records, _, _ = net_eval.run_candidates(
        "train", base, START, TRAIN_END, pending, modes=("standalone",),
        workers=workers, need_base=False, chunk=1, save_daily=False, label="standalone_2024")
    frame = net_eval.records_frame(records)
    frame = _merge_frames(existing, frame)
    _save_slice(path, frame)
    print(f"standalone_2024: {len(records)} evaluated in {time.perf_counter() - started:.1f}s", flush=True)
    return folder


# ---------------------------------------------------------------------- ranking
def _standalone_table(folder):
    path = folder / "standalone_2024.csv"
    if not path.exists():
        return None
    return pd.read_csv(path).set_index("key")


def rank(out=RUN, workers=2):
    """Standalone gate on the 37 frozen v2 shortlist candidates."""
    out = Path(out)
    folder = out / "diagnostics"
    registration(out)
    shortlist = _source_shortlist()
    rows = shortlist["accepted"]
    path = folder / "standalone_2024.csv"
    if path.exists():
        standalone = pd.read_csv(path).set_index("key")
    else:
        standalone = pd.DataFrame()
    pending = [row for row in rows if row["key"] not in standalone.index]
    if pending:
        records, _, _ = net_eval.run_candidates(
            "train", _public_base(shortlist["base"]), START, TRAIN_END,
            [_minimal_row(row) for row in pending], modes=("standalone",),
            workers=workers, need_base=False, chunk=1, save_daily=False, label="standalone")
        frame = net_eval.records_frame(records)
        frame.to_csv(folder / "standalone_2024.csv", index=False)
        standalone = frame.set_index("key")
    audited = []
    for row in rows:
        value = None
        if row["key"] in standalone.index:
            entry = standalone.loc[row["key"], "standalone_net_bp"]
            value = float(entry) if pd.notna(entry) else None
        accepted = value is not None and value > 0
        audited.append({"key": row["key"], "arm": row["arm"], "formula": row["formula"],
                        "rank_in_arm": row["rank_in_arm"], "robust_reward": row["robust_reward"],
                        "standalone_net_2024": value,
                        "reason": "accepted" if accepted else "standalone_net<=0",
                        "standalone_turnover_2024": (
                            float(standalone.loc[row["key"], "standalone_turnover"])
                            if row["key"] in standalone.index
                            and pd.notna(standalone.loc[row["key"], "standalone_turnover"]) else None)})
        row["standalone_net_2024"] = value
        row["standalone_turnover_2024"] = audited[-1]["standalone_turnover_2024"]
        row["gate"] = audited[-1]["reason"]
    pd.DataFrame(audited).to_csv(out / "gate_audit.csv", index=False)
    accepted = [row for row in rows if row["gate"] == "accepted"]
    for row in accepted:
        row["rank_in_arm"] = 0
    for arm in ARM_POLICY:
        ordered = sorted([row for row in accepted if row["arm"] == arm],
                         key=lambda row: (-row["robust_reward"], len(row["rpn"]), row["key"]))
        for index, row in enumerate(ordered, 1):
            row["rank_in_arm"] = index
    # Pairwise overlap report among accepted (standalone 2024 targets).
    market = joint_head.data_market("train")
    targets, base_targets, base_members, _ = joint_head.train_targets(market, accepted)
    del market
    book = rh.OverlapBook(targets)
    pairs = []
    for index, left in enumerate(accepted):
        for right in accepted[index + 1:]:
            pairs.append({"left_arm": left["arm"], "left_key": left["key"],
                          "right_arm": right["arm"], "right_key": right["key"],
                          "overlap": book.signed_overlap(left["key"], right["key"])})
    pd.DataFrame(pairs).to_csv(out / "shortlist_overlaps.csv", index=False)
    table = pd.DataFrame(audited)
    table.to_csv(out / "robust_scores.csv", index=False)
    magnitudes = net_eval.magnitude_stats(_public_base(base_members or _base_members()))
    body = {"prereg_sha256": runner.digest(out / "prereg.json"), "tau": shortlist.get("tau"),
            "magnitude": magnitudes, "diversity": asdict(DIVERSITY),
            "counts": {arm: sum(1 for row in accepted if row["arm"] == arm) for arm in ARM_POLICY},
            "base": _public_base(base_members or _base_members()), "accepted": accepted,
            "validation_opened": False,
            "standalone_gate": {"rule": "2024 standalone full-cost mean net bp/day > 0",
                                "passed": len(accepted), "source_shortlist": len(rows)}}
    runner.dump(out / "shortlist.json", body)
    print("shortlist", body["counts"], "skeletons", len({row['skeleton'] for row in accepted}),
          "magnitude", magnitudes["new"], "gate passed", len(accepted), "of", len(rows), flush=True)
    return body


# ----------------------------------------------------------- net family gate
def _normal_cdf(value):
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def max_test_net(series_map, *, draws=NET_DRAWS, block=NET_BLOCK, seed=20261215):
    """Paired daily net-bp block-bootstrap max-t across a candidate family.

    ``series_map`` maps keys to daily full-cost net increment series (already
    restricted to the evaluation window).  Segments are calendar months; a
    circular block bootstrap within each month is shared across candidates.
    """
    keys = list(series_map)
    if not keys:
        return {"family": 0, "cutoff": None, "draws": draws, "block": block, "rows": {}}
    index = next(iter(series_map.values())).index
    months = index.to_period("M")
    segments = [np.where(months == month)[0] for month in pd.unique(months)]
    rng = np.random.default_rng(seed)
    weights = []
    for segment in segments:
        n = len(segment)
        starts = rng.integers(n, size=(draws, (n + block - 1) // block))
        picks = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
        frequency = np.zeros((draws, n))
        np.add.at(frequency, (np.arange(draws)[:, None], picks), 1.0)
        weights.append(frequency)
    maximum = np.full(draws, -np.inf)
    rows = {}
    for key in keys:
        values = series_map[key].reindex(index).to_numpy(dtype=float)
        finite = np.isfinite(values)
        points = float(np.nanmean(values))
        boot = np.zeros(draws)
        for segment, frequency in zip(segments, weights, strict=True):
            part = values[segment]
            good = finite[segment]
            denom = frequency @ good.astype(float)
            sample = frequency @ np.nan_to_num(part)
            boot += np.divide(sample, denom, out=np.full(draws, np.nan),
                              where=denom > 0) / len(segments)
        valid = np.isfinite(boot)
        se = float(boot[valid].std(ddof=1)) if valid.sum() > 10 else None
        if se and se > 0:
            t_value = points / se
            maximum[valid] = np.maximum(maximum[valid], (boot[valid] - points) / se)
            low, high = np.quantile(boot[valid], [0.05, 0.95])
            mde = MDE_Z * se
            power = _normal_cdf((NET_ECONOMIC_FLOOR / se) - 1.959963984540054) \
                + _normal_cdf((-NET_ECONOMIC_FLOOR / se) - 1.959963984540054)
        else:
            t_value, low, high, mde, power = None, None, None, None, None
        rows[key] = {"point_bp": points, "se": se, "t": t_value, "low90": low, "high90": high,
                     "mde_bp": mde, "power_2bp": power}
    finite = np.isfinite(maximum)
    if finite.sum() < 0.95 * draws:
        cutoff = None
    else:
        cutoff = float(np.quantile(maximum[finite], 0.90))
    for row in rows.values():
        row["max_t_pass"] = bool(cutoff is not None and row["t"] is not None
                                 and row["t"] > cutoff and row["point_bp"] > 0)
    return {"family": len(keys), "cutoff": cutoff, "draws": draws, "block": block, "rows": rows}


# ------------------------------------------------------------- period runner
def _monthly(diff):
    monthly = diff.groupby(diff.index.to_period("M")).mean()
    return monthly


def run_period(out, *, folder_name, role, start, end, inner_start, inner_outer,
               profile, workers=4):
    out = Path(out)
    shortlist = runner.load(out / "shortlist.json")
    assert shortlist["prereg_sha256"] == runner.digest(out / "prereg.json")
    folder = out / folder_name
    folder.mkdir(exist_ok=True)
    runner.dump(folder / "access.json", {
        "prereg_sha256": runner.digest(out / "prereg.json"),
        "shortlist_sha256": runner.digest(out / "shortlist.json"),
        "calendar": [str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())]})
    base = _public_base(shortlist["base"])
    mags = net_eval.magnitude_stats(base)
    rows = shortlist["accepted"]
    if not rows:
        raise RuntimeError("empty shortlist")
    task_rows = [_minimal_row(row) for row in rows]
    print(f"{profile}: {len(rows)} candidates, magnitude new={mags['new']:.6f}", flush=True)
    records, daily, calendar = net_eval.run_candidates(
        role, base, start, end, task_rows, modes=("overlay_new", "standalone"),
        magnitudes=mags, workers=workers, need_base=True, chunk=1, save_daily=True,
        label=f"{profile} core")
    calendar_index = pd.to_datetime(calendar)
    top_rows = [row for row in rows if int(row.get("rank_in_arm") or 0) <= 5]
    smooth_records = {}
    if top_rows:
        smooth_records, smooth_daily, _ = net_eval.run_candidates(
            role, base, start, end, [_minimal_row(row) for row in top_rows],
            modes=("smooth",), magnitudes=mags, windows=SMOOTH_WINDOWS, workers=workers,
            need_base=True, chunk=1, save_daily=True, label=f"{profile} smooth")
        for key, block in smooth_records.items():
            records[key].update({k: v for k, v in block.items()
                                 if k.startswith("smooth_")})
        for key, block in smooth_daily.items():
            daily.setdefault(key, {}).update(block)
    # ---- rolling monthly delta IC (auxiliary gate) -------------------------
    market = joint_head.data_market(role)
    generated = {"cutoff": str(TRAIN_END.date()), "base": base, "banks": []}
    _, base_scores = evaluate.basis(market, generated)
    inner = selection.Inner(market, pd.Timestamp(inner_start), pd.Timestamp(inner_outer), base_scores)
    eligible = inner.eligible
    base_values = base_scores.loc[inner.mature].to_numpy()
    rolling_rows = []
    for row in rows:
        member = _member(row)
        signed = selection.Candidate(member, row["key"], row["arm"], 0)
        raw = common.values(market, member).loc[inner.mature].to_numpy()
        z = normalize(raw, eligible, fill=True)
        joined = base_values + mags["new"] * row["direction"] * z
        ic, levels, coverage = inner.ic(raw, base_values, joined)
        record = inner.record(profile, signed, ic, levels, coverage)
        record.update({"rank_in_arm": row["rank_in_arm"], "family": row.get("family"),
                       "lead": row.get("lead"), "skeleton": row.get("skeleton"),
                       "full_reward": row.get("full_reward"),
                       "robust_reward": row.get("robust_reward"),
                       "standalone_net_2024": row.get("standalone_net_2024")})
        rolling_rows.append(record)
    ic_gate = selection.max_test(rolling_rows, inner.segments, draws=10000)
    ic_lookup = {row["ast_sha256"] if "ast_sha256" in row else row.get("key"): row
                 for row in rolling_rows}
    # inner.record stores ast_sha256; map back by formula+arm is safer
    ic_lookup = {(row["arm"], row["formula"]): row for row in rolling_rows}
    # ---- net series & max-t ------------------------------------------------
    window = calendar_index[(calendar_index >= pd.Timestamp(start))
                            & (calendar_index <= pd.Timestamp(end))]
    series_map = {}
    for row in rows:
        values = daily.get(row["key"], {}).get("overlay_new")
        if values is None:
            continue
        series = pd.Series(values, index=calendar_index).loc[window]
        series_map[row["key"]] = series
    valid_keys = []
    for row in rows:
        record = ic_lookup.get((row["arm"], row["formula"]), {})
        if bool(record.get("valid")):
            valid_keys.append(row["key"])
    net_gate = max_test_net({key: series_map[key] for key in valid_keys if key in series_map})
    # ---- flatten backtest table -------------------------------------------
    backtest_rows = []
    for row in rows:
        record = records.get(row["key"], {})
        ic_record = ic_lookup.get((row["arm"], row["formula"]), {})
        series = series_map.get(row["key"])
        stats = joint_head.block_stats(series, block=10, draws=4000) if series is not None else {}
        monthly = series.groupby(series.index.to_period("M")).mean() if series is not None else pd.Series(dtype=float)
        quarterly = series.groupby(series.index.to_period("Q")).mean() if series is not None else pd.Series(dtype=float)
        net_row = net_gate["rows"].get(row["key"], {})
        overlay = record.get("overlay_new") or {}
        standalone = record.get("standalone") or {}
        backtest_rows.append({
            "profile": profile, "key": row["key"], "arm": row["arm"],
            "rank_in_arm": row["rank_in_arm"], "formula": row["formula"],
            "family": row.get("family"), "lead": row.get("lead"),
            "skeleton": row.get("skeleton"), "full_reward": row.get("full_reward"),
            "robust_reward": row.get("robust_reward"),
            "head_penalty": row.get("head_penalty"),
            "standalone_net_2024": row.get("standalone_net_2024"),
            "standalone_net_bp": standalone.get("net_bp"),
            "standalone_price_bp": standalone.get("price_pnl_bp"),
            "standalone_fee_bp": standalone.get("fee_bp"),
            "standalone_slip_bp": standalone.get("slip_bp"),
            "standalone_funding_bp": standalone.get("funding_bp"),
            "standalone_turnover": standalone.get("turnover"),
            "mean_bp": stats.get("mean"),
            "low90": stats.get("low90"), "high90": stats.get("high90"),
            "params_se": stats.get("se"), "block_t": stats.get("t"),
            "days": stats.get("days"),
            "positive_months": int((monthly > 0).sum()), "months": int(len(monthly)),
            "positive_quarters": int((quarterly > 0).sum()), "quarters": int(len(quarterly)),
            "turnover_mean": overlay.get("turnover"),
            "price_pnl_bp": overlay.get("price_pnl_bp"),
            "funding_bp": overlay.get("funding_bp"),
            "fee_bp": overlay.get("fee_bp"), "slip_bp": overlay.get("slip_bp"),
            "monthly_delta_ic": (float(np.nanmean(ic_record.get("series", [np.nan])))
                                 if ic_record.get("series") is not None else None),
            "ic_t": ic_record.get("t"), "ic_max_t_pass": ic_record.get("max_t_pass"),
            "coverage_valid": ic_record.get("valid"),
            "net_t": net_row.get("t"), "net_se": net_row.get("se"),
            "net_mde_bp": net_row.get("mde_bp"), "net_power_2bp": net_row.get("power_2bp"),
            "net_low90_boot": net_row.get("low90"), "net_high90_boot": net_row.get("high90"),
            "net_max_t_pass": net_row.get("max_t_pass"),
            "economic_pass": bool(stats.get("mean") is not None
                                  and stats["mean"] >= NET_ECONOMIC_FLOOR
                                  and stats.get("low90") is not None and stats["low90"] > 0),
            "net_increment": stats.get("mean"),
        })
        # smoothing rows
        for window_size in SMOOTH_WINDOWS:
            mode = f"smooth_{window_size}"
            block = record.get(mode)
            if block and mode in daily.get(row["key"], {}):
                s = pd.Series(daily[row["key"]][mode], index=calendar_index).loc[window]
                sstats = joint_head.block_stats(s, block=10, draws=4000)
                backtest_rows[-1][f"smooth_{window_size}_mean_bp"] = sstats["mean"]
                backtest_rows[-1][f"smooth_{window_size}_low90"] = sstats["low90"]
                backtest_rows[-1][f"smooth_{window_size}_high90"] = sstats["high90"]
    frame = pd.DataFrame(backtest_rows)
    # old-magnitude comparison from the frozen v2 backtest
    old_path = SOURCE / ("validation/backtest_2025.csv" if profile == "2025"
                         else "test/backtest_2026.csv")
    if old_path.exists():
        old = pd.read_csv(old_path)
        old = old[old.get("kind", "") == "candidate"] if "kind" in old.columns else old
        old_cols = {column: f"old_{column}" for column in
                    ("mean_bp", "low90", "high90", "positive_months", "positive_quarters") if column in old}
        old = old[["key"] + list(old_cols)].rename(columns=old_cols)
        frame = frame.merge(old, on="key", how="left")
    frame.to_csv(folder / f"backtest_{profile}.csv", index=False)
    pd.DataFrame({key: pd.Series(values["overlay_new"], index=calendar_index)
                  for key, values in daily.items() if "overlay_new" in values}).to_parquet(
        folder / f"daily_diffs_{profile}.parquet")
    rolling_table = pd.DataFrame([{key: value for key, value in row.items() if key != "series"}
                                  for row in rolling_rows])
    rolling_table.to_csv(folder / "rolling_summary.csv", index=False)
    pd.DataFrame([dict(row, series=np.asarray(row["series"], dtype=float).tolist())
                  for row in rolling_rows]).to_parquet(folder / "rolling_scores.parquet", index=False)
    runner.dump(folder / "gates.json", {"net": net_gate, "ic": ic_gate, "magnitude": mags})
    selected = {arm: [row.key for row in frame.itertuples()
                      if row.arm == arm and bool(row.net_max_t_pass) and row.mean_bp > 0]
                for arm in ARM_POLICY}
    runner.dump(folder / "selected.json", {"selected": selected})
    summary = []
    for arm in ARM_POLICY:
        part = frame[frame.arm == arm]
        summary.append({
            "arm": arm, "evaluated": len(part),
            "coverage_valid": int(part.coverage_valid.fillna(False).astype(bool).sum()),
            "net_max_t_pass": int(part.net_max_t_pass.fillna(False).astype(bool).sum()),
            "economic_pass": int(part.economic_pass.fillna(False).astype(bool).sum()),
            "ic_max_t_pass": int(part.ic_max_t_pass.fillna(False).astype(bool).sum()),
            "positive_net": int((part.mean_bp > 0).sum()),
            "median_net_bp": float(part.mean_bp.median()) if len(part) else None,
            "standalone_positive": int((part.standalone_net_bp > 0).sum()),
            "selected": len(selected.get(arm, [])),
        })
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(folder / "summary.csv", index=False)
    runner.dump(folder / "summary.json", {"arms": summary, "gates": {"net": net_gate, "ic": ic_gate},
                                          "magnitude": mags, "selected": selected})
    print(f"{profile} net gate: { {k: v for k, v in net_gate.items() if k != 'rows'} }", flush=True)
    print(summary_frame.to_string(), flush=True)
    del market
    return summary_frame, frame


def validate(out=RUN, workers=4):
    return run_period(out, folder_name="validation", role="validation", start=VAL_START,
                      end=VAL_END, inner_start=VAL_START, inner_outer=TEST_START,
                      profile="2025", workers=workers)


def test(out=RUN, workers=4):
    return run_period(out, folder_name="test", role="test", start=TEST_START,
                      end=TEST_END, inner_start=TEST_START,
                      inner_outer=pd.Timestamp("2026-12-01"), profile="2026", workers=workers)


# ----------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "diagnose-net", "rank", "validate", "test",
                                         "ceiling", "diagnose", "report"))
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.stage == "freeze":
        registration(args.out)
    elif args.stage == "diagnose-net":
        diagnose_net(args.out, workers=args.workers, limit=args.limit)
    elif args.stage == "rank":
        rank(args.out, workers=args.workers)
    elif args.stage == "validate":
        validate(args.out, workers=args.workers)
    elif args.stage == "test":
        test(args.out, workers=args.workers)
    elif args.stage == "ceiling":
        from Reinforcement_Learning.dfq_improvements import ceiling
        ceiling.run(args.out)
    elif args.stage == "diagnose":
        from Reinforcement_Learning.dfq_improvements import diagnostics
        diagnostics.run(args.out, workers=args.workers)
    elif args.stage == "report":
        from Reinforcement_Learning.dfq_improvements import report_v3
        report_v3.write_report(args.out)
    elif args.stage == "report":
        from Reinforcement_Learning.dfq_improvements import report_v3
        report_v3.write_report(args.out)


if __name__ == "__main__":
    main()
