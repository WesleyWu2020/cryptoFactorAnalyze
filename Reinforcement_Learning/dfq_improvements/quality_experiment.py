"""Build immutable D1/D2 snapshots and replay the baseline candidate bank."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import feature_quality, panels, protocol
from Reinforcement_Learning.dfq_robustness import annual, common, evaluate, selection
from Reinforcement_Learning.grammar import EXT_FEATURES, Evaluator, Node
from Reinforcement_Learning.mining.features_5m import excluded_days, load_bars
from Reinforcement_Learning.mining.snapshot_ext import read_feature_panels
from Reinforcement_Learning.pool import normalize

ANNUAL = common.BASE.parent / "dfq_robustness_annual_2024_2025_2026_2026_12_13"
TAIL = common.BASE / "inputs/binance_5m_tail"
CUTS = {"validation": ("2024-10-27", "2024-10-28", "2025-08-28", "2025-08-29", "2025-09-30"),
        "test": ("2026-03-31", "2026-09-30")}
VARIANTS = ("D1", "D2")


def snapshot(out, version, role):
    return Path(out) / f"{version}_{role}.h5"


def _assess_symbol(symbol, start, end, cutoffs, exclusions, with_tail):
    bars = load_bars(protocol.BARS, symbol, start=start, end=end if not with_tail else "2026-10-03")
    if with_tail:
        if not bars.empty:
            bars = bars.loc[bars.date.dt.normalize().le("2026-10-03")]
        tail = load_bars(TAIL / "klines", symbol, start="2026-10-04", end=end)
        if not tail.empty:
            tail = tail.loc[tail.date.dt.normalize().ge("2026-10-04")]
            bars = pd.concat([bars, tail], ignore_index=True)
    if not bars.empty and not bars.symbol.eq(symbol).all():
        raise ValueError(f"partition symbol mismatch for {symbol}")
    if not bars.empty:
        bars = bars.reset_index(drop=True)
    checked = feature_quality.assess(bars, exclusions.get(symbol, ()), start, end)
    prefixes = {}
    for cutoff in cutoffs:
        # This short independent reconstruction includes the prior natural day
        # for the overnight endpoint and uses only bars available by cutoff.
        boundary = pd.Timestamp(cutoff)
        since = boundary - pd.Timedelta(days=4)
        part = bars if bars.empty else bars.loc[bars.date.dt.normalize().between(since, boundary)]
        prefixes[cutoff] = feature_quality.assess(part, exclusions.get(symbol, ()), since, boundary)
    return symbol, checked, prefixes


def _wide(data, dates, symbols):
    return {name: panels.assemble(data, dates, symbols, name) for name in EXT_FEATURES}


def build(out, role, workers=4):
    out.mkdir(parents=True, exist_ok=True)
    end = annual.PERIODS[role][1]
    strict_path = common.source(end)
    runner.verify_artifact(strict_path.parent, strict_path.name,
                           runner.load(strict_path.parent / f"{role}_features.json")["snapshot_sha256"])
    strict = read_feature_panels(strict_path, EXT_FEATURES)
    sample = strict[EXT_FEATURES[0]]
    dates, symbols = sample.index, sample.columns
    start = dates[0]
    with_tail = role == "test"
    stop = pd.Timestamp("2026-12-06") if with_tail else end
    exclusions = {}
    for path in (protocol.EXCLUSIONS, TAIL / "quality_exclusions.json") if with_tail else (protocol.EXCLUSIONS,):
        for symbol, day in excluded_days(path):
            exclusions.setdefault(symbol, set()).add(day)
    handler = partial(_assess_symbol, start=start, end=stop, cutoffs=CUTS[role],
                      exclusions=exclusions, with_tail=with_tail)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        items = list(pool.map(handler, symbols))
    assessed = {symbol: full for symbol, full, _ in items}
    events = feature_quality.synchronize(assessed)
    events.to_csv(out / f"synchronous_{role}.csv")
    prefixes = {cut: {symbol: prefixes[cut] for symbol, _, prefixes in items} for cut in CUTS[role]}
    prefix_events = {cut: feature_quality.synchronize(part) for cut, part in prefixes.items()}
    receipt = {"strict_sha256": runner.digest(strict_path), "versions": {}, "cutoffs": {}}

    for version in VARIANTS:
        options = {"allow_synchronous": version == "D2"}
        resolved = {symbol: feature_quality.resolve(item, events, **options)
                    for symbol, item in assessed.items()}
        full = _wide({symbol: values for symbol, (values, _) in resolved.items()}, dates, symbols)
        raw_checks = pd.concat({symbol: checks for symbol, (_, checks) in resolved.items()},
                               names=["symbol", "date"])
        raw_checks.to_parquet(out / f"{version}_{role}_masks.parquet")
        raw_checks.select_dtypes(exclude="object").reset_index().to_csv(
            out / f"{version}_{role}_source_checks.csv", index=False)
        cut_report = {}
        for cut, observations in prefixes.items():
            rebuilt = {symbol: feature_quality.resolve(item, prefix_events[cut], **options)[0]
                       for symbol, item in observations.items()}
            prefix_dates = dates[(dates > pd.Timestamp(cut) - pd.Timedelta(days=4)) & (dates <= cut)]
            short = _wide(rebuilt, prefix_dates, symbols)
            cut_report[cut] = {}
            for name, values in short.items():
                metrics = panels.compare(full[name].loc[prefix_dates], values)
                if metrics["mask_mismatch"] or metrics["max_abs_diff"] > protocol.TOLERANCE:
                    raise ValueError(f"{version} prefix comparison failed at {cut} for {name}: {metrics}")
                cut_report[cut][name] = metrics
        delta = []
        for name, values in full.items():
            match = values.notna() & strict[name].notna()
            changed = match & (values - strict[name]).abs().gt(1e-10)
            delta.append({"feature": name,
                          "shared": int(match.sum().sum()), "changed_shared": int(changed.sum().sum()),
                          "restored": int((values.notna() & strict[name].isna()).sum().sum()),
                          "lost": int((values.isna() & strict[name].notna()).sum().sum())})
        pd.DataFrame(delta).to_csv(out / f"{version}_{role}_feature_deltas.csv", index=False)
        destination = snapshot(out, version, role)
        temp = destination.with_suffix(".tmp.h5")
        panels.write_panels(temp, full)
        temp.replace(destination)
        receipt["versions"][version] = runner.digest(destination)
        receipt["cutoffs"][version] = cut_report
        print(destination, flush=True)
    runner.dump(out / f"quality_{role}_receipt.json", receipt)
    return receipt


def _market_with_snapshot(market, path):
    new = copy(market)
    context = {**market.context, **{
        name: frame.reindex(index=market.open.index, columns=market.open.columns)
        for name, frame in read_feature_panels(path, EXT_FEATURES).items()}}
    new.context = context
    new.evaluator = Evaluator(context, market.eligible, features=market.evaluator.feature_names)
    return new


def _cause(node, evaluator, day, eligible):
    if not node.args:
        return node
    for child in node.args:
        if isinstance(child, Node) and (evaluator(child).loc[day].isna() & eligible).any():
            return _cause(child, evaluator, day, eligible)
    return node


def replay(out):
    bank, parent_hash = annual.load_generation(ANNUAL)
    receipt = runner.load(out / "quality_validation_receipt.json")
    strict = common.stage(common.START, annual.PERIODS["validation"][1])
    _, base = evaluate.basis(strict, bank)
    inner = selection.Inner(strict, annual.VALIDATION, annual.TEST, base)
    base_values = base.loc[inner.mature].to_numpy()
    magnitude = .1 * np.mean([abs(member["weight"]) for member in bank["base"]])
    markets = {"D0": strict}
    for version in VARIANTS:
        path = snapshot(out, version, "validation")
        runner.verify_artifact(out, path.name, receipt["versions"][version])
        markets[version] = _market_with_snapshot(strict, path)

    rows, failures, paired = [], [], []
    for subbank in bank["banks"]:
        for candidate in selection.candidates(subbank):
            raw = {k: common.values(mkt, candidate.member).loc[inner.mature].to_numpy()
                   for k, mkt in markets.items()}
            assessed = {}
            for version, panel in raw.items():
                z = normalize(panel, inner.eligible, fill=True)
                joined = base_values + magnitude * candidate.sign * z
                ic, levels, coverage = inner.ic(panel, base_values, joined)
                row = inner.record("rolling", candidate, ic, levels, coverage)
                row["version"] = version
                assessed[version] = row
                rows.append(row)
            for left, right in (("D0", "D1"), ("D0", "D2"), ("D1", "D2")):
                usable = np.isfinite(raw[left]) & np.isfinite(raw[right])
                reference = np.where(usable, raw[left], np.nan)
                joint = {version: base_values + magnitude * candidate.sign
                         * normalize(raw[version], inner.eligible, fill=True) for version in (left, right)}
                lhs = inner.ic(reference, base_values, joint[left])[0]
                rhs = inner.ic(reference, base_values, joint[right])[0]
                common_days = np.isfinite(lhs) & np.isfinite(rhs)
                paired.append({"arm": candidate.arm, "seed": candidate.seed, "ast": candidate.key,
                               "pair": f"{right}-{left}", "common_ic_days": int(common_days.sum()),
                               "left_delta_ic": float(lhs[common_days].mean()) if common_days.any() else None,
                               "right_delta_ic": float(rhs[common_days].mean()) if common_days.any() else None,
                               "left_valid": assessed[left]["valid"], "right_valid": assessed[right]["valid"]})
            difference = np.isfinite(raw["D2"]) & ~np.isfinite(raw["D1"]) & inner.eligible
            where = np.flatnonzero(difference.any(axis=1))
            if len(where):
                day = inner.mature[where[0]]
                node = common.grammar().parse_rpn(("BEG", *candidate.member["rpn"], "SEP"))
                affected = pd.Series(difference[where[0]], index=strict.open.columns)
                cause = _cause(node, markets["D1"].evaluator, day, affected)
                failures.append({"arm": candidate.arm, "seed": candidate.seed, "ast": candidate.key,
                                 "first_affected_day": day, "last_affected_day": inner.mature[where[-1]],
                                 "affected_days": len(where), "lost_coin_days": int(difference.sum()),
                                 "first_missing_node_on_first_day": cause.formula()})
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "fixed_scores.parquet", index=False)
    pd.DataFrame(failures).to_parquet(out / "node_failures.parquet", index=False)
    pair = pd.DataFrame(paired)
    pair.to_csv(out / "common_ic.csv", index=False)
    summary = frame.groupby(["version", "arm"]).valid.agg(["size", "sum"])
    expected = {("D0", "dfq"): 173, ("D0", "random"): 180}
    for key, count in expected.items():
        if summary.loc[key, "sum"] != count:
            raise ValueError(f"coverage baseline differs for {key}")
    summary.to_csv(out / "fixed_bank_summary.csv")
    pair.groupby(["pair", "arm", "left_valid", "right_valid"]).size().to_csv(out / "coverage_transition.csv")
    monthly = []
    identity = ["arm", "seed", "ast_sha256"]
    for (version, arm), sub in frame.groupby(["version", "arm"]):
        reference = frame.loc[(frame.version == "D0") & (frame.arm == arm)].set_index(identity)
        for month in range(12):
            valid = sub.ic.map(lambda x: np.isfinite(x[month])).to_numpy()
            reference_valid = reference.loc[pd.MultiIndex.from_frame(sub[identity]), "ic"].map(
                lambda x: np.isfinite(x[month])).to_numpy()
            monthly.append({"version": version, "arm": arm, "month": month + 1,
                            "both_valid": int((valid & reference_valid).sum()),
                            "restored": int((valid & ~reference_valid).sum()),
                            "lost": int((~valid & reference_valid).sum()),
                            "both_failed": int((~valid & ~reference_valid).sum())})
    pd.DataFrame(monthly).to_csv(out / "monthly_funnel.csv", index=False)
    runner.dump(out / "fixed_bank_receipt.json", {"generation_sha256": parent_hash,
                "snapshot_receipt_sha256": runner.digest(out / "quality_validation_receipt.json")})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--role", choices=("validation", "test"), default="validation")
    parser.add_argument("--replay", action="store_true", help="Replay already-built validation snapshots")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.replay:
        replay(args.out)
    else:
        build(args.out, args.role, args.workers)
