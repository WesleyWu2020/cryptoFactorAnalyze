"""Order-flow panels and explicit checks of their UTC availability."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.market import frame_hash
from Reinforcement_Learning.mining.features_5m import (
    FEATURE_NAMES, day_features, excluded_days, load_bars,
)
from Reinforcement_Learning.mining.snapshot_ext import read_feature_panels
from Reinforcement_Learning.pool import normalize

from . import protocol as p

FLOW = "taker_imbalance_autocorr"
FIRST_BAR_DAY = "2024-01-31"


def clean_bars(bars, excluded):
    """Accept a UTC day only when each closed bar and each share is usable."""
    bars = bars.copy()
    opens = pd.to_datetime(bars["date"])
    bars = bars.loc[opens.dt.normalize().between(FIRST_BAR_DAY, p.END)].copy()
    opens = pd.to_datetime(bars["date"])
    dates = opens.dt.normalize()
    closes = pd.to_datetime(bars["close_time"])
    cadence = pd.Timedelta(minutes=5)
    share_ok = (np.isfinite(bars["quote_volume"]) & (bars["quote_volume"] > 0)
                & np.isfinite(bars["taker_buy_quote_volume"])
                & bars["taker_buy_quote_volume"].between(0, bars["quote_volume"]))
    quality = pd.DataFrame({
        "count": dates.groupby(dates).size().ne(288),
        "duplicate": opens.duplicated(keep=False).groupby(dates).any(),
        "grid": opens.ne(opens.dt.floor("5min")).groupby(dates).any(),
        "closing_time": closes.ne(opens + cadence - pd.Timedelta(milliseconds=1)).groupby(dates).any(),
        "invalid_share": (~share_ok).groupby(dates).any(),
    })
    quality["source_exclusion"] = quality.index.isin(excluded)
    ratio = bars["taker_buy_quote_volume"].div(bars["quote_volume"]).where(share_ok)
    position = ratio.groupby(dates).cumcount()
    last = ratio.groupby(dates).transform("size") - 1
    quality["constant_lag_leg"] = (
        ratio.where(position > 0).groupby(dates).nunique().lt(2)
        | ratio.where(position < last).groupby(dates).nunique().lt(2)
    )
    # Whole-day checks precede aggregation. No missing-bar gaps are bridged.
    clean = bars.loc[dates.isin(quality.index[~quality.any(axis=1)])]
    return clean, quality


def one_symbol(symbol, by_symbol):
    bars = load_bars(p.BARS, symbol, start=FIRST_BAR_DAY, end=p.END)
    if bars.empty:
        return symbol, None, {}, {"no_5m": True}
    if not bars["symbol"].eq(symbol).all():
        raise ValueError(f"unexpected symbol in {symbol} partition")
    clean, quality = clean_bars(bars, by_symbol.get(symbol, ()))
    full = day_features(clean).reindex(quality.index)
    truncated = {}
    for cutoff in p.CUTOFFS:
        prefix, prefix_quality = clean_bars(bars.loc[bars["date"].dt.normalize() <= cutoff],
                                           by_symbol.get(symbol, ()))
        truncated[cutoff] = day_features(prefix).reindex(prefix_quality.index)
    report = {str(key): int(count) for key, count in quality.sum().items()}
    report.update(raw_days=len(quality), valid_days=int((~quality.any(axis=1)).sum()),
                  flow_days=int(full[FLOW].notna().sum()))
    return symbol, full, truncated, report


def rank_pct(frame):
    return frame.rank(axis=1, pct=True, method="average")


def orderflow(stage):
    eligible = stage.eligible
    evaluator = stage.evaluator
    if evaluator.feature_names != Grammar(feature_set="ext_v1").feature_names:
        raise ValueError("order-flow evaluation requires the extended vocabulary")
    grammar = Grammar(feature_set="ext_v1")
    terms = {
        "rev": evaluator(grammar.parse_formula("Neg(ret1)")),
        "flow": evaluator(grammar.parse_formula(FLOW)),
        "daily": evaluator(grammar.parse_formula("taker_share")),
        "vol": evaluator(grammar.parse_formula("TsStd(ret1, 20)")),
    }
    terms["daily"] = terms["daily"].where(terms["daily"].ge(0) & terms["daily"].le(1))
    common = eligible & np.logical_and.reduce([np.isfinite(x) for x in terms.values()])
    common = common & common.sum(axis=1).ge(8).to_numpy()[:, None]
    rev = terms["rev"].where(common)
    a = pd.DataFrame(normalize(rev.to_numpy(), common.to_numpy(), fill=False),
                     index=rev.index, columns=rev.columns)
    b = rank_pct(terms["flow"].where(common))
    daily = rank_pct((terms["daily"].where(common) - 0.5).abs())
    zvol = rank_pct(terms["vol"].where(common))
    e = pd.DataFrame(-normalize(zvol.to_numpy(), common.to_numpy(), fill=False),
                     index=rev.index, columns=rev.columns)
    return {"A": a, "B": b, "C": a * (1 - b), "D": a * (1 - daily), "E": e}, common


def compare(full, prefix):
    left = full.loc[:prefix.index[-1]]
    if not left.index.equals(prefix.index) or not left.columns.equals(prefix.columns):
        raise ValueError("cutoff changed axes")
    x, y = left.to_numpy(), prefix.to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)
    return {"mask_mismatch": int((np.isfinite(x) != np.isfinite(y)).sum()),
            "max_abs_diff": float(np.max(np.abs(x[valid] - y[valid]), initial=0)),
            "compared_finite_cells": int(valid.sum())}


def assemble(panels, dates, symbols, feature):
    return pd.DataFrame({symbol: frame[feature] for symbol, frame in panels.items()},
                        index=dates).reindex(columns=symbols)


def write_panels(path, panels):
    with pd.HDFStore(path, "w") as store:
        for name, panel in panels.items():
            store.put(f"/ext_features/{name}", panel)


def build(out, *, workers=4):
    stage = p.stage()
    dates, symbols = stage.open.index, stage.open.columns
    by_symbol = {}
    for symbol, date in excluded_days(p.EXCLUSIONS):
        by_symbol.setdefault(symbol, set()).add(date)
    raw, quality = {}, {}
    prefixes = {cutoff: {} for cutoff in p.CUTOFFS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for symbol, full, truncated, report in pool.map(partial(one_symbol, by_symbol=by_symbol), symbols):
            quality[symbol] = report
            if full is not None:
                raw[symbol] = full
                for cutoff in p.CUTOFFS:
                    prefixes[cutoff][symbol] = truncated[cutoff]
    ext = {feature: assemble(raw, dates, symbols, feature) for feature in FEATURE_NAMES}
    path = out / "ext_train_development.h5"
    write_panels(path, ext)
    full = p.stage(extended=path)
    scores, common = orderflow(full)
    cutoff_report = {}
    prefix_path = out / "ext_cutoff_tmp.h5"
    try:
        for cutoff, truncated in prefixes.items():
            prefix = p.stage(cutoff)
            prefix_ext = {feature: assemble(truncated, prefix.open.index, prefix.open.columns, feature)
                          for feature in FEATURE_NAMES}
            # Universe membership is compared on the entire common instrument axis.
            rows = {name: compare(ext[name], x.reindex(columns=symbols)) for name, x in prefix_ext.items()}
            write_panels(prefix_path, prefix_ext)
            prefix = p.stage(cutoff, extended=prefix_path)
            prefix_scores, _ = orderflow(prefix)
            rows.update({name: compare(scores[name], x.reindex(columns=symbols))
                         for name, x in prefix_scores.items()})
            cutoff_report[cutoff] = rows
    finally:
        prefix_path.unlink(missing_ok=True)
    p.dump(out / "coverage_cutoff.json", {
        "snapshot_sha256": p.sha256_file(path), "daily_window_fingerprints": full.fingerprints(),
        "daily_quality_sha256": frame_hash(full.quality), "axes": list(common.shape),
        "quality_exclusion_file_sha256": p.sha256_file(p.EXCLUSIONS),
        "source_exclusions_through_end": sum(date <= pd.Timestamp(p.END)
                                              for dateset in by_symbol.values() for date in dateset),
        "by_symbol": quality, "cutoffs": cutoff_report, "tolerance": p.TOLERANCE,
        "coverage": {
            start: {"eligible": int(full.eligible.loc[start:end].sum().sum()),
                    "flow_defined_in_eligible": int(full.evaluator.features[FLOW].loc[start:end].notna().sum().sum()),
                    "common": int(common.loc[start:end].sum().sum()),
                    "scheduled": len(p.grid(dates, start, end)),
                    "common_scheduled": int(common.loc[p.grid(dates, start, end)].any(axis=1).sum())}
            for _, start, end in p.FOLDS
        },
        "feature_set": full.feature_set,
        "feature_replay_sha256": {key: frame_hash(value)
                                  for key, value in read_feature_panels(path, FEATURE_NAMES).items()},
    })
    if any(row["mask_mismatch"] or row["max_abs_diff"] > p.TOLERANCE
           for rows in cutoff_report.values() for row in rows.values()):
        raise RuntimeError("feature cutoff check failed")
    return path
