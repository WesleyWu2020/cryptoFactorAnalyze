"""Build the ext_v2 information-source panels for the DFQ v4 study.

Two new sources are assembled on the daily grid:

1. Intraday path / event-response / realised-moment / flow-location fields that
   already exist in the repository's :class:`factor_common.data_provider.DataProvider`
   five-minute pipeline but were not part of the DFQ ``ext_v1`` grammar.  The
   provider validates every UTC day on its own closed 288-bar grid and applies
   the shared quality exclusions; the 2026-10-04..2026-12-06 tail supplement is
   merged into a private ``intraday_combined`` directory so the same pipeline
   can reach the test window without touching the source archive.
2. Cross-asset / size panels derived only from observed daily closes
   (BTC beta / correlation / relative strength) and the dated CMC rank column
   in ``research_panel_daily``.

Panels are cached per field under ``cache/fields`` and the per-role snapshots
are written through :func:`Reinforcement_Learning.dfq_improvements.panels.write_panels`
with ``/ext_features/<name>`` keys, exactly like the existing ``ext_v1`` files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from functools import lru_cache
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from factor_common.data_provider import (
    DataProvider,
    INTRADAY_EVENT_FIELDS,
    INTRADAY_FLOW_LOCATION_FIELDS,
    INTRADAY_MOMENT_FIELDS,
    INTRADAY_PATH_FIELDS,
    INTRADAY_PATH_FIELDS_V3,
)
from Reinforcement_Learning.dfq_improvements import panels, protocol as p
from Reinforcement_Learning.mining.snapshot_ext import read_feature_panels
from Reinforcement_Learning.grammar import EXT_FEATURES

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15"
MAIN_5M = ROOT / "data/crypto_quant_5m"
TAIL_5M = ROOT / "Reinforcement_Learning/runs/dfq_h5_ext_2024_2025_2026_2026_12_13/inputs/binance_5m_tail"
E1 = ROOT / "Reinforcement_Learning/runs/dfq_e1_quality_2026_12_13"
START = "2023-07-05"
END = "2026-12-06"
TAIL_START = "2026-10-04"

# Version -> fields; order matters only for readability.
INTRADAY_GROUPS = {
    "v2": INTRADAY_PATH_FIELDS,
    "v3": INTRADAY_PATH_FIELDS_V3,
    "v4": INTRADAY_EVENT_FIELDS,
    "v5": INTRADAY_MOMENT_FIELDS,
    "v6": INTRADAY_FLOW_LOCATION_FIELDS,
}
FLOW_PLACEBO = "flow_price_location_placebo_5m_daily_v6"

# --------------------------------------------------------------------- combined dir
def combined_dir(run=RUN):
    """Private symlink tree with main + tail five-minute months merged."""
    combined = Path(run).resolve() / "intraday_combined"
    klines = combined / "klines"
    klines.mkdir(parents=True, exist_ok=True)
    targets = {}
    for root in (MAIN_5M, TAIL_5M):
        for directory in sorted((root / "klines").iterdir()):
            if directory.is_dir():
                targets.setdefault(directory.name, []).append(directory)
    exclusions = []
    for path in (MAIN_5M / "quality_exclusions.json", TAIL_5M / "quality_exclusions.json"):
        if path.is_file():
            exclusions.extend(json.loads(path.read_text(encoding="utf-8")))
    marker = combined / "quality_exclusions.json"
    text = json.dumps(exclusions, indent=1)
    if not marker.exists() or marker.read_text(encoding="utf-8") != text:
        marker.write_text(text, encoding="utf-8")
    for symbol, sources in sorted(targets.items()):
        directory = klines / symbol
        directory.mkdir(exist_ok=True)
        for source in sources:
            for path in sorted(source.iterdir()):
                if path.name.startswith("2026-10.") and path.suffix == ".parquet":
                    continue
                destination = directory / path.name
                if not destination.exists():
                    os.symlink(path, destination)
        parts = [pd.read_parquet(source / "2026-10.parquet")
                 for source in sources if (source / "2026-10.parquet").is_file()]
        destination = directory / "2026-10.parquet"
        if parts and not destination.exists():
            merged = pd.concat(parts, ignore_index=True).sort_values("date").drop_duplicates("date")
            merged.to_parquet(destination, index=False)
        for source in sources:
            meta = source / "2026-10.metadata.json"
            destination = directory / "2026-10.metadata.json"
            if meta.exists() and not destination.exists():
                os.symlink(meta, destination)
    return combined


# --------------------------------------------------------------------- loader
def _load_group(task):
    version, fields, start, end, combined = task
    started = time.perf_counter()
    provider = DataProvider(p.DATA, as_of=pd.Timestamp(end), intraday_dir=combined)
    provider.get_single_data(fields[0], start=start, end=end)
    frames = {name: provider.get_single_data(name, start=start, end=end) for name in fields}
    return version, frames, time.perf_counter() - started


def load_intraday(run=RUN, workers=5):
    """Load all five intraday field groups across the full study window."""
    combined = combined_dir(run)
    tasks = [(version, tuple(fields), START, END, combined)
             for version, fields in INTRADAY_GROUPS.items()]
    output = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                             mp_context=get_context("spawn")) as pool:
        for version, frames, seconds in pool.map(_load_group, tasks):
            output.update(frames)
            print(f"loaded {version}: {len(frames)} fields in {seconds:.1f}s", flush=True)
    return output


# --------------------------------------------------------------------- cross asset
def cross_asset_panels(start=START, end=END):
    provider = DataProvider(p.DATA, as_of=pd.Timestamp(end))
    close = provider.get_single_data("close", start=start, end=end)
    returns = close.pct_change(fill_method=None)
    if "BTCUSDT" not in returns.columns:
        raise ValueError("BTCUSDT is required for cross-asset features")
    btc = returns["BTCUSDT"]
    out = {}
    for window in (20, 60):
        minimum = int(window * 0.75)
        mean_btc = btc.rolling(window, min_periods=minimum).mean()
        mean_i = returns.rolling(window, min_periods=minimum).mean()
        joint = returns.mul(btc, axis=0).rolling(window, min_periods=minimum).mean()
        covariance = joint.sub(mean_i.mul(mean_btc, axis=0))
        variance_btc = (btc * btc).rolling(window, min_periods=minimum).mean() - mean_btc ** 2
        beta = covariance.div(variance_btc.where(variance_btc > 0), axis=0)
        std_i = returns.rolling(window, min_periods=minimum).std()
        std_btc = btc.rolling(window, min_periods=minimum).std()
        denominator = std_i.mul(std_btc, axis=0)
        corr = covariance.div(denominator.where(denominator > 0), axis=0)
        out[f"btc_beta_{window}d"] = beta.astype("float64")
        out[f"btc_corr_{window}d"] = corr.clip(-1.0, 1.0).astype("float64")
    log_close = np.log(close.where(close > 0))
    log_btc = log_close["BTCUSDT"]
    out["rel_btc_20d"] = log_close.diff(20).sub(log_btc.diff(20), axis=0)
    # CMC market-cap rank (dated, no forward fill) for the 2024+ panel coverage.
    with pd.HDFStore(p.DATA, "r") as store:
        raw = store["/research_panel_daily"][["date", "binance_symbol", "market_cap_rank"]].copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw = raw.loc[raw["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    raw["market_cap_rank"] = pd.to_numeric(raw["market_cap_rank"], errors="coerce")
    raw = raw.drop_duplicates(["date", "binance_symbol"], keep="last")
    rank = raw.pivot(index="date", columns="binance_symbol", values="market_cap_rank")
    rank = rank.reindex(index=close.index, columns=close.columns)
    out["market_cap_rank"] = rank.astype("float64")
    out["log_market_cap_rank"] = np.log(rank.where(rank > 0)).astype("float64")
    return out


# --------------------------------------------------------------------- cache / snapshots
def cache_dir(run=RUN):
    return Path(run).resolve() / "cache/fields"


def load_fields(run=RUN, workers=5, force=False):
    """Return ``{name: panel}`` for every new information-source candidate."""
    directory = cache_dir(run)
    directory.mkdir(parents=True, exist_ok=True)
    intraday = {f"{version}": tuple(fields) for version, fields in INTRADAY_GROUPS.items()}
    names = sorted({name for fields in intraday.values() for name in fields})
    cross_names = ["btc_beta_20d", "btc_beta_60d", "btc_corr_20d", "btc_corr_60d",
                   "rel_btc_20d", "market_cap_rank", "log_market_cap_rank"]
    missing = [name for name in [*names, *cross_names]
               if force or not (directory / f"{name}.parquet").is_file()]
    if missing:
        started = time.perf_counter()
        need_intraday = [name for name in names if name in missing or force]
        need_cross = [name for name in cross_names if name in missing or force]
        if need_intraday:
            loaded_intraday = load_intraday(run, workers=workers)
            for name in need_intraday:
                if name in loaded_intraday:
                    loaded_intraday[name].to_parquet(directory / f"{name}.parquet")
        if need_cross:
            loaded_cross = cross_asset_panels()
            for name in need_cross:
                if name in loaded_cross:
                    loaded_cross[name].to_parquet(directory / f"{name}.parquet")
        loaded = {name: None for name in missing}
        print(f"cached {len(missing)} fields in {time.perf_counter() - started:.1f}s", flush=True)
    panels_out = {}
    for name in [*names, *cross_names]:
        path = directory / f"{name}.parquet"
        if path.is_file():
            panels_out[name] = pd.read_parquet(path)
    return panels_out


def existing_features(run=RUN):
    """D2 ext_v1 panels (validated quality version) for both snapshot roles."""
    validation = read_feature_panels(E1 / "D2_validation.h5", EXT_FEATURES)
    test = read_feature_panels(E1 / "D2_test.h5", EXT_FEATURES)
    out = {}
    for name in EXT_FEATURES:
        left = validation[name]
        right = test[name].loc[test[name].index > left.index.max()]
        out[name] = pd.concat([left, right]).sort_index()
    return out


def build_snapshot_panels(run=RUN, workers=5):
    """Combine D2 ext_v1 panels with the new fields and mask to accepted days."""
    run = Path(run).resolve()
    directory = run / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    base = existing_features(run)
    fields = load_fields(run, workers=workers)
    common = base[EXT_FEATURES[0]]
    combined = {}
    for name, frame in base.items():
        combined[name] = frame
    # New panels keep their own source validation.  Masking them by the D2
    # rv_5m panel would copy the single-day synchronous-zero outage
    # (2024-10-28) into cross-asset fields and break 20-day rolling windows
    # for the following month; the evaluator still restricts every panel to
    # the eligible universe.
    for name, frame in fields.items():
        aligned = frame.reindex(index=common.index, columns=common.columns)
        combined[name] = aligned.astype("float64")
    roles = {"train": "2024-12-31", "validation": "2025-12-31", "test": "2026-12-06"}
    hashes = {}
    for role, end in roles.items():
        path = directory / f"ext_v2_{role}.h5"
        panels.write_panels(path, {name: frame.loc[:end] for name, frame in combined.items()})
        hashes[role] = {"path": str(path.relative_to(ROOT)), "sha256": _digest(path)}
        print(path.name, len(combined), "fields", flush=True)
    manifest = {"fields": sorted(combined), "base": list(EXT_FEATURES),
                "bridge_fields": [FLOW_PLACEBO], "roles": hashes,
                "mask": "none: each new panel keeps its source validation; evaluator masks to eligible",
                "period": [START, END]}
    (directory / "ext_v2_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _digest(path):
    import hashlib
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fields", "snapshot"))
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage == "fields":
        fields = load_fields(args.out, workers=args.workers)
        print("fields", len(fields), "range", fields["path_efficiency_5m_daily"].index.min().date(),
              fields["path_efficiency_5m_daily"].index.max().date())
    elif args.stage == "snapshot":
        print(json.dumps(build_snapshot_panels(args.out, workers=args.workers), indent=1))


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------- market access
INPUTS = RUN / "inputs"


@lru_cache(maxsize=8)
def _parser(feature_set, max_tokens, window_copies, completion_mask):
    from Reinforcement_Learning.grammar import Grammar
    return Grammar(int(max_tokens), int(window_copies), feature_set,
                   completion_mask=bool(completion_mask))


def parser_for(market):
    config = market.config
    return _parser(market.feature_set, config["max_tokens"], config["window_copies"],
                   bool(config.get("completion_mask", True)))


def values(market, member):
    node = parser_for(market).parse_rpn(("BEG", *member["rpn"], "SEP"))
    if node.record() != member["ast"]:
        raise ValueError("candidate AST and RPN differ")
    return market.evaluator(node)


@lru_cache(maxsize=4)
def data_market(role):
    """ext_v2 Stage for the 2024 train, 2025 validation or 2026 test window."""
    from Reinforcement_Learning.dfq_robustness import common
    from Reinforcement_Learning.market import Stage
    if role == "train":
        end, training, snapshot = pd.Timestamp("2024-12-31"), True, "train"
    elif role == "validation":
        end, training, snapshot = pd.Timestamp("2025-12-31"), False, "validation"
    elif role == "test":
        end, training, snapshot = pd.Timestamp("2026-12-06"), False, "test"
    else:
        raise ValueError(role)
    config = common.config()
    config["stages"]["train" if training else "validation"] = [str(common.START.date()), str(end.date())]
    return Stage(p.DATA, config, "train" if training else "validation",
                 feature_set="ext_v2", ext_path=Path(RUN) / "inputs" / f"ext_v2_{snapshot}.h5")
