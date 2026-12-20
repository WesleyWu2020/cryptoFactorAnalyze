"""Frozen four-stage DFQ calendar, authorization scope and data-scope checks.

This package is a separate research run. It reuses the v1 implementation
(``grammar``/``pool``/``ppo``/``market``/``runner``) unchanged and only adds a
new research calendar, its own freeze/evaluate/audit driver and the paired
inference that the four-stage design requires.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_ORDER = ("train", "validation", "test_1", "test_2")
TEST_STAGES = ("test_1", "test_2")
EXPECTED_EXECUTION = {
    "anchor_date": "2024-01-01",
    "signal_delay_days": 1,
    "price_field": "open",
    "n_groups": 5,
    "group_tie_policy": "symmetric_fractional",
    "fee_rate": 0.0005,
    "slippage": 0.001,
    "include_funding": True,
    "funding_price_mode": "strict",
}
ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _clean(obj):
    if isinstance(obj, dict):
        return {str(key): _clean(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dump(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(_clean(obj), ensure_ascii=False, indent=2, allow_nan=False)
    temp.write_text(payload + "\n", encoding="utf-8")
    temp.replace(path)


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(path: Path) -> dict:
    return load(path)


def verify_config(config: dict) -> None:
    """Reject any calendar that leaves the four registered stages."""
    if set(config["stages"]) != set(STAGE_ORDER):
        raise ValueError(f"stages must be exactly {STAGE_ORDER}")
    sealed_end = pd.Timestamp(config["authorization"]["sealed_end"])
    previous = pd.Timestamp(config["history_start"])
    for name in STAGE_ORDER:
        start, end = (pd.Timestamp(value) for value in config["stages"][name])
        if not previous < start <= end:
            raise ValueError(f"{name} must be disjoint, ordered and after history_start")
        if end > sealed_end:
            raise ValueError(f"{name} ends after the authorized data cutoff {sealed_end.date()}")
        if (end - start).days < max(config["label_days"], config["rebalance_days"]) + 1:
            raise ValueError(f"{name} has insufficient mature history")
        previous = end
    if config["execution"] != EXPECTED_EXECUTION:
        raise ValueError("execution rules must equal the frozen factor_common perp_1d convention")
    if config["label_days"] != config["rebalance_days"]:
        raise ValueError("this run keeps label horizon equal to the holding period")
    if config["label_transform"] not in {"cross_section_zscore", "raw"}:
        raise ValueError("unsupported label transform")
    if config["validate_every"] % config["ppo"]["n_steps"] or config["steps"] % config["validate_every"]:
        raise ValueError("checkpoints must fall on whole PPO rollouts and divide the budget")
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(range(41, 46)):
        raise ValueError("seeds must be distinct values drawn from 41-45")
    if not 1 <= config["pool"]["capacity"] <= 200 or config["pool"]["adam_steps"] < 1:
        raise ValueError("pool must have positive capacity up to 200 and positive Adam steps")
    if config["authorization"]["sealed_start"] != config["stages"]["test_1"][0]:
        raise ValueError("authorized sealed window must start at the first test day")


def code_fingerprints() -> dict:
    """v1 source fingerprint plus every module of this run's own package."""
    from ..runner import code_fingerprints as base_fingerprints

    result = dict(base_fingerprints())
    for path in sorted(PACKAGE.glob("*.py")):
        result[str(path.relative_to(ROOT))] = digest(path)
    return result


def config_diff(config: dict, reference_path: Path) -> dict:
    """Field-by-field difference against the v1 run configuration."""
    reference = load(reference_path)
    flat_new, flat_old = {}, {}

    def flatten(prefix, value, target):
        if isinstance(value, dict):
            for key, item in value.items():
                flatten(f"{prefix}.{key}" if prefix else key, item, target)
        else:
            target[prefix] = value

    flatten("", config, flat_new)
    flatten("", reference, flat_old)
    changed = {}
    for key in sorted(flat_new.keys() | flat_old.keys()):
        if flat_new.get(key) != flat_old.get(key):
            changed[key] = {"v1": flat_old.get(key), "this_run": flat_new.get(key)}
    return {"reference": str(reference_path.relative_to(ROOT)), "changed": changed,
            "unchanged_field_count": len(flat_new) - len(changed)}


def sample_dates(stage) -> tuple[pd.Timestamp, pd.Timestamp]:
    dates = stage.open.index[stage.sample]
    return dates[0], dates[-1]


def _quality_flags(stage) -> dict:
    """Quality counts restricted to point-in-time pool members, not the whole symbol axis."""
    quality = stage.quality.loc[stage.start:stage.maturity]
    universe = stage.universe.loc[stage.start:stage.maturity].stack()
    in_pool = universe.reindex(quality.index).fillna(False).astype(bool)
    quality = quality[in_pool]
    status = quality["funding_coverage_status"].astype(str)
    return {
        "incomplete_kline_coin_days": int((~quality["has_complete_kline"].astype(bool)).sum()),
        "placeholder_kline_coin_days": int(quality["has_placeholder_kline"].astype(bool).sum()),
        "funding_interpolated_coin_days": int((status == "interpolated").sum()),
        "funding_partial_coin_days": int((status == "partial").sum()),
        "quality_rows": int(len(quality)),
    }


def stage_receipt(stage, config: dict) -> dict:
    """Bounded-read receipt: what the process was allowed to see and did see."""
    from factor_common.labels import label_dates

    first_signal, last_signal = sample_dates(stage)
    entries, exits = label_dates(stage.open.index, config["label_days"])
    position = stage.open.index.get_indexer([last_signal])[0]
    events = stage.events()
    funding_last = pd.to_datetime(events["funding_time"], utc=True).max() if len(events) else None
    eligible = stage.eligible.to_numpy()
    summary = {
        "stage": stage.name,
        "authorized_window": list(config["stages"][stage.name]),
        "as_of": stage.maturity.date().isoformat(),
        "first_signal": first_signal.date().isoformat(),
        "last_signal": last_signal.date().isoformat(),
        "first_entry": entries[position].date().isoformat(),
        "last_exit": exits[position].date().isoformat(),
        "sampled_dates": int(len(stage.sample)),
        "market_last_date": stage.open.index[-1].date().isoformat(),
        "market_rows": int(stage.open.shape[0]),
        "market_columns": int(stage.open.shape[1]),
        "universe_last_effective": stage.universe.index[stage.universe.any(axis=1)][-1].date().isoformat(),
        "funding_last_event_utc": None if funding_last is None or pd.isna(funding_last) else funding_last.isoformat(),
        "funding_events_in_window": int(len(events)),
        "eligible_coin_days": int(eligible[stage.sample].sum()),
        "label_coin_days": int(np.isfinite(stage.labels.iloc[stage.sample].to_numpy()).sum()),
        "eligible_symbols": int(stage.eligible.iloc[stage.sample].any(axis=0).sum()),
        "quality_flags": _quality_flags(stage),
        "hashes": stage.fingerprints(accounts=True),
        "read_utc": utc_now(),
    }
    return summary


def label_maturity(stage, config: dict) -> dict:
    """Verify no label is used before its exit open exists inside the stage."""
    from factor_common.labels import label_dates

    _, exits = label_dates(stage.open.index, config["label_days"])
    labels = stage.labels
    beyond = exits > stage.maturity
    leaked = int(np.isfinite(labels.to_numpy()[beyond]).sum())
    within = int(np.isfinite(labels.to_numpy()[~beyond]).sum())
    first_signal, last_signal = sample_dates(stage)
    return {"stage": stage.name, "maturity": stage.maturity.date().isoformat(),
            "labels_finite_beyond_maturity": leaked, "labels_finite_within_maturity": within,
            "first_signal": first_signal.date().isoformat(),
            "last_signal": last_signal.date().isoformat(),
            "status": "verified" if leaked == 0 else "leak"}


def warmup_profile(stage, grammar, formulas: dict) -> list[dict]:
    """Per-formula 2024 coverage: valid days, valid coins, warm-up and uncomputable counts."""
    eligible = stage.eligible.to_numpy()[stage.sample]
    rows = []
    for name, formula in formulas.items():
        node = grammar.parse_formula(formula)
        values = stage.evaluator(node).to_numpy(dtype=float)[stage.sample]
        finite = np.isfinite(values)
        has_value_day = (finite & eligible).any(axis=1)
        first = int(np.flatnonzero(has_value_day)[0]) if has_value_day.any() else len(has_value_day)
        warm_days = int((eligible[:first]).sum())
        after = eligible[first:]
        uncomputable = int((after & ~finite[first:]).sum())
        per_day = (finite & eligible).sum(axis=1)
        rows.append({
            "formula": name, "expression": formula,
            "eligible_coin_days": int(eligible.sum()),
            "first_value_date": stage.open.index[stage.sample][first].date().isoformat() if first < len(stage.sample) else None,
            "valid_days_ge3": int((per_day >= 3).sum()),
            "valid_days_ge5": int((per_day >= 5).sum()),
            "mean_valid_coins": float(per_day[per_day > 0].mean()) if (per_day > 0).any() else 0.0,
            "max_valid_coins": int(per_day.max()),
            "warmup_insufficient_coin_days": warm_days,
            "uncomputable_coin_days": uncomputable,
            "rejected": 0,
        })
    return rows
