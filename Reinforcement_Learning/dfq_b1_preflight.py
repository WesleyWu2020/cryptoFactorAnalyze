"""B1 preflight engineering and metadata gate. Real inputs remain locked by P0."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
from statistics import NormalDist

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from Reinforcement_Learning import dfq_b1_controls as controls
from factor_common.loader import load_factor
from factor_common.validation import scan_future_leaks

ROOT = Path(__file__).resolve().parents[1]
DESIGN_SHA = "cc288e0eb1f78d3c151ef9bea98de2d5047e9241b4b4a891a5d76648efdbeec8"
TIMING_STATUS = "TIMING_EVIDENCE_INSUFFICIENT"
CANDIDATE = ROOT / "factor_analyse/factor_mining/signed_shock_recovery_30m.py"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def verify_design(path):
    if path.name != "prereg.json" or digest(path) != DESIGN_SHA:
        raise ValueError("SOURCE_DRIFT: B1 prereg")
    document = json.loads(path.read_text())
    manifest = path.parent / "source_manifest.json"
    if digest(manifest) != document["source_manifest_sha256"]:
        raise ValueError("SOURCE_DRIFT: prereg source manifest")
    for row in json.loads(manifest.read_text())["files"]:
        source = ROOT / row["path"]
        if digest(source) != row["sha256"]:
            raise ValueError(f"SOURCE_DRIFT: {row['path']}")
    if digest(ROOT / document["baseline"]["source"]) != document["baseline"]["sha256"]:
        raise ValueError("SOURCE_DRIFT: baseline recipe")
    return document


def bounded_bars(path, *, allowed_paths, allowed_fields, allowed_dates, fields, start, end, knowledge_at):
    """Purpose-bounded Arrow read. Timestamps are stored as naive UTC."""
    path = path.resolve()
    start, end, knowledge_at = (pd.Timestamp(value) for value in (start, end, knowledge_at))
    lower, upper = (pd.Timestamp(day) for day in allowed_dates)
    if (path not in allowed_paths or not set(fields) <= set(allowed_fields)
            or not lower <= start < end <= upper <= pd.Timestamp("2026-01-01")):
        raise ValueError("Read outside B1 authorization")
    dataset = ds.dataset(path, format="parquet")
    needed = {"date", "close_time", "available_at", *fields}
    if not needed <= set(dataset.schema.names):
        raise ValueError("TIMING_EVIDENCE_INSUFFICIENT: missing bar availability")
    if any(getattr(dataset.schema.field(name).type, "tz", None) is not None
           for name in ("date", "close_time", "available_at")):
        raise ValueError("This reader expects naive UTC timestamps")
    pred = ((ds.field("date") >= start.to_pydatetime()) & (ds.field("date") < end.to_pydatetime())
            & (ds.field("close_time") <= knowledge_at.to_pydatetime())
            & (ds.field("available_at") <= knowledge_at.to_pydatetime()))
    table = dataset.to_table(columns=["date", "close_time", "available_at", *fields], filter=pred).to_pandas()
    dates = table["date"]
    if (dates.duplicated().any() or not dates.is_monotonic_increasing
            or not dates.eq(dates.dt.floor("5min")).all()
            or not table["close_time"].eq(dates + pd.Timedelta(minutes=5, milliseconds=-1)).all()
            or not table["available_at"].ge(table["close_time"]).all()):
        raise ValueError("Invalid event, close or availability keys")
    return table


def metadata_audit():
    """Read schema metadata only, with no daily or intraday table select."""
    partition = ROOT / "data/crypto_quant_5m/klines/FORMUSDT/2025-12.parquet"
    schema = pq.read_schema(partition).names if partition.is_file() else []
    receipt = partition.with_suffix(".metadata.json")
    receipt_keys = sorted(json.loads(receipt.read_text())) if receipt.is_file() else []
    hdf = ROOT / "data/crypto_quant.h5"
    hdf_fields = {}
    if hdf.is_file():
        with pd.HDFStore(hdf, mode="r") as store:
            for name in ("klines_daily", "universe_monthly", "research_panel_daily", "funding_events"):
                if f"/{name}" in store:
                    storer = store.get_storer(name)
                    hdf_fields[name] = [str(field) for _, fields in storer.non_index_axes for field in fields]
    return {"decision": TIMING_STATUS, "parquet_footer": str(partition.relative_to(ROOT)),
            "footer_fields": schema, "partition_receipt_top_level_keys": receipt_keys,
            "hdf_table_schema_fields": hdf_fields, "market_rows_read": 0,
            "reason": "No contemporaneous field delivery, vintage, PIT/quality receipt or pre-open order-ready timestamps",
            "reader_constraints": ["DataProvider initialization has no lower warmup bound and reads daily rows for symbols",
                                   "Raw intraday reader pushes date predicates but its cutoff is day level",
                                   "Global quality exclusion JSON loads all entries and lacks an effective knowledge timestamp"],
            "raw_bar_close_proves_market_delivery": False}


def precision_plan(days):
    norm = NormalDist()
    z, target = norm.inv_cdf(.95) + norm.inv_cdf(.8), 2.
    rows = []
    for sigma in (15, 20, 25, 30, 35, 40, 50):
        se = sigma / math.sqrt(days)
        need = math.ceil((sigma * z / target)**2)
        rows.append({"assumed_long_run_sd_bp": sigma, "se_bp": se, "mde_bp": z * se,
                     "power_vs_zero": norm.cdf(target/se - norm.inv_cdf(.95)),
                     "required_days": need, "complete_h3_events": (need-1)//3,
                     "full_5day_blocks_contiguous": need//5, "calendar_years": need/365.25})
    return {"status": "PRECISION_UNCERTAIN", "independent_b1_evidence": False,
            "se_limit_bp": target/z, "required_long_run_sd_bp_at_637d": target/z*math.sqrt(days),
            "evidence": [
                {"source": "B0", "days": 706, "plugin_se_bp": 1.258700, "power": .4777,
                 "matched": "10% frozen score overlay, h=3, all costs",
                 "differences": "Different candidate, fitted interval included, different support and risk. Exposed."},
                {"source": "candspace", "days": 706, "differences": "Different vintage, execution, support and exposed selection."},
                {"source": "v6", "days": 706, "differences": "Standalone candidate minus direct control. Not scored B1 overlay."}],
            "proof_above_plus_2": "Lower confidence bound strictly above +2; for 80% power effect is 2 + z*SE.",
            "synthetic_planning": rows}


def cpu_seconds():
    return sum(sum(resource.getrusage(who)[:2]) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path, help="Frozen prereg.json")
    parser.add_argument("--out", required=True, type=Path, help="New, separate output directory")
    parser.add_argument("--mode", choices=["synthetic", "metadata", "real-label-free"], default="synthetic")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--max-workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--cpu-budget-seconds", type=int, default=7200)
    args = parser.parse_args(argv)
    if not 0 < args.cpu_budget_seconds <= 7200:
        parser.error("CPU budget must be between 1 and 7200 seconds")
    out = args.out.resolve()
    if (out.is_relative_to(args.design.parent.resolve())
            or any((parent / "SHA256SUMS").is_file() for parent in out.parents)):
        parser.error("Output must be outside sealed archives")
    args.out.mkdir(parents=True, exist_ok=False)
    status = 0
    record = {"mode": args.mode, "real_batches_used": 0, "market_rows_read": 0}
    try:
        verify_design(args.design)
        if args.mode == "synthetic":
            spec = load_factor(CANDIDATE)
            findings = scan_future_leaks([CANDIDATE, Path(controls.__file__), Path(__file__)])
            if findings:
                raise ValueError(f"FUTURE_LEAK_DETECTED: {findings}")
            settings = dict(spec.setting)
            settings["params"] = dict(settings["params"])
            record.update(decision="ENGINEERING_VALIDATED", factor=spec.factor_id, setting=settings,
                          check_scope="loader and static smoke; see regression tests")
        else:
            record.update(metadata_audit())
            if args.mode == "real-label-free":
                status = 2
                required = {"authorized_by", "authorization_scope", "design_sha256", "source_manifest_sha256",
                            "allowed_fields", "allowed_dates", "allowed_input_paths", "forbidden_calls", "budget",
                            "preconditions", "batch_id"}
                auth = json.loads(args.authorization.read_text()) if args.authorization else {}
                record["authorization_schema_present"] = required <= auth.keys()
                record["authorization_design_matches"] = auth.get("design_sha256") == DESIGN_SHA
                record["blocked_before_market_read"] = True
    except Exception as exc:
        status = 2
        record.update(decision="SOURCE_DRIFT" if "SOURCE_DRIFT" in str(exc) else "ENGINEERING_CHECK_FAILED",
                      error=f"{type(exc).__name__}: {exc}")
    record["cpu_seconds_self_and_children"] = cpu_seconds()
    if record["cpu_seconds_self_and_children"] > args.cpu_budget_seconds:
        status = 2
        record["decision"] = "CPU_BUDGET_EXCEEDED"
    write(args.out / "decision.json", record)
    print(json.dumps(record, ensure_ascii=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
