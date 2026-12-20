"""Parse the four optional metrics fields already present in the CMC50 OI archives.

Source archives: data/crypto_quant_oi_cmc50/archives/{symbol}/{symbol}-metrics-{date}.zip
(The OI pipeline only persisted sum_open_interest / sum_open_interest_value; the
zip payload also carries four positioning fields.)

Output: data/crypto_quant_metrics_cmc50/panel/{symbol}.parquet
    columns: ts (int64, UTC ms), symbol, oi, oi_value,
             top_count_lsr, top_sum_lsr, count_lsr, taker_lsr
plus outputs/cmc50_source_audit/metrics_extra_coverage.csv and a JSON summary.
"""
import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ARCHIVES = Path("data/crypto_quant_oi_cmc50/archives")
OUT = Path("data/crypto_quant_metrics_cmc50")
AUDIT = Path("outputs/cmc50_source_audit")

CONTRACT = {
    "sum_open_interest": "oi",
    "sum_open_interest_value": "oi_value",
    "count_toptrader_long_short_ratio": "top_count_lsr",
    "sum_toptrader_long_short_ratio": "top_sum_lsr",
    "count_long_short_ratio": "count_lsr",
    "sum_taker_long_short_vol_ratio": "taker_lsr",
}
COLS = ["ts", "symbol", "oi", "oi_value", "top_count_lsr", "top_sum_lsr", "count_lsr", "taker_lsr"]
SCHEMA = pa.schema(
    [
        ("ts", pa.int64()),
        ("symbol", pa.dictionary(pa.int32(), pa.string())),
        ("oi", pa.float64()),
        ("oi_value", pa.float64()),
        ("top_count_lsr", pa.float32()),
        ("top_sum_lsr", pa.float32()),
        ("count_lsr", pa.float32()),
        ("taker_lsr", pa.float32()),
    ]
)


def parse_zip(path: Path):
    """Return (rows, stats) for one archive. rows: list of dicts in the contract."""
    stats = dict(zip_path=str(path), rows=0, invalid=0, duplicates=0, missing_slots=0, error="")
    symbol = path.parent.name
    day = path.stem.split("-metrics-")[-1]
    midnight_ms = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            stats["error"] = f"expected 1 csv, got {len(names)}"
            return [], stats
        with zf.open(names[0]) as fh:
            df = pd.read_csv(fh, usecols=["create_time", "symbol", *CONTRACT.keys()])
    if df.empty:
        stats["error"] = "empty csv"
        return [], stats
    dt = pd.to_datetime(df["create_time"], errors="coerce")
    valid_mask = dt.notna() & df["symbol"].astype(str).eq(symbol)
    stats["invalid"] = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    dt = dt.loc[valid_mask]
    ts = dt.to_numpy(dtype="datetime64[ms]").astype("int64")
    slot = (ts - midnight_ms) // 300_000
    ok = (slot >= 0) & (slot < 288)
    if (~ok).any():
        stats["invalid"] += int((~ok).sum())
        df = df.loc[ok]
        ts = ts[ok]
        slot = slot[ok]
    frame = pd.DataFrame({"ts": ts, "symbol": symbol})
    for src, dst in CONTRACT.items():
        frame[dst] = pd.to_numeric(df[src], errors="coerce").to_numpy()
    num = frame[CONTRACT.values()].to_numpy(dtype=float)
    bad = ~np.isfinite(num).all(axis=1)
    stats["invalid"] += int(bad.sum())
    if bad.any():
        frame = frame.loc[~bad]
        slot = slot[~bad]
    if frame.empty:
        stats["missing_slots"] = 288
        return [], stats
    order = np.argsort(frame["ts"].to_numpy())
    frame = frame.iloc[order]
    stats["rows"] = int(len(frame))
    stats["duplicates"] = int(pd.Index(frame["ts"]).duplicated().sum())
    if stats["duplicates"]:
        frame = frame.drop_duplicates("ts", keep="last")
    stats["missing_slots"] = int(288 - frame["ts"].nunique())
    stats["start"] = datetime.fromtimestamp(int(frame["ts"].min()) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    stats["end"] = datetime.fromtimestamp(int(frame["ts"].max()) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    return frame.to_dict("records"), stats


def process_symbol(symbol: str):
    zips = sorted((ARCHIVES / symbol).glob(f"{symbol}-metrics-*.zip"))
    rows, stats = [], []
    for z in zips:
        r, s = parse_zip(z)
        rows.extend(r)
        stats.append(s)
    frame = pd.DataFrame(rows, columns=COLS)
    if frame.empty:
        return symbol, stats, 0
    frame = frame.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    table = pa.Table.from_pandas(frame, schema=SCHEMA, preserve_index=False)
    target = OUT / "panel" / f"{symbol}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=3)
    tmp.replace(target)
    return symbol, stats, len(frame)


def verify_sample(sample: int = 30):
    """Cross-check zip sha256 against the receipts written by the OI pipeline."""
    import hashlib
    import random

    roster = pd.read_csv(AUDIT / "oi_cmc50_final_coverage.csv", usecols=["symbol", "date", "zip_sha256"])
    roster = roster.dropna(subset=["zip_sha256"])
    picks = roster.sample(min(sample, len(roster)), random_state=0)
    checked = matched = 0
    for row in picks.itertuples():
        z = ARCHIVES / row.symbol / f"{row.symbol}-metrics-{row.date}.zip"
        if not z.is_file():
            continue
        with z.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        checked += 1
        matched += int(digest == row.zip_sha256)
    return dict(sample_checked=checked, sample_sha_matched=matched)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-existing", action="store_true", help="resume: skip symbols whose panel parquet already exists")
    parser.add_argument("--symbols", default=None, help="comma separated subset of symbols (debug / chunked runs)")
    args = parser.parse_args()
    symbols = sorted(p.name for p in ARCHIVES.iterdir() if p.is_dir())
    if args.symbols:
        wanted = {s.strip() for s in args.symbols.split(",") if s.strip()}
        symbols = [s for s in symbols if s in wanted]
    if args.skip_existing:
        symbols = [s for s in symbols if not (OUT / "panel" / f"{s}.parquet").is_file()]
    print(f"symbols to process: {len(symbols)}", flush=True)
    per_file, per_symbol = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (symbol, stats, nrows) in enumerate(pool.map(process_symbol, symbols), 1):
            per_file.extend(stats)
            per_symbol.append(
                dict(
                    symbol=symbol,
                    archives=len(stats),
                    rows=nrows,
                    start=min((s.get("start") for s in stats if s.get("start")), default=None),
                    end=max((s.get("end") for s in stats if s.get("end")), default=None),
                    invalid=sum(s["invalid"] for s in stats),
                    duplicates=sum(s["duplicates"] for s in stats),
                    missing_slots=sum(s["missing_slots"] for s in stats),
                    errors=sum(1 for s in stats if s["error"]),
                )
            )
            print(f"[{i}/{len(symbols)}] {symbol}: archives={len(stats)} rows={nrows}", flush=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    per_file_df = pd.DataFrame(per_file)
    per_file_df.to_csv(AUDIT / "metrics_extra_files.csv", index=False)
    pd.DataFrame(per_symbol).to_csv(AUDIT / "metrics_extra_coverage.csv", index=False)
    summary = dict(
        symbols=len(per_symbol),
        archives=len(per_file),
        archives_with_error=int(sum(1 for s in per_file if s["error"])),
        rows=int(per_symbol_df_rows := sum(p["rows"] for p in per_symbol)),
        invalid_rows=int(sum(p["invalid"] for p in per_symbol)),
        duplicate_rows=int(sum(p["duplicates"] for p in per_symbol)),
        missing_slots=int(sum(p["missing_slots"] for p in per_symbol)),
        verify=verify_sample(),
        built_at=datetime.now().isoformat(timespec="seconds"),
    )
    (AUDIT / "metrics_extra_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
