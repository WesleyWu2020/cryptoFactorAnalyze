"""批量回测筛选脚本：10 分组、3 日调仓、2024-01-01~2026-10-03。

对 Alpha101 / factor_mining / unsubmit 三个目录（递归）下所有满足
factor_common loader 契约的因子脚本逐一 evaluate，从 all_costs 情景的
日度 ledger 计算各自然年的年化收益与 Sharpe（口径与
factor_common.metrics.summarize_returns 一致：365 年化、ddof=1、零无风险利率），
追加写入 CSV（断点续跑：CSV 中已有的因子直接跳过）。
"""

import csv
import math
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "factor_analyse")):
    if p not in sys.path:
        sys.path.insert(0, p)

from factor_common import FactorManager  # noqa: E402
from factor_common.loader import load_factor  # noqa: E402

ROOTS = [
    PROJECT_ROOT / "factor_analyse" / "Alpha101",
    PROJECT_ROOT / "factor_analyse" / "factor_mining",
    PROJECT_ROOT / "factor_analyse" / "unsubmit",
]
SKIP_STEMS = {"util_factor", "operator_utils"}
YEARS = (2024, 2025, 2026)

PARAMS = {
    "rebalance_days": 3,
    "n_groups": 10,
    "start": "2024-01-01",
    "end": "2026-10-03",
    "out_of_sample_days": 180,
}

def _parse_shard(argv):
    """支持 `--shard K --of N [--out csv] [--scratch dir]` 分片并行。"""
    shard, of = 0, 1
    out, scratch = None, None
    args = list(argv)
    while args:
        tok = args.pop(0)
        if tok == "--shard":
            shard = int(args.pop(0))
        elif tok == "--of":
            of = int(args.pop(0))
        elif tok == "--out":
            out = Path(args.pop(0))
        elif tok == "--scratch":
            scratch = Path(args.pop(0))
        else:
            raise SystemExit(f"未知参数: {tok}")
    return shard, of, out, scratch


SHARD, SHARD_OF, OUT_CSV_OVERRIDE, SCRATCH_OVERRIDE = _parse_shard(sys.argv[1:])
OUT_CSV = OUT_CSV_OVERRIDE or (PROJECT_ROOT / "data" / "batch_screen_yearly_20261004.csv")
SCRATCH_DIR = SCRATCH_OVERRIDE or (PROJECT_ROOT / "data" / "factor_results_batch_20261004")

FIELDNAMES = (
    ["file", "factor_id", "status", "error"]
    + [f"{y}_ret" for y in YEARS]
    + [f"{y}_sharpe" for y in YEARS]
    + [f"{y}_days" for y in YEARS]
    + ["full_ret", "full_sharpe", "full_mdd", "rank_ic_mean", "n_groups", "rebalance_days"]
)


def collect_factor_files():
    files = []
    for root in ROOTS:
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            if path.stem in SKIP_STEMS:
                continue
            files.append(path)
    # 去重（同一份文件不会被重复收录；同名不同路径保留）
    seen = set()
    unique = []
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        unique.append(f)
    return unique


def _hashable(value):
    if isinstance(value, pd.Index):
        return tuple(value)
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, (pd.Timestamp,)):
        return value
    return value


def install_read_cache(manager):
    """给本进程的 DataProvider 实例加读取缓存（仅加速批量任务，不改框架）。

    批量任务中所有因子使用相同的 start/end，dp 每次调用都全表读 H5 再
    pivot，是单因子耗时的主要来源。这里按 (方法, 参数) 缓存首次结果，
    命中时返回深拷贝，避免下游原地修改污染缓存。
    """
    dp = manager.dp  # 触发一次性创建
    cache = {}
    for name in ("get_single_data", "get_funding", "get_universe", "get_quality"):
        original = getattr(dp, name)

        def make_wrapper(fn, method_name):
            def wrapper(*args, **kwargs):
                key = (
                    method_name,
                    tuple(_hashable(a) for a in args),
                    tuple((k, _hashable(v)) for k, v in sorted(kwargs.items())),
                )
                if key not in cache:
                    cache[key] = fn(*args, **kwargs)
                value = cache[key]
                if isinstance(value, pd.DataFrame):
                    return value.copy(deep=True)
                return value

            return wrapper

        setattr(dp, name, make_wrapper(original, name))
    return cache


def yearly_stats(ledger: pd.DataFrame):
    """返回 {year: (annual_return, sharpe, n_days)}，口径同 summarize_returns。"""
    if ledger is None or ledger.empty or "return" not in ledger.columns:
        return {}
    ret = ledger["return"].dropna()
    if ret.empty:
        return {}
    out = {}
    for year, g in ret.groupby(ret.index.year):
        n = int(len(g))
        if n < 30:
            continue
        total = float((1.0 + g).prod() - 1.0)
        if total <= -1.0:
            annual_return = -1.0
        else:
            annual_return = (1.0 + total) ** (365.0 / n) - 1.0
        vol = float(g.std(ddof=1))
        sharpe = None if (vol == 0.0 or math.isnan(vol)) else float(g.mean() / vol * math.sqrt(365.0))
        out[int(year)] = (annual_return, sharpe, n)
    return out


def full_stats(ledger: pd.DataFrame):
    if ledger is None or ledger.empty or "return" not in ledger.columns:
        return (None, None, None)
    ret = ledger["return"].dropna()
    if ret.empty:
        return (None, None, None)
    n = int(len(ret))
    total = float((1.0 + ret).prod() - 1.0)
    annual_return = -1.0 if total <= -1.0 else (1.0 + total) ** (365.0 / n) - 1.0
    vol = float(ret.std(ddof=1))
    sharpe = None if (vol == 0.0 or math.isnan(vol)) else float(ret.mean() / vol * math.sqrt(365.0))
    equity = ledger["equity"].dropna()
    mdd = None
    if not equity.empty:
        peak = equity.cummax()
        mdd = float((equity / peak - 1.0).min())
    return (annual_return, sharpe, mdd)


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    done = {}
    if OUT_CSV.exists():
        with open(OUT_CSV, newline="") as fh:
            for row in csv.DictReader(fh):
                done[row["file"]] = row

    files = collect_factor_files()
    files = [f for idx, f in enumerate(files) if idx % SHARD_OF == SHARD]
    print(f"[batch] shard {SHARD}/{SHARD_OF} 共 {len(files)} 个 .py 文件，已完成 {len(done)} 个", flush=True)

    manager = FactorManager(
        base_dir=SCRATCH_DIR,
        reports_dir=SCRATCH_DIR,
        persist_evaluations=False,
    )
    install_read_cache(manager)

    write_header = not OUT_CSV.exists() or OUT_CSV.stat().st_size == 0
    with open(OUT_CSV, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        for i, path in enumerate(files, 1):
            key = str(path)
            if key in done:
                continue
            row = {
                "file": key,
                "factor_id": "",
                "status": "",
                "error": "",
                "n_groups": PARAMS["n_groups"],
                "rebalance_days": PARAMS["rebalance_days"],
            }
            t0 = time.time()
            try:
                spec = load_factor(path)
                row["factor_id"] = spec.factor_id
                result = manager.evaluate(str(path), params=dict(PARAMS), plot=False)
                scenario = result["factor_result"]["scenarios"].get("all_costs") or {}
                ledger = scenario.get("ledger")
                ys = yearly_stats(ledger)
                for y in YEARS:
                    if y in ys:
                        r, s, n = ys[y]
                        row[f"{y}_ret"] = r
                        row[f"{y}_sharpe"] = s
                        row[f"{y}_days"] = n
                fr, fs, fm = full_stats(ledger)
                row["full_ret"], row["full_sharpe"], row["full_mdd"] = fr, fs, fm
                try:
                    row["rank_ic_mean"] = result["factor_performance"]["samples"]["full"]["ic"]["rank_ic_mean"]
                except Exception:
                    row["rank_ic_mean"] = ""
                row["status"] = result["status"]
                print(
                    f"[batch] {i}/{len(files)} {path.name} status={row['status']} "
                    f"耗时 {time.time()-t0:.1f}s", flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                row["status"] = "error"
                row["error"] = f"{type(exc).__name__}: {exc}"[:500]
                print(f"[batch] {i}/{len(files)} {path.name} ERROR {row['error']}", flush=True)
            for k in FIELDNAMES:
                row.setdefault(k, "")
                row[k] = fmt(row[k])
            writer.writerow(row)
            fh.flush()


if __name__ == "__main__":
    main()
