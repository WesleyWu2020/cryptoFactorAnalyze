"""One falsifiable mechanism experiment on the 5m store: sell pressure, then recovery.

Why this mechanism
------------------
The 5m bars carry a taker split (``taker_buy_quote_volume`` / ``quote_volume``), so
a UTC day contains a *timestamped* record of aggressive selling and of what the
price did afterwards. The claim under test is narrow and falsifiable: **active
selling that is absorbed and recovered inside the same UTC day carries
information about the following three days beyond what the five legacy daily
factors already carry.** It is not "5m data is better"; it is one direction with
a plateau, a stop and a null.

Formulas, fixed before any return was read
-----------------------------------------
Per symbol and UTC day ``D``, over the 288 five-minute bars with ``quote_volume>0``:

``imbalance_t``   ``taker_buy_quote_volume / quote_volume`` in [0, 1] (1 = all taker
                  buying, 0 = all taker selling).
``trough``        the bar with the lowest ``imbalance`` among the first two thirds
                  of the day (bars 0..191, i.e. before 16:00 UTC).
``sell_pressure`` ``0.5 - imbalance_trough`` — large when aggressive selling peaked.
``recovery_t``    ``close(last bar) / min(low between trough and last bar) - 1``.

Three panels, all evaluated on the same dates, pool and quality mask:

``primary``           ``recovery_t`` kept only where ``imbalance_trough`` is in the
                      bottom tercile of that day's cross-section — recovery *after*
                      measured sell pressure.
``recovery_only``     ``recovery_t`` unconditionally — the same recovery without the
                      sell-pressure condition.
``imbalance_only``    ``sell_pressure`` alone — the pressure without the recovery.

Each is cross-sectionally z-scored per day on the eligible set. Sign is fixed:
greater recovery and greater absorbed selling are both expected to predict *higher*
forward returns, i.e. direction +1. No sign search, no window search, no threshold
search: the only tunable is the tercile split, which is fixed here and reported.

Evaluation, all inside 2024
---------------------------
coverage, daily Pearson IC against the frozen 3-day label per fold, marginal IC and
residual IC against the five legacy formulas (``mining.marginal``, w = 0.10),
signed-correlation with the legacy ensemble, and the full-cost paired net return of
a 10 % single-candidate overlay on the frozen initial pool, fold by fold. 2025 is
read only if the primary panel clears the pre-set 2024 bar, and 2026 never.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, windows
from ..dfq_v2.acceptance import _accounts, _series_from_ledger
from ..market import INITIAL_FORMULAS
from ..mining import marginal as M
from ..pool import daily_ic, finite_mean, normalize
from . import common, power

STORE = common.ROOT / "data" / "crypto_quant_5m"
SEALED_START = pd.Timestamp("2026-01-01")
TERCILE = 1.0 / 3.0
WINDOW_2024 = ("2024-01-01", "2024-12-31")
#: The 2024 bar a candidate must clear before 2025 is read at all.
BAR_2024 = {"min_coverage": 0.60, "min_fold_ic_positive": 3, "min_marginal_ic": 0.0,
            "min_net_bp_per_day": 0.0}


def _month_range(start: str, end: str) -> list[str]:
    months = pd.period_range(pd.Timestamp(start).to_period("M"), pd.Timestamp(end).to_period("M"), freq="M")
    return [str(m) for m in months]


def build_panel(start: str = WINDOW_2024[0], end: str = WINDOW_2024[1]) -> pd.DataFrame:
    """Per (symbol, UTC day): the three mechanism statistics from 5m bars."""
    if pd.Timestamp(end) >= SEALED_START:
        raise RuntimeError("the 5m mechanism panel must stop before the sealed window")
    months = _month_range(start, end)
    symbols = sorted(p.name for p in (STORE / "klines").iterdir() if p.is_dir())
    rows = []
    for month in months:
        for symbol in symbols:
            path = STORE / "klines" / symbol / f"{month}.parquet"
            if not path.is_file():
                continue
            frame = pd.read_parquet(path, columns=["date", "symbol", "high", "low", "close",
                                                   "volume", "quote_volume",
                                                   "taker_buy_quote_volume"])
            if frame.empty:
                continue
            times = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None)
            frame = frame.assign(_day=times.dt.normalize(), _minute=times.dt.hour * 60 + times.dt.minute)
            frame = frame[frame["quote_volume"] > 0].sort_values("_minute")
            for day, group in frame.groupby("_day"):
                quote = group["quote_volume"].to_numpy(dtype=float)
                buy = group["taker_buy_quote_volume"].to_numpy(dtype=float)
                imbalance = np.clip(np.divide(buy, quote, out=np.full_like(quote, np.nan),
                                              where=quote > 0), 0.0, 1.0)
                low = group["low"].to_numpy(dtype=float)
                close = group["close"].to_numpy(dtype=float)
                n = len(group)
                early = max(1, int(round(n * 2 / 3)))
                head = imbalance[:early]
                if not np.isfinite(head).any():
                    continue
                trough = int(np.nanargmin(head))
                after = low[trough:]
                last = close[-1]
                floor = float(np.nanmin(after)) if np.isfinite(after).any() else float("nan")
                if not np.isfinite(floor) or floor <= 0 or not np.isfinite(last):
                    continue
                day_low = float(np.nanmin(low)) if np.isfinite(low).any() else float("nan")
                rows.append({"date": day, "symbol": symbol,
                             "imbalance_trough": float(head[trough]),
                             "sell_pressure": 0.5 - float(head[trough]),
                             "recovery_t": last / floor - 1.0,
                             "recovery_uncond": (last / day_low - 1.0) if day_low and day_low > 0 else np.nan,
                             "bars": int(n)})
        print(f"  {month}: {len(rows)} symbol-days", flush=True)
    panel = pd.DataFrame(rows)
    return panel


def to_wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    wide = panel.pivot(index="date", columns="symbol", values=column)
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def _cross_section(wide: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    values = wide.reindex(index=eligible.index, columns=eligible.columns)
    return pd.DataFrame(normalize(values.to_numpy(), eligible.to_numpy(), fill=False),
                        index=values.index, columns=values.columns)


def _conditional_primary(panel: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Recovery kept only where the trough imbalance is in the cross-sectional tercile."""
    imbalance = to_wide(panel, "imbalance_trough").reindex(index=eligible.index, columns=eligible.columns)
    recovery = to_wide(panel, "recovery_t").reindex(index=eligible.index, columns=eligible.columns)
    mask = eligible & np.isfinite(imbalance)
    cut = np.nanquantile(np.where(mask, imbalance.to_numpy(), np.nan), TERCILE, axis=1)
    keep = mask & (imbalance.to_numpy() <= cut[:, None])
    values = np.where(keep, recovery.to_numpy(), np.nan)
    return pd.DataFrame(values, index=eligible.index, columns=eligible.columns)


def evaluate(panel_path: Path, run: Path = common.V3 / "residual_anchor",
             data: Path = common.DATA, out: Path = common.RUNS / "mech5m") -> dict:
    panel = pd.read_parquet(panel_path)
    variant = json.loads((run / "variant.json").read_text())
    grammar = grammar2.make_grammar(variant)
    out.mkdir(parents=True, exist_ok=True)
    folds = windows.fold_windows(variant)
    initial = [{"name": k, "formula": v, "ast": grammar.parse_formula(v).record(),
                "rpn": grammar.parse_formula(v).rpn(), "weight": 1.0}
               for k, v in INITIAL_FORMULAS.items()]

    records = []
    frames = {}
    for index, (fit_window, score_window) in enumerate(folds):
        stage = windows.stage_for(variant, data, "score", score_window, cache=32)
        eligible = stage.eligible
        base_values = stage.values([initial], grammar)
        base_signals = {m["name"]: stage.values([[m]], grammar)
                        for m in json.loads((run / "folds" / f"fold{index}" / "search" /
                                             "initial_pool.json").read_text())["members"]}

        variants = {
            "primary": _conditional_primary(panel, eligible),
            "recovery_only": _cross_section(to_wide(panel, "recovery_uncond"), eligible),
            "imbalance_only": _cross_section(to_wide(panel, "sell_pressure"), eligible),
        }
        for name, wide in variants.items():
            variants[name] = _cross_section_to(wide, eligible)

        record = {"fold": index, "fit": list(fit_window), "score": list(score_window),
                  "score_dates": int(len(stage.sample)), "panels": {}}
        for name, wide in variants.items():
            sample = wide.iloc[stage.sample]
            coverage = float(np.isfinite(sample.to_numpy()).sum() /
                             max(eligible.iloc[stage.sample].to_numpy().sum(), 1))
            ic, _ = daily_ic(sample.to_numpy(), stage.labels.iloc[stage.sample].to_numpy())
            marginal = M.marginal_series(sample, base_values, stage.labels, eligible=eligible)
            residual = M.residual_series(sample, list(base_signals.values()), stage.labels,
                                         eligible=eligible)
            overlap = float(np.nanmedian([M.redundancy(sample, [signal], eligible=eligible)
                                          for signal in base_signals.values()]))
            record["panels"][name] = {
                "coverage": coverage, "ic_mean": finite_mean(ic),
                "ic_days": int(np.isfinite(ic).sum()),
                "marginal_ic": float(marginal.mean()) if marginal.notna().any() else None,
                "marginal_positive_share": float((marginal.dropna() > 0).mean()) if marginal.notna().any() else None,
                "residual_ic": float(residual.mean()) if residual.notna().any() else None,
                "redundancy_median": overlap,
            }
            if name == "primary":
                blend = _overlay(sample, base_values, eligible, weight=0.10)
                ledger_dir = out / "ledgers" / f"fold{index}"
                ledger_dir.mkdir(parents=True, exist_ok=True)
                reports = _accounts(blend, stage, ledger_dir, "primary_overlay")
                frames[f"fold{index}"] = _series_from_ledger(
                    ledger_dir / f"score_primary_overlay_long_short_all_costs.csv")
                record["panels"][name]["overlay"] = {
                    "total_return": float((1 + frames[f"fold{index}"]).prod() - 1),
                    "status": (reports.get("long_short") or {}).get("all_costs", {}).get("status")}
        base_ledger = (common.RUNS / "fold_ledgers" / "ledgers" / f"fold{index}" /
                       "score_initial1024_long_short_all_costs.csv")
        if base_ledger.is_file():
            base = _series_from_ledger(base_ledger)
            diff = (frames[f"fold{index}"] - base).dropna()
            record["paired_vs_initial"] = {
                "days": int(len(diff)),
                "mean_bp": float(diff.mean()) * power.BP if len(diff) else None,
                "se_bp": power.block_se([diff], [tuple(score_window)], block=5)["se_bp"],
            }
        records.append(record)
        print(f"fold{index} primary IC={record['panels']['primary']['ic_mean']:.5f} "
              f"coverage={record['panels']['primary']['coverage']:.3f}", flush=True)

    ic_by_fold = [r["panels"]["primary"]["ic_mean"] for r in records]
    coverage = float(np.nanmean([r["panels"]["primary"]["coverage"] for r in records]))
    marginal = float(np.nanmean([r["panels"]["primary"]["marginal_ic"] for r in records]))
    net = [r.get("paired_vs_initial", {}).get("mean_bp") for r in records]
    checks = {
        "coverage": coverage >= BAR_2024["min_coverage"],
        "fold_ic_positive": sum(1 for v in ic_by_fold if v and v > 0) >= BAR_2024["min_fold_ic_positive"],
        "marginal_positive": marginal > BAR_2024["min_marginal_ic"],
        "net_positive": (np.nanmean(net) > BAR_2024["min_net_bp_per_day"]) if any(n is not None for n in net) else False,
    }
    payload = {"panel": str(panel_path), "window": list(WINDOW_2024), "tercile": TERCILE,
               "bar_2024": BAR_2024, "folds": records,
               "summary": {"primary_ic_by_fold": ic_by_fold, "coverage": coverage,
                           "marginal_ic": marginal, "net_bp_per_day": net},
               "checks": checks, "qualified_for_2025": bool(all(checks.values())),
               "test_window_read": False}
    common.dump(out / "summary.json", common.seal({"mech5m": payload}))
    return payload


def _cross_section_to(wide: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    values = wide.reindex(index=eligible.index, columns=eligible.columns)
    return pd.DataFrame(normalize(values.to_numpy(), eligible.to_numpy(), fill=False),
                        index=values.index, columns=values.columns)


def _overlay(candidate: pd.DataFrame, base_values: pd.DataFrame, eligible: pd.DataFrame,
             *, weight: float = 0.10) -> pd.DataFrame:
    """90/10 blend in z-space, the registered single-candidate overlay."""
    candidate = candidate.reindex(index=base_values.index, columns=base_values.columns)
    mixed = (1 - weight) * base_values.to_numpy() + weight * normalize(
        candidate.to_numpy(), eligible.to_numpy(), fill=False)
    return pd.DataFrame(normalize(mixed, eligible.to_numpy(), fill=True),
                        index=base_values.index, columns=base_values.columns)
