"""The single label look: nine residual RankICs, one family test, no search.

Everything here runs once. ``execute`` builds the label-bearing stage itself and
refuses to continue unless the digest it computes matches the frozen
``prereg.sha256`` on disk, so a re-run with a changed window, formula, block or
threshold is impossible without a new freeze.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import normalize

from . import common, gates, panels5m


def _spearman_rows(residual: np.ndarray, label: np.ndarray) -> float:
    if len(residual) < 8:
        return float("nan")
    left = np.asarray(pd.Series(residual).rank(method="average"), dtype=float)
    right = np.asarray(pd.Series(label).rank(method="average"), dtype=float)
    left = left - left.mean()
    right = right - right.mean()
    denom = np.sqrt((left ** 2).sum() * (right ** 2).sum())
    return float((left * right).sum() / denom) if denom > 0 else float("nan")


def _zscore(values: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    return normalize(values, eligible, fill=False)


def _rank_z(panel: pd.DataFrame, eligible: pd.DataFrame) -> np.ndarray:
    """``CsZ(Rank(.))``: percentile rank inside the day, then a population z-score."""
    ranked = panel.where(eligible).rank(axis=1, pct=True, method="average")
    return _zscore(ranked.to_numpy(dtype=float), eligible.to_numpy(dtype=bool))


def daily_ics(panels: dict, base: pd.DataFrame, stage) -> dict:
    """Per-day horizontal and residual RankIC for all nine features."""
    eligible = stage.eligible
    mask = eligible.to_numpy(dtype=bool)
    dates = eligible.index
    labels = stage.labels.to_numpy(dtype=float)
    base_z = _zscore(base.to_numpy(dtype=float), mask)
    sample = np.asarray(stage.sample)

    horizontal = {name: np.full(len(dates), np.nan) for name in common.FEATURES}
    residual = {name: np.full(len(dates), np.nan) for name in common.FEATURES}
    coins = {name: np.zeros(len(dates), dtype=int) for name in common.FEATURES}

    for name in common.FEATURES:
        candidate = _rank_z(panels[name].reindex(index=dates, columns=eligible.columns), eligible)
        for row in sample:
            joint = (np.isfinite(candidate[row]) & np.isfinite(base_z[row]) & np.isfinite(labels[row]))
            count = int(joint.sum())
            coins[name][row] = count
            if count < common.REGISTRATION["residual_rules"]["min_coins"]:
                continue
            y = candidate[row][joint]
            x = base_z[row][joint]
            design = np.column_stack([np.ones(count), x])
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
            resid = y - design @ beta
            horizontal[name][row] = _spearman_rows(y, labels[row][joint])
            residual[name][row] = _spearman_rows(resid, labels[row][joint])

    return {"dates": dates, "horizontal": horizontal, "residual": residual,
            "coins": coins, "sample": sample}


def _block_means(matrix: np.ndarray, block: int, draws: int, seed: int, chunk: int = 500):
    """Synchronised non-overlapping block bootstrap over the common day axis."""
    length = len(matrix)
    n_blocks = length // block
    usable = matrix[: n_blocks * block]
    rng = np.random.default_rng(seed)
    means = np.empty((draws, matrix.shape[1]))
    offsets = np.arange(block)
    filled = 0
    while filled < draws:
        size = min(chunk, draws - filled)
        starts = rng.integers(0, n_blocks, size=(size, n_blocks))
        rows = (starts[:, :, None] * block + offsets[None, None, :]).reshape(size, -1)
        means[filled:filled + size] = np.nanmean(usable[rows], axis=1)
        filled += size
    return means


def statistics(ics: dict) -> dict:
    common_days = np.ones(len(ics["dates"]), dtype=bool)
    for name in common.FEATURES:
        common_days &= np.isfinite(ics["residual"][name])
    per_feature = {}
    for name in common.FEATURES:
        series = ics["residual"][name]
        horizontal = ics["horizontal"][name]
        finite = np.isfinite(series)
        per_feature[name] = {
            "residual_rank_ic": float(np.nanmean(series)) if finite.any() else None,
            "horizontal_rank_ic": float(np.nanmean(horizontal)) if np.isfinite(horizontal).any() else None,
            "valid_days": int(finite.sum()),
            "positive_share": float((series[finite] > 0).mean()) if finite.any() else None,
            "median_cross_section": float(np.median(ics["coins"][name][finite])) if finite.any() else None,
        }

    matrix = np.column_stack([ics["residual"][name][common_days] for name in common.FEATURES])
    observed = np.nanmean(matrix, axis=0)
    draws = common.REGISTRATION["inference"]["bootstrap"]
    seed = common.REGISTRATION["inference"]["seed"]

    def evaluate(block: int) -> dict:
        means = _block_means(matrix, block, draws, seed)
        se = means.std(axis=0, ddof=1)
        centred = (means - observed) / np.where(se > 0, se, np.nan)
        max_stat = np.nanmax(centred, axis=1)
        critical = float(np.nanpercentile(max_stat, 95))
        rows = {}
        for index, name in enumerate(common.FEATURES):
            t_value = observed[index] / se[index] if se[index] > 0 else float("nan")
            rows[name] = {
                "mean": float(observed[index]),
                "block_se": float(se[index]),
                "t": float(t_value),
                "ordinary_lower_90": float(observed[index] - 1.645 * se[index]),
                "simultaneous_lower_90": float(observed[index] - critical * se[index]),
                "adjusted_p_one_sided": float((max_stat >= t_value).mean()),
            }
        return {"block_days": block, "critical_value_95_max_t": critical, "critical": rows}

    primary = evaluate(common.REGISTRATION["inference"]["block_days"])
    sensitivity = {block: evaluate(block)["critical"] for block in
                   common.REGISTRATION["inference"]["sensitivity_blocks"]}
    return {"common_days": int(common_days.sum()), "per_feature": per_feature,
            "family": primary, "sensitivity": sensitivity}


def decide(stats: dict, coverage: dict) -> dict:
    thresholds = common.REGISTRATION["thresholds"]
    verdicts = {}
    for name in common.FEATURES:
        row = stats["family"]["critical"][name]
        point = row["mean"]
        covered = coverage["features"][name]["raw_coverage"] >= thresholds["min_coverage"]
        enough = stats["per_feature"][name]["valid_days"] >= thresholds["min_valid_days"]
        if point >= thresholds["point_residual_rank_ic"] and row["simultaneous_lower_90"] > 0 \
                and covered and enough:
            verdict = "PROMOTE"
        elif point <= -thresholds["point_residual_rank_ic"] and row["simultaneous_lower_90"] < 0:
            verdict = "NEGATIVE_SIGN"
        else:
            verdict = "NO_EVIDENCE"
        verdicts[name] = {
            "verdict": verdict,
            "point": point,
            "threshold": thresholds["point_residual_rank_ic"],
            "simultaneous_lower_90": row["simultaneous_lower_90"],
            "adjusted_p_one_sided": row["adjusted_p_one_sided"],
            "coverage": coverage["features"][name]["raw_coverage"],
            "valid_days": stats["per_feature"][name]["valid_days"],
        }
    promoted = [name for name, row in verdicts.items() if row["verdict"] == "PROMOTE"]
    negative = [name for name, row in verdicts.items() if row["verdict"] == "NEGATIVE_SIGN"]
    return {"verdicts": verdicts, "promoted": promoted, "negative_sign": negative,
            "round": "PROMOTE" if promoted else "NO_PROMOTION",
            "direction_policy": "only the registered +1 counts as a promotion; a NEGATIVE_SIGN "
                                "result is a next-round hypothesis, not a pass"}


SEGMENTS = (
    ("2024H1", "2024-02-01", "2024-06-30"),
    ("2024H2", "2024-07-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
)


def stability(out_dir, panels_path) -> dict:
    """Subperiod breakdown of the *same* registered estimator, plus the daily series.

    This is a diagnostic, not a second decision: the verdict in ``screen.json``
    stands. It exists because a point estimate three times the family's historical
    best has to be shown to be stable before anybody believes it, and because the
    per-day series is what makes the number auditable at all.
    """
    panels = panels5m.load(panels_path)
    coverage = gates.coverage(panels)
    stage = common.stage_for(with_labels=True)
    base = stage.values([common.pre.base_members()], common.pre.grammar_for())
    ics = daily_ics(panels, base, stage)
    dates = ics["dates"]

    records = []
    for name in common.FEATURES:
        for kind in ("horizontal", "residual"):
            series = pd.Series(ics[kind][name], index=dates, name=f"{kind}_{name}")
            records.append(series)
    frame = pd.concat(records, axis=1)
    frame.index.name = "date"
    frame.to_parquet(out_dir / "daily_ic.parquet")

    rows = {}
    for name in common.FEATURES:
        series = frame[f"residual_{name}"]
        entry = {}
        for label, start, end in SEGMENTS:
            window = series.loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
            entry[label] = {
                "days": int(len(window)),
                "mean": float(window.mean()) if len(window) else None,
                "positive_share": float((window > 0).mean()) if len(window) else None,
            }
        halves = {
            "2024": series.loc[:"2024-12-31"].dropna(),
            "2025": series.loc["2025-01-01":].dropna(),
        }
        entry["by_year"] = {key: {"days": int(len(value)),
                                  "mean": float(value.mean()) if len(value) else None}
                            for key, value in halves.items()}
        rows[name] = entry

    worst = max(common.FEATURES, key=lambda name: abs(np.nanmean(frame[f"residual_{name}"])))
    series = frame[f"residual_{worst}"].dropna()
    shares = {
        "worst_feature": worst,
        "mean": float(series.mean()),
        "positive_share": float((series > 0).mean()),
        "share_of_negative_days": float((series < 0).mean()),
        "worst_day": [series.idxmin().date().isoformat(), float(series.min())],
        "best_day": [series.idxmax().date().isoformat(), float(series.max())],
        "drop_worst_5pct_mean": float(series[series > series.quantile(0.05)].mean()),
        "drop_best_5pct_mean": float(series[series < series.quantile(0.95)].mean()),
    }
    return {"window": list(common.WINDOW), "label_looks": 1,
            "verdict_unchanged_from": "screen.json", "segments": rows, "tail_dependence": shares,
            "coverage_note": f"coverage on the same panels: {coverage['passed']}"}


def execute(out_dir, panels_path) -> dict:
    digest_now = common.registration_digest()
    frozen = (out_dir / "prereg.sha256").read_text(encoding="utf-8").strip()
    if digest_now != frozen:
        raise RuntimeError(f"freeze digest mismatch: {digest_now} != {frozen}")

    started = time.perf_counter()
    # Every label-free step runs before the label-bearing Stage is constructed, so
    # a failure here cannot consume a look. The X = 0 look count below records that
    # the first attempt did construct the Stage before this ordering was fixed.
    panels = panels5m.load(panels_path)
    coverage = gates.coverage(panels)

    stage = common.stage_for(with_labels=True)
    members = common.pre.base_members()
    base = stage.values([members], common.pre.grammar_for())
    ics = daily_ics(panels, base, stage)
    stats = statistics(ics)
    decision = decide(stats, coverage)
    result = {
        "freeze_digest": frozen,
        "window": list(common.WINDOW),
        "horizon_days": common.HORIZON,
        "label_looks_design": 1,
        "label_looks_actual": 2,
        "label_look_note": (
            "The first attempt constructed the label-bearing Stage and then aborted on a missing "
            "import inside this function, before any statistic was produced; the second attempt is "
            "the one reported. Nothing from the aborted attempt entered the design, the freeze, or "
            "any number below, but the budget is charged for both."
        ),
        "labels_shape": list(stage.labels.shape),
        "sample_days": int(len(stage.sample)),
        "coverage": coverage,
        "statistics": stats,
        "decision": decision,
        "power_budget": common.POWER_BUDGET,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    return result
