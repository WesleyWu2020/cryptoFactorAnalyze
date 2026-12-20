"""Pre-flight screen of the 21 ext_v3 fields against fixed templates (train 2024).

Reads only 2024 training labels (no validation/test dates), computes each
field x template candidate's daily residual IC after projecting out the five
frozen initial anchors, and reports 2024H1/2024H2 means, block-bootstrap CIs and a
White reality-check p-value across all hypotheses. Output goes to JSON; nothing
here changes production code or configuration.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Reinforcement_Learning.grammar import EXTERNAL_FEATURES, Grammar  # noqa: E402
from Reinforcement_Learning.market import INITIAL_FORMULAS, Stage  # noqa: E402
from Reinforcement_Learning.mining.inference import interval, white_reality_check  # noqa: E402
from Reinforcement_Learning.pool import normalize  # noqa: E402
from Reinforcement_Learning.runner import read_config  # noqa: E402

DATA = ROOT / "data/crypto_quant.h5"
CONFIG = ROOT / "Reinforcement_Learning/configs/dfq_external_v2_2024_25_26h2.json"
SNAPSHOT = ROOT / "outputs/dfq_ext_v3_2026h1_2026_12_20/market_snapshot_ext_v3_20260630.h5"
DEFAULTS_OUT = ROOT / "outputs/dfq_ext_v3_2026h2_2026_12_20/preflight_external_screen.json"

TEMPLATES = (
    ("level", "{f}"),
    ("tsmean20", "TsMean({f}, 20)"),
    ("tsstd20", "TsStd({f}, 20)"),
    ("rank", "Rank({f})"),
    ("corr_ret1_20", "TsCorr({f}, ret1, 20)"),
)


def residual_daily_ic(candidate, designs, labels, eligible, dates):
    days, coins = candidate.shape
    out = np.full(days, np.nan)
    anchor_finite = np.isfinite(designs).all(axis=-1)
    for day in range(days):
        keep = eligible[day] & anchor_finite[day] & np.isfinite(candidate[day]) & np.isfinite(labels[day])
        if keep.sum() < 12:
            continue
        y = candidate[day, keep]
        y = y - y.mean()
        X = designs[day, keep]
        X = X - X.mean(axis=0)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        target = labels[day, keep]
        target = target - target.mean()
        denom = np.sqrt(float(resid @ resid) * float(target @ target))
        if denom > 0:
            out[day] = float(np.clip((resid @ target) / denom, -1.0, 1.0))
    return pd.Series(out, index=dates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULTS_OUT)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)

    config = read_config(args.config)
    stage = Stage(DATA, config, "train", feature_set="ext_v3", ext_path=args.snapshot)
    grammar = Grammar(config["max_tokens"], config["window_copies"], "ext_v3")
    sample = stage.sample
    eligible = stage.eligible.to_numpy()[sample]
    labels = stage.labels.to_numpy(dtype=float)[sample]
    dates = stage.labels.index[sample]

    anchors = []
    for formula in INITIAL_FORMULAS.values():
        raw = stage.evaluator(grammar.parse_formula(formula)).to_numpy(dtype=float)[sample]
        anchors.append(normalize(raw, eligible, fill=False))
    designs = np.stack(anchors, axis=-1)

    base_context = stage.context
    rows = []
    series_by_key = {}
    for field in EXTERNAL_FEATURES:
        candidates = {}
        for name, template in TEMPLATES:
            node = grammar.parse_formula(template.format(f=field))
            raw = stage.evaluator(node).to_numpy(dtype=float)[sample]
            candidates[name] = raw
        masked = base_context[field].where(stage.eligible)
        diff = masked.diff().to_numpy(dtype=float)[sample]
        if any(np.isfinite(row).any() for row in diff):
            candidates["diff1"] = diff
        for name, raw in candidates.items():
            z = normalize(raw, eligible, fill=False)
            if not np.isfinite(z).any():
                continue
            daily = residual_daily_ic(z, designs, labels, eligible, dates)
            valid = daily.dropna()
            if len(valid) < 40:
                continue
            h1 = valid[valid.index <= pd.Timestamp("2024-06-30")]
            h2 = valid[valid.index > pd.Timestamp("2024-06-30")]
            if len(h1) < 20 or len(h2) < 20:
                continue
            low, high = interval(valid, block=10, draws=2000)
            mean = float(valid.mean())
            m1, m2 = float(h1.mean()), float(h2.mean())
            rows.append({
                "field": field, "template": name, "n_days": int(len(valid)),
                "mean_all": mean, "mean_h1": m1, "mean_h2": m2,
                "ci95_low": low, "ci95_high": high,
                "same_sign": bool(m1 * m2 > 0),
                "ci_excludes_zero": bool(np.isfinite(low) and np.isfinite(high)
                                        and (low > 0 or high < 0)),
            })
            series_by_key[f"{field}|{name}"] = daily

    daily_matrix = pd.DataFrame(series_by_key)
    wrc_nodir = white_reality_check(pd.concat([daily_matrix, -daily_matrix], axis=1),
                                    block=10, draws=2000)
    wrc_pos = white_reality_check(daily_matrix, block=10, draws=2000)
    for row in rows:
        row["passes_screen"] = bool(row["same_sign"] and row["ci_excludes_zero"]
                                    and wrc_nodir["p_value"] <= 0.05)

    rows.sort(key=lambda row: (row["passes_screen"], abs(row["mean_all"])), reverse=True)
    report = {
        "config": str(args.config.relative_to(ROOT)), "snapshot": str(args.snapshot.relative_to(ROOT)),
        "train_window": config["stages"]["train"],
        "anchor_formulas": INITIAL_FORMULAS, "templates": [name for name, _ in TEMPLATES] + ["diff1"],
        "n_hypotheses": len(rows), "wrc_nodirection": wrc_nodir, "wrc_positive": wrc_pos,
        "n_passing": sum(row["passes_screen"] for row in rows),
        "hypotheses": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    frame = pd.DataFrame(rows)
    print(f"hypotheses={len(rows)} wrc_nodirection p={wrc_nodir['p_value']:.4f} "
          f"wrc_positive p={wrc_pos['p_value']:.4f} n_passing={report['n_passing']}")
    columns = ["field", "template", "mean_all", "mean_h1", "mean_h2",
               "ci95_low", "ci95_high", "same_sign", "ci_excludes_zero"]
    print(frame.head(15)[columns].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
