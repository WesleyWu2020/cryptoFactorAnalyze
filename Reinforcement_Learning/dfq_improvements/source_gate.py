"""Gate candidate ext_v2 information sources before they enter the grammar."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import joint_head, source_panels
from Reinforcement_Learning.dfq_improvements.source_panels import RUN
from Reinforcement_Learning.dfq_robustness import common, evaluate
from Reinforcement_Learning.grammar import EXT_FEATURES
from Reinforcement_Learning.pool import daily_ic

ROLES = {"2024": ("train", "2024-12-31"), "2025": ("validation", "2025-12-31"),
         "2026": ("test", "2026-12-06")}


def _market(role, end):
    return common.stage(common.START, pd.Timestamp(end), training=role == "train")


def _role_data(out, year, role, end):
    """Labels / eligible / base score for a role, cached after the first build."""
    cache = Path(out).resolve() / "cache/gate"
    cache.mkdir(parents=True, exist_ok=True)
    paths = {key: cache / f"{year}_{key}.parquet" for key in ("labels", "eligible", "base")}
    if all(path.is_file() for path in paths.values()):
        return {"labels": pd.read_parquet(paths["labels"]),
                "eligible": pd.read_parquet(paths["eligible"]),
                "base": pd.read_parquet(paths["base"])}
    market = _market(role, end)
    base = _base_scores(market)
    market.labels.to_parquet(paths["labels"])
    market.eligible.to_parquet(paths["eligible"])
    base.to_parquet(paths["base"])
    return {"labels": market.labels, "eligible": market.eligible, "base": base}


def _base_scores(market):
    base = runner.load(joint_head.RUN / "shortlist.json")["base"]
    _, scores = evaluate.basis(market, {"cutoff": str(joint_head.TRAIN_END.date()), "base": base,
                                        "banks": []})
    return scores


def _year_mask_from_labels(labels, year):
    dates = labels.index
    start = pd.Timestamp(f"{year}-01-01")
    end = pd.Timestamp(f"{year}-12-31") if year != "2026" else pd.Timestamp("2026-12-06")
    return (dates >= start) & (dates <= end)


def _cross_section_ic(panel, labels, mask):
    values = panel.to_numpy(float)[mask]
    ic, count = daily_ic(values, labels.to_numpy(float)[mask], rank=True)
    usable = (count >= 8) & np.isfinite(ic)
    if usable.sum() < 20:
        return {"ic": None, "ic_days": int(usable.sum())}
    return {"ic": float(ic[usable].mean()), "ic_days": int(usable.sum()),
            "ic_pos_share": float((ic[usable] > 0).mean())}


def _rank_corr(left, right, eligible):
    mask = eligible & np.isfinite(left) & np.isfinite(right)
    if mask.sum() < 8:
        return None
    a = pd.Series(left[mask]).rank().to_numpy()
    b = pd.Series(right[mask]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def gate(out=RUN):
    out = Path(out).resolve()
    folder = out / "inputs"
    manifest = json.loads((folder / "ext_v2_manifest.json").read_text())
    fields = [name for name in manifest["fields"] if name not in manifest["base"]]
    data = {year: _role_data(out, year, role, end) for year, (role, end) in ROLES.items()}
    from Reinforcement_Learning.mining.snapshot_ext import read_feature_panels
    all_panels = {year: read_feature_panels(folder / f"ext_v2_{ROLES[year][0]}.h5", fields)
                  for year in ROLES}
    existing = read_feature_panels(folder / "ext_v2_train.h5", manifest["base"])
    train = data["2024"]
    existing_panels = {
        name: frame.reindex(index=train["labels"].index, columns=train["labels"].columns)
        for name, frame in {**existing, "_base_score": train["base"]}.items()}
    sample_dates = train["labels"].index[::5]
    rows = []
    for name in fields:
        row = {"field": name}
        for year in ROLES:
            labels = data[year]["labels"]
            year_mask = _year_mask_from_labels(labels, year)
            panel = all_panels[year][name].reindex(index=labels.index, columns=labels.columns)
            values = panel.to_numpy(float)[year_mask]
            eligible = data[year]["eligible"].to_numpy()[year_mask]
            valid = np.isfinite(values) & eligible
            row[f"coverage_{year}"] = float(valid.sum() / max(eligible.sum(), 1))
            stats = _cross_section_ic(panel, labels, year_mask)
            row[f"ic_{year}"] = stats["ic"]
            row[f"ic_days_{year}"] = stats["ic_days"]
            row[f"ic_pos_{year}"] = stats.get("ic_pos_share")
        panel = all_panels["2024"][name].reindex(index=train["labels"].index,
                                                 columns=train["labels"].columns)
        correlations = {}
        for sample in sample_dates:
            idx = train["labels"].index.get_loc(sample)
            eligible = train["eligible"].iloc[idx].to_numpy()
            left = panel.iloc[idx].to_numpy(float)
            if not np.isfinite(left[eligible]).any():
                continue
            for other, other_panel in existing_panels.items():
                right = other_panel.iloc[idx].to_numpy(float)
                value = _rank_corr(left, right, eligible)
                if value is not None:
                    correlations.setdefault(other, []).append(value)
        summary = {other: float(np.mean(np.abs(values))) for other, values in correlations.items()}
        if summary:
            top = sorted(summary.items(), key=lambda item: -item[1])[:3]
            row["max_abs_corr"] = top[0][1]
            row["max_corr_with"] = top[0][0]
            row["top_corrs"] = json.dumps({k: round(v, 3) for k, v in top})
        rows.append(row)
        print(f"{name:40s} cov {row['coverage_2024']:.2f} "
              f"ic24 {row['ic_2024'] if row['ic_2024'] is None else round(row['ic_2024'], 4)} "
              f"ic25 {row['ic_2025'] if row['ic_2025'] is None else round(row['ic_2025'], 4)} "
              f"ic26 {row['ic_2026'] if row['ic_2026'] is None else round(row['ic_2026'], 4)} "
              f"maxcorr {row.get('max_abs_corr', 0):.2f} ({row.get('max_corr_with', '')})", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "ext_v2_gate.csv", index=False)
    runner.dump(folder / "ext_v2_gate.json", {"rows": rows})
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    gate(args.out)


if __name__ == "__main__":
    main()
