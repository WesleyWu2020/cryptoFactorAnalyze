"""One label read: RankIC of the composite, of each member, and of each leave-one-out."""
from __future__ import annotations

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic

from . import common


def _ic(panel: pd.DataFrame, stage) -> np.ndarray:
    values = panel.to_numpy(dtype=float)[stage.sample]
    labels = stage.labels.to_numpy(dtype=float)[stage.sample]
    corr, _ = daily_ic(values, labels, rank=True)
    return corr


def execute(stage, score_map: dict) -> dict:
    # ``daily_ic`` returns one entry per sampled day, not per panel row, so the index
    # has to be the sampled dates rather than the full panel index.
    dates = stage.labels.index[np.asarray(stage.sample)]
    rows = {}
    for name, panel in score_map.items():
        corr = _ic(panel, stage)
        series = pd.Series(corr, index=dates)
        halves = {}
        for label, start, end in common.HALVES:
            block = series.loc[start:end].dropna()
            halves[label] = {
                "mean_rank_ic": float(block.mean()) if len(block) else None,
                "days": int(len(block)),
                "se": block_se(block),
                "positive_share": float((block > 0).mean()) if len(block) else None,
            }
        finite = series.dropna()
        rows[name] = {
            "mean_rank_ic": float(finite.mean()) if len(finite) else None,
            "days": int(len(finite)),
            "se": block_se(finite),
            "t": float(finite.mean() / block_se(finite)) if block_se(finite) > 0 else None,
            "by_half": halves,
            "sign_stable": all(value["mean_rank_ic"] is not None
                               and np.sign(value["mean_rank_ic"]) == np.sign(finite.mean())
                               for value in halves.values()),
        }

    base = pd.Series(_ic(score_map["base"], stage), index=dates)
    matrix = {}
    for name in common.MEMBERS:
        matrix[name] = pd.Series(_ic(score_map[f"member_{name}"], stage), index=dates)
    pair = pd.DataFrame(matrix)
    correlation = pair.corr(min_periods=50).round(3)
    return {
        "label_looks": 1,
        "sample_days": int(len(stage.sample)),
        "labels_shape": list(stage.labels.shape),
        "arms": rows,
        "member_ic_correlation": {left: correlation.loc[left].to_dict() for left in correlation.index},
        "note": ("descriptive; the portfolio decision in stats.json does not use the label"),
    }


def block_se(series: pd.Series) -> float:
    from Reinforcement_Learning.dfq_vol_reversal_2026_12_12 import stats as shared
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < common.BLOCK * 2:
        return float("nan")
    means = shared._block_means(values[:, None], common.BLOCK, common.BOOTSTRAP, common.SEED)[:, 0]
    return float(means.std(ddof=1))
