"""Frozen B1 controls operating only on supplied signal inputs."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from factor_analyse.factor_mining import signed_shock_recovery_30m as factor
from factor_common.loader import load_factor

D = Path(__file__).resolve().parents[1] / "factor_analyse/factor_mining/post_shock_recovery_factor.py"
D_SHA256 = "bd4131811bb54af7e24ac1f836f8b749649f8ee5fdd04f470486e140648c3508"
DESIGNATED_SEED = 20261210
REFERENCE_SEEDS = range(20261211, 20263211)


def direct_control(data_ctx):
    if hashlib.sha256(D.read_bytes()).hexdigest() != D_SHA256:
        raise ValueError("SOURCE_DRIFT: frozen D")
    return load_factor(D).calc_factor(data_ctx)


def event_controls(data_ctx):
    rows = []
    coins = data_ctx["open"].columns
    for day, valid, event, kernel in factor.shock_days(data_ctx):
        c, s = (np.where(valid, 0., np.nan) for _ in range(2))
        sign = np.zeros(len(coins), dtype=int)
        volume = np.full(len(coins), np.nan)
        if kernel is not None:
            columns, c_score = factor.response(kernel, event)
            _, s_score = factor.response(kernel, event, before=True)
            c[columns], s[columns] = c_score, s_score
            sign[columns] = np.sign(kernel[3][event[columns], columns]).astype(int)
            volume[valid] = kernel[2][:, valid].sum(axis=0)
        row = pd.DataFrame({"date": day, "instrument": coins, "C": c, "S": s,
                            "event_bar": event, "sign": sign, "quote_volume": volume})
        for name in ("C", "S"):
            row[f"{name}_status"] = np.select(
                [~valid, event < 0, row[name].eq(0)],
                ["input_missing", "eligible_not_triggered", "triggered_true_zero"],
                default="triggered_nonzero")
        rows.append(row)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def placebo(common, seed=DESIGNATED_SEED):
    """Permute values inside fixed date-specific strata using keyed priorities."""
    if seed != DESIGNATED_SEED and seed not in REFERENCE_SEEDS:
        raise ValueError("Unregistered placebo seed")
    rows = common.sort_values(["date", "instrument"]).reset_index(drop=True).copy()
    if rows.duplicated(["date", "instrument"]).any() or not np.isfinite(rows[["C", "quote_volume"]]).all().all():
        raise ValueError("Placebo requires unique, jointly supported finite coin-days")
    rows["volume_tercile"] = np.ceil(rows.groupby("date")["quote_volume"].rank(method="average", pct=True) * 3).astype(int)
    rows["hour"] = rows["event_bar"].where(rows["event_bar"].ge(0), -12) // 12
    rows["triggered"] = rows["event_bar"].ge(0)
    rows["P"] = rows["C"]
    rows["P_source"] = rows["instrument"]
    priorities = {coin: hashlib.sha256(f"{seed}:{coin}".encode()).digest() for coin in rows["instrument"].unique()}
    for _, stratum in rows.groupby(["date", "triggered", "sign", "hour", "volume_tercile"], sort=False):
        source = stratum.index
        if stratum["triggered"].iat[0]:
            dest = sorted(source, key=lambda index: priorities[rows.at[index, "instrument"]])
            rows.loc[dest, "P"] = rows.loc[source, "C"].to_numpy()
            rows.loc[dest, "P_source"] = rows.loc[source, "instrument"].to_numpy()
        rows.loc[source, "stratum_size"] = len(source)
    return rows


def persistence(scores, column, segments):
    """Mean adjacent-day rank persistence on the same coins within each fold."""
    wide = scores.pivot(index="date", columns="instrument", values=column)
    means = []
    for start, end in segments:
        window = wide.loc[start:end]
        daily = []
        for left, right in zip(window.index, window.index[1:]):
            if (right - left).days == 1:
                paired = window.loc[[left, right]].dropna(axis=1)
                daily.append(paired.iloc[0].corr(paired.iloc[1], method="spearman")
                             if len(paired.columns) >= 2 else np.nan)
        finite = [value for value in daily if np.isfinite(value)]
        means.append(float(np.mean(finite)) if finite else None)
    return means


def target_accounts(base, c, d, s, pit, quality, risk, events, profile, *, placebo_seed=DESIGNATED_SEED):
    """Construct seven target matrices on one support, before touching execution inputs."""
    from factor_common.grouping import target_weights

    scores = {"B": base, "C": c, "D": d, "S": s}
    if any(not frame.index.equals(base.index) or not frame.columns.equals(base.columns)
           for frame in [c, d, s, pit, quality, risk]):
        raise ValueError("Common-support inputs must share exact axes")
    support = pit.eq(True) & quality.eq(True) & risk.eq(True)
    for frame in scores.values():
        support &= np.isfinite(frame)
    keys = support.where(support).stack().dropna().rename("included").rename_axis(["date", "instrument"]).reset_index()
    common = keys.merge(events, on=["date", "instrument"], how="left", validate="one_to_one")
    cx = c.where(support).stack().dropna().rename("expected_C").rename_axis(["date", "instrument"]).reset_index()
    common = common.merge(cx, on=["date", "instrument"], validate="one_to_one")
    if not common["C"].eq(common["expected_C"]).all():
        raise ValueError("Event and candidate scores differ")
    shuffled = placebo(common, placebo_seed)
    scores["P"] = shuffled.pivot(index="date", columns="instrument", values="P").reindex_like(base)
    zs = {}
    for name, frame in scores.items():
        values = frame.where(support)
        sd = values.std(axis=1, ddof=0)
        zs[name] = values.sub(values.mean(axis=1), axis=0).div(sd.where(sd > 0), axis=0)
    b, c = zs["B"], zs["C"]
    arms = {"B": b, "Z": b + 0. * c, "O": .90 * b + .10 * c, "C_only": c}
    arms.update({f"{name}_arm": .90 * b + .10 * zs[name] for name in ("D", "S", "P")})
    targets = {name: target_weights(frame, profile)["long_short"] for name, frame in arms.items()}
    counts = support.sum(axis=1)
    sufficient = (counts >= 10) & counts.div(pit.eq(True).sum(axis=1).replace(0, np.nan)).ge(.80)
    for standardized in zs.values():
        sufficient &= np.isfinite(standardized).sum(axis=1).eq(counts)
    return {"support": support, "support_pass": sufficient, "score": arms, "target": targets, "placebo": shuffled}
