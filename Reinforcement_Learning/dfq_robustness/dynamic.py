"""Monthly shrinkage, suspension and recovery of the frozen initial five."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.pool import daily_ic, normalize
from .common import Account, BASE, START, compare_frames, joint_intervals, prefix, stage, values


@dataclass
class Health:
    state: str = "normal"
    weak: int = 0
    strong: int = 0
    missing: int = 0
    b: float = 1.0
    c: float = 1.0

    def update(self, fast, slow):
        if not (np.isfinite(fast) and np.isfinite(slow)):
            self.missing += 1
            if self.missing >= 2:
                self.weak = self.strong = 0
            return
        self.missing = 0
        self.weak = self.weak + 1 if fast <= 0 and slow <= 0 else 0
        self.strong = self.strong + 1 if fast > 0 and slow > 0 else 0
        self.b = float(np.clip(.5 + .5 * (fast + slow), .1, 1))
        if self.state == "stopped":
            if self.strong >= 2:
                self.state = "trial"
                self.c = min(self.b, .25)
            else:
                self.c = 0.
        elif self.state == "trial":
            self.state = "normal" if fast > 0 and slow > 0 else "stopped"
            self.c = self.b if self.state == "normal" else 0.
        elif self.weak >= 2:
            self.state, self.c = "stopped", 0.
        else:
            self.c = min(self.b, .25) if min(fast, slow) <= 0 else self.b


def block_icir(ic, end, days):
    index = pd.date_range(end - pd.Timedelta(days=days - 1), end)
    a = ic.reindex(index).to_numpy().reshape(-1, 5)
    counts = np.isfinite(a).sum(axis=1)
    good = counts >= 3
    if good.sum() < (12 if days == 90 else 24):
        return np.nan
    blocks = np.nansum(a[good], axis=1) / counts[good]
    return blocks.mean() / max(blocks.std(ddof=1), .02)


def cap(weights):
    active = np.flatnonzero(weights)
    if len(active) < 2:
        return np.zeros_like(weights)
    shares = abs(weights) / abs(weights).sum()
    anchor = int(shares.argmax())
    if shares[anchor] > .5:
        keep = active[active != anchor]
        shares[keep] *= .5 / shares[keep].sum()
        shares[anchor] = .5
    return np.sign(weights) * shares


def replay(market, members):
    mask = market.eligible.to_numpy()
    raw = np.stack([values(market, m).to_numpy() for m in members], axis=-1)
    weights = np.array([m["weight"] for m in members])
    labels = market.labels.to_numpy()
    daily = pd.DataFrame(index=market.open.index)
    z = np.stack([normalize(raw[..., j], mask, fill=True) for j in range(len(members))], axis=-1)
    dates = market.open.index
    for j, m in enumerate(members):
        ic, pairs = daily_ic(raw[..., j] * np.sign(weights[j]), labels)
        daily[m["name"]] = np.where(pairs >= 8, ic, np.nan)
        daily[m["name"] + "_coverage"] = np.isfinite(raw[..., j]).sum(axis=1) / np.maximum(1, mask.sum(axis=1))
    changes = []
    histories = [Health() for _ in members]
    schedule = {"A": pd.DataFrame([weights], index=[dates[0]]),
                "B": {dates[0]: weights}, "C": {dates[0]: weights}}
    for month in pd.date_range("2025-01-01", market.maturity, freq="MS"):
        cutoff = month - pd.Timedelta(days=7)
        for j, (m, health) in enumerate(zip(members, histories, strict=True)):
            ic = daily[m["name"]]
            fast, slow = (block_icir(ic, cutoff, n) for n in (90, 180))
            health.update(fast, slow)
            changes.append({"month": month, "factor": m["name"], "last_mature_signal": cutoff,
                            "icir90": fast, "icir180": slow, **vars(health)})
        schedule["B"][month] = weights * np.array([h.b for h in histories])
        schedule["C"][month] = cap(weights * np.array([h.c for h in histories]))
        for j, rec in enumerate(changes[-len(members):]):
            rec.update(weight_B=schedule["B"][month][j], weight_C=schedule["C"][month][j])
    panels = {}
    for arm, rows in schedule.items():
        weights_by_day = (rows if arm == "A" else pd.DataFrame.from_dict(rows, orient="index"))
        weights_by_day = weights_by_day.reindex(dates, method="ffill").to_numpy()
        used = np.where(np.isfinite(z), z, 0) * weights_by_day[:, None, :]
        score = used.sum(axis=-1)
        panels[arm] = pd.DataFrame(normalize(score, mask, fill=True), index=dates, columns=market.open.columns)
        label_valid = np.isfinite(labels)
        n = label_valid.sum(axis=1)
        ic, _ = daily_ic(score, labels)
        centered = np.where(label_valid, score - (np.where(label_valid, score, 0).sum(axis=1)
                                                  / np.maximum(n, 1))[:, None], 0)
        denom = np.sqrt((centered**2).sum(axis=1) * np.nansum(labels**2, axis=1))
        for j, member in enumerate(members):
            cov = np.nansum(used[..., j] * labels, axis=1)
            daily[f"{arm}_{member['name']}_contribution"] = np.divide(
                cov, denom, out=np.full(len(dates), np.nan), where=np.isfinite(ic) & (denom > 0))
        daily[arm] = ic
        daily[f"{arm}_rank"] = daily_ic(score, labels, rank=True)[0]
    return panels, pd.DataFrame(changes), daily


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    runner.dump(out / "design.json", {"lookbacks": [90, 180], "block_days": 5, "min_blocks": [12, 24],
                "roll_frequency": "monthly", "cap": .5, "profiles": ["A", "B", "C"],
                "execution": runner.load(BASE / "training/config.json")["execution"],
                "annual_maturity": ["2025-12-31", "2026-12-12"],
                "frozen_sha256": runner.digest(BASE / "training/frozen.json")})
    members = runner.load(BASE / "training/frozen.json")["ensembles"]["initial"][0]
    market = stage(START, "2026-12-12", extended=False)
    panels, weights, daily = replay(market, members)
    weights.to_csv(out / "monthly_weights.csv", index=False)
    daily.to_parquet(out / "daily_contributions.parquet")
    checks, results, ledgers, positions, contrasts = {}, {}, {}, {}, []
    for cutoff in ("2025-06-30", "2025-12-31", "2026-06-30"):
        cut, cut_weights, _ = replay(prefix(market, cutoff), members)
        pd.testing.assert_frame_equal(weights[weights.month <= cutoff].reset_index(drop=True), cut_weights)
        checks[cutoff] = {arm: compare_frames(panels[arm], panel) for arm, panel in cut.items()}
        for arm, panel in cut.items():
            end = pd.Timestamp(cutoff)
            start = pd.Timestamp(f"{end.year}-01-01")
            account = Account(market, start, end)
            assert (account.targets(panel).values == account.targets(panels[arm]).values).all()
    for role, start, end in (("validation", "2025-01-01", "2025-12-31"), ("test", "2026-01-01", "2026-12-12")):
        account = Account(market, pd.Timestamp(start), pd.Timestamp(end))
        target = {name: account.targets(panel) for name, panel in panels.items()}
        # The reference score path has a different entry point, so verify the
        # explicit-target path against the delivered daily initial-account ledger.
        ledger = {name: account.run(panel) for name, panel in target.items()}
        expected = pd.read_parquet(BASE / role / "ledgers.parquet").loc["initial", "net_bp"]
        np.testing.assert_allclose(ledger["A"].net_bp, expected.reindex(ledger["A"].index),
                                   atol=1e-8, rtol=0)
        ref_ic = pd.read_parquet(BASE / role / "daily_ic.parquet")["initial"]
        np.testing.assert_allclose(daily.loc[ref_ic.index, "A"], ref_ic, atol=1e-10, rtol=0)
        ledgers[role] = pd.concat(ledger, names=["arm", "date"])
        positions[role] = pd.concat(target, names=["arm", "date"])
        contrasts.append(pd.DataFrame({"B-A": ledger["B"].net_bp - ledger["A"].net_bp,
                                      "C-A": ledger["C"].net_bp - ledger["A"].net_bp,
                                      "C-B": ledger["C"].net_bp - ledger["B"].net_bp}))
        results[role] = {}
        for arm, book in ledger.items():
            ret = book.net_bp / 10000
            nav = (1 + ret).cumprod()
            score = daily.loc[ref_ic.index, [arm, arm + "_rank"]]
            results[role][arm] = {**book.mean().to_dict(), "ic": score[arm].mean(),
                                  "rank_ic": score.iloc[:, 1].mean(), "ic_days": int(score[arm].count()),
                                  "max_drawdown": (nav / nav.cummax().clip(lower=1) - 1).min(),
                                  "sharpe": np.sqrt(365) * ret.mean() / ret.std(),
                                  "active_targets": int(target[arm].abs().sum(axis=1).gt(0).sum()),
                                  "forced_exits": book.attrs["forced_exits"]}
    pd.concat(ledgers, names=["role", "arm", "date"]).to_parquet(out / "ledgers.parquet")
    pd.concat(positions, names=["role", "arm", "date"]).to_parquet(out / "targets.parquet")
    paired = pd.concat(contrasts)
    paired.groupby(paired.index.to_period("M")).mean().to_csv(out / "monthly_contrasts.csv")
    paired.groupby(paired.index.to_period("Q")).mean().to_csv(out / "quarterly_contrasts.csv")
    runner.dump(out / "cutoff_checks.json", checks)
    runner.dump(out / "results.json", {"annual": results, "contrasts": {
        str(block): joint_intervals(contrasts, block) for block in (5, 10, 20)}, "without_best_month": {
        key: paired.loc[paired.index.to_period("M") != paired[key].groupby(paired.index.to_period("M")).mean().idxmax(),
                        key].mean() for key in paired}})


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]))
