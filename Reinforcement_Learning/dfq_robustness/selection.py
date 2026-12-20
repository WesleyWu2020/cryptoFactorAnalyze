"""Inner-window scoring shared by the rolling and independent-pool experiments."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic, normalize
from .common import Account, label_days


@dataclass
class Candidate:
    member: dict
    key: str
    arm: str
    seed: int

    @property
    def sign(self):
        return np.sign(self.member["weight"])


def candidates(bank):
    return [Candidate(member, hashlib.sha256(json.dumps(member["ast"], sort_keys=True).encode()).hexdigest(),
                      bank["arm"], bank["seed"])
            for member in bank["members"] if member["weight"] != 0]


def order(candidate):
    return len(candidate.member["rpn"]), candidate.key


class Inner:
    def __init__(self, market, start, outer, base):
        self.market = market
        self.start = start
        self.accounts = []
        self.days = []
        for month in pd.date_range(start, outer - pd.Timedelta(days=1), freq="MS"):
            end = month + pd.offsets.MonthEnd()
            self.days.append(label_days(market, month, end))
            self.accounts.append(Account(market, month, end))
        self.mature = self.days[0].append(self.days[1:])
        self.eligible = market.eligible.loc[self.mature].to_numpy()
        self.labels = market.labels.loc[self.mature].to_numpy()
        self.segments = np.split(np.arange(len(self.mature)), np.cumsum(list(map(len, self.days)))[:-1])
        self.base = base
        self.base_books = self.books(base)

    def books(self, scores):
        return self.books_for_targets([account.targets(scores) for account in self.accounts])

    def books_for_targets(self, targets):
        return pd.concat([account.run(book) for account, book in zip(self.accounts, targets, strict=True)])

    def ic(self, raw, base=None, add=None):
        usable = np.isfinite(raw) & self.eligible
        y = np.where(usable, self.labels, np.nan)
        ic, count = daily_ic(raw if add is None else add, y)
        if base is not None:
            ic -= daily_ic(base, y)[0]
        ic[count < 8] = np.nan
        levels = []
        coverage = []
        for idx in self.segments:
            share = usable[idx].sum() / max(self.eligible[idx].sum(), 1)
            valid = np.isfinite(ic[idx])
            levels.append(float(ic[idx][valid].mean()) if valid.sum() >= 15 and share >= .70 else None)
            coverage.append((float(share), int(valid.sum())))
        return ic, levels, coverage

    def net(self, book):
        return float((book.net_bp - self.base_books.net_bp).mean())

    def record(self, profile, candidate, series, levels, coverage):
        return {"profile": profile, "arm": candidate.arm, "seed": candidate.seed, "ast_sha256": candidate.key,
                "formula": candidate.member["formula"], "direction": int(candidate.sign),
                "tokens": len(candidate.member["rpn"]), "ic": levels, "coverage": coverage,
                "valid": all(level is not None for level in levels), "series": series}


def max_test(rows, segments, draws=10000):
    """Single-step max-t on the registered coverage-qualified family."""
    valid = [row for row in rows if row["valid"]]
    if not valid:
        return {"family": 0, "cutoff": None}
    rng = np.random.default_rng(20261213)
    weights = []
    for segment in segments:
        n = len(segment)
        start = rng.integers(n, size=(draws, (n + 4) // 5))
        picks = (start[..., None] + np.arange(5)).reshape(draws, -1)[:, :n] % n
        frequency = np.zeros((draws, n))
        np.add.at(frequency, (np.arange(draws)[:, None], picks), 1.)
        weights.append(frequency)
    maximum = np.full(draws, -np.inf)
    for offset in range(0, len(valid), 64):
        chunk = valid[offset:offset+64]
        sequences = np.stack([row["series"] for row in chunk], axis=1)
        points = np.array([np.mean(row["ic"]) for row in chunk])
        boot = np.zeros((draws, len(chunk)))
        for segment, f in zip(segments, weights, strict=True):
            panel = sequences[segment]
            denom = f @ np.isfinite(panel).astype(float)
            boot += np.divide(f @ np.nan_to_num(panel), denom, out=np.full_like(denom, np.nan),
                              where=denom > 0) / len(segments)
        for row, point, sample in zip(chunk, points, boot.T, strict=True):
            finite = np.isfinite(sample)
            if finite.sum() < .95 * draws:
                continue
            se = float(sample[finite].std(ddof=1))
            if se <= 1e-12:
                continue
            row["t"] = float(point / se)
            maximum[finite] = np.maximum(maximum[finite], (sample[finite] - point) / se)
    finite = np.isfinite(maximum)
    if finite.sum() < .95 * draws:
        return {"family": len(valid), "cutoff": None}
    cutoff = float(np.quantile(maximum[finite], .90))
    for row in valid:
        row["max_t_pass"] = row.get("t", -np.inf) > cutoff
    return {"family": len(valid), "cutoff": cutoff}


def combine(base, candidates_, panels, eligible, magnitude):
    result = base.to_numpy().copy()
    for candidate in candidates_:
        result += magnitude * candidate.sign * panels[candidate.key].to_numpy()
    return pd.DataFrame(normalize(result, eligible.to_numpy(), fill=True),
                        index=base.index, columns=base.columns)
