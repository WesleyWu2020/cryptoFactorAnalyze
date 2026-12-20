"""Candidate construction: one mechanism, every panel already oriented.

All panels are daily and depend only on the signal day and earlier. The
market-model residual uses a beta estimated strictly through ``D-1``; the
idiosyncratic scale uses returns through ``D-1``; attention uses same-day
activity, which is known at the UTC close and precedes the next-open execution.

Orientation: every panel is multiplied by its registered ``direction`` so that
**higher always means higher expected forward relative return**. The overlay and
the ledger therefore always use ``+1``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common


def context(stage) -> dict:
    """Daily panels aligned to the stage, masked to the stage's eligible set."""
    eligible = stage.eligible
    out = {"eligible": eligible}
    for field in ("close", "quote_volume", "trade_count", "volume"):
        out[field] = stage.context[field].reindex(index=eligible.index,
                                                  columns=eligible.columns)
    return out


def _returns(ctx: dict) -> pd.DataFrame:
    close = ctx["close"]
    usable = ctx["eligible"] & np.isfinite(close) & (close > 0)
    previous = close.shift(1)
    good = usable & np.isfinite(previous) & (previous > 0)
    return (close / previous - 1.0).where(good)


def _market(ctx: dict, returns: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-out equal-weight market return for every coin-day.

    For an eligible coin the market is the equal-weight mean of the *other*
    eligible coins on the same day; for an ineligible coin it is the mean of all
    eligible coins. Days with fewer than three members are dropped.
    """
    own = returns.fillna(0.0)
    total = own.sum(axis=1)
    count = returns.notna().sum(axis=1)
    denom = count.to_numpy()[:, None] - returns.notna().to_numpy().astype(int)
    numerator = total.to_numpy()[:, None] - own.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        values = numerator / denom
    values[~(denom >= 3)] = np.nan
    return pd.DataFrame(values, index=returns.index, columns=returns.columns)


def _beta(market: pd.DataFrame, returns: pd.DataFrame, window: int) -> pd.DataFrame:
    """Market-model beta through ``D-1`` (never uses the signal day's own move)."""
    x = market.shift(1)
    y = returns.shift(1)
    minimum = max(10, window // 3)
    out = {}
    for column in returns.columns:
        cov = y[column].rolling(window, min_periods=minimum).cov(x[column])
        var = x[column].rolling(window, min_periods=minimum).var()
        with np.errstate(divide="ignore", invalid="ignore"):
            out[column] = cov / var
    frame = pd.DataFrame(out, index=returns.index, columns=returns.columns)
    return frame.where(np.isfinite(frame))


def _epsilon(ctx: dict, market: pd.DataFrame, beta: pd.DataFrame, days: int) -> pd.DataFrame:
    returns = _returns(ctx)
    if days == 1:
        own = returns
        common_part = market
    else:
        own = returns.rolling(days, min_periods=days).sum()
        common_part = market.rolling(days, min_periods=days).sum()
    return own - beta * common_part


def _percentile(panel: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    return panel.where(eligible).rank(axis=1, pct=True, method="average")


def _attention(ctx: dict, kind: str) -> pd.DataFrame:
    eligible = ctx["eligible"]
    if kind == "qv":
        return _percentile(ctx["quote_volume"], eligible)
    if kind == "tc":
        return _percentile(ctx["trade_count"], eligible)
    if kind == "rel":
        quote = ctx["quote_volume"].where(eligible & (ctx["quote_volume"] > 0))
        average = quote.rolling(common.ATT_WINDOW, min_periods=max(5, common.ATT_WINDOW // 2)).mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log(quote / average)
        return _percentile(pd.DataFrame(ratio, index=quote.index, columns=quote.columns), eligible)
    raise ValueError(f"unknown attention kind {kind!r}")


def _shuffled_attention(attention: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Permute the attention values across the eligible coins of each day.

    The generator is seeded **per UTC date**, not per row position, so a date gets
    the same permutation whether the panel was built on the fit grid, the score
    grid or a truncated history. A row-order seed would make the placebo a
    different draw in every stage and would defeat the dynamic cutoff check.
    """
    values = attention.to_numpy(dtype=float, copy=True)
    mask = eligible.to_numpy(dtype=bool)
    for row, date in enumerate(attention.index):
        columns = np.flatnonzero(mask[row])
        if len(columns) > 1:
            rng = np.random.default_rng([common.PLACEBO_SEED, int(pd.Timestamp(date).value)])
            values[row, columns] = values[row, rng.permutation(columns)]
    return pd.DataFrame(values, index=attention.index, columns=attention.columns)


def _tercile_sign(attention: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """``+1`` for the bottom third, ``-1`` for the top third, ``0`` in between."""
    values = attention.to_numpy(dtype=float)
    out = np.zeros_like(values)
    low = values <= (1.0 / 3.0)
    high = values >= (2.0 / 3.0)
    out[np.where(np.isfinite(values), low, False)] = 1.0
    out[np.where(np.isfinite(values), high, False)] = -1.0
    return pd.DataFrame(out, index=attention.index, columns=attention.columns).where(eligible)


def build(stage) -> dict[str, pd.DataFrame]:
    """Every registered candidate panel on this stage's calendar, already oriented."""
    ctx = context(stage)
    eligible = ctx["eligible"]
    returns = _returns(ctx)
    market = _market(ctx, returns)
    beta = _beta(market, returns, common.BETA_WINDOW)
    epsilon = {days: _epsilon(ctx, market, beta, days) for days in (1, 3, 5)}
    sigma = epsilon[1].shift(1).rolling(common.VOL_WINDOW,
                                        min_periods=max(5, common.VOL_WINDOW // 2)).std()
    with np.errstate(divide="ignore", invalid="ignore"):
        epsilon_vol = epsilon[1] / sigma
    attention = {kind: _attention(ctx, kind) for kind in ("qv", "tc", "rel")}
    placebo_attention = _shuffled_attention(attention["qv"], eligible)
    max_return = returns.rolling(5, min_periods=3).max()

    panels: dict[str, pd.DataFrame] = {}
    for item in common.CANDIDATES:
        name, kind = item["name"], item["kind"]
        direction = item["direction"]
        if kind == "flip":
            eps = epsilon_vol if item.get("volnorm") else epsilon[item["epsilon_days"]]
            att = attention[item["attention"]]
            if item["mode"] == "continuous":
                panel = eps * (0.5 - att)
            elif item["mode"] == "tercile":
                panel = eps * _tercile_sign(att, eligible)
            else:
                raise ValueError(f"unknown flip mode {item['mode']!r}")
        elif kind == "plain":
            eps = epsilon[item["epsilon_days"]]
            if "abs" in name:
                panel = eps.abs()
            else:
                panel = eps
        elif kind == "beta":
            panel = beta
        elif kind == "attention":
            panel = attention[item["attention"]]
        elif kind == "max":
            panel = max_return
        elif kind == "placebo":
            panel = epsilon[item["epsilon_days"]] * (0.5 - placebo_attention)
        else:
            raise ValueError(f"unknown candidate kind {kind!r}")
        oriented = panel.where(eligible) * float(direction)
        panels[name] = oriented.where(np.isfinite(oriented))
    return panels


def raw_labels(stage, horizon: int = common.HORIZON) -> pd.DataFrame:
    """Forward returns with the same mask the stage applies before z-scoring.

    ``Stage.label_panel`` computes ``make_labels`` then keeps only rows whose exit
    lands inside the stage and masks to the eligible pool. This reproduces those
    steps without the cross-sectional z-score, so the trading proxy can work in
    return units.
    """
    from factor_common.labels import label_dates, make_labels

    usable = stage.open.where(np.isfinite(stage.open) & (stage.open > 0))
    values = make_labels(usable, horizon)
    _, exits = label_dates(values.index, horizon)
    selected = (values.index >= stage.start) & (exits <= stage.maturity)
    values = values.where(stage.eligible)
    values.loc[~selected] = np.nan
    return values
