"""Point-in-time inputs for quarterly composite-weight research."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from daily_pipeline.config import DailyStrategyConfig
from data.crypto_quant.universe import HISTORICAL_CONTRACT_END_DATES
from factor_common.data_provider import DataProvider
from factor_common.loader import load_factor
from factor_common.profiles import BacktestProfile, resolve_profile
from factor_common.validation import scan_future_leaks
from factor_common.value_engine import compute_factor
from portfolio.portfolio_builder.composite import composite_targets, weighted_composite_score, zscore
from portfolio.portfolio_builder.fixed_weights import combine_targets


class _ValueQualityCache:
    """Reuse only K-line flags during value computation, never ledger quality.

    These two stored same-day fields are independent of the requested warmup
    boundary. Funding exit-tail checks may depend on that boundary, so the
    accounting phase still calls the original provider on its exact interval.
    Each cutoff load owns a fresh cache from its own as-of provider.
    """
    FIELDS = ("has_complete_kline", "has_placeholder_kline")

    def __init__(self, provider, *, start, end):
        self.provider = provider
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        self.quality = None

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def get_quality(self, *, start, end, symbols):
        if self.quality is None:
            self.quality = self.provider.get_quality(
                start=self.start, end=self.end, symbols=symbols,
            ).loc[:, list(self.FIELDS)].copy()
        days = pd.date_range(start, min(pd.Timestamp(end), self.end), name="date")
        index = pd.MultiIndex.from_product([days, symbols], names=["date", "instrument"])
        return self.quality.reindex(index).copy()


@dataclass
class ResearchPanel:
    config: DailyStrategyConfig
    profile: BacktestProfile
    values: dict[str, pd.DataFrame]
    standardized: dict[str, pd.DataFrame]
    opens: pd.DataFrame
    events: pd.DataFrame
    quality: pd.DataFrame
    settlements: pd.DataFrame
    diagnostics: dict

    @property
    def names(self):
        return list(self.values)

    def slice(self, start, end):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        times = pd.to_datetime(self.events.funding_time, utc=True).dt.tz_localize(None)
        days = self.quality.index.get_level_values("date")
        return replace(
            self,
            values={k: v.loc[start:end] for k, v in self.values.items()},
            standardized={k: v.loc[start:end] for k, v in self.standardized.items()},
            opens=self.opens.loc[start:end],
            events=self.events.loc[(times >= start) & (times < end + pd.Timedelta(days=1))],
            quality=self.quality.loc[(days >= start) & (days <= end)],
            settlements=self.settlements.loc[start:end],
        )


def load_panel(config, *, start, end, as_of, fee_rate, slippage, cache_dir=None):
    """Recompute through an as-of provider; optional cache is freshly written only."""
    findings = scan_future_leaks([m.path for m in config.factors])
    if findings:
        raise ValueError(f"future-leak findings: {findings}")
    provider = DataProvider(config.h5_path, as_of=as_of)
    profile = resolve_profile("perp_1d", {
        "rebalance_days": config.rebalance_days, "anchor_date": config.anchor_date,
        "n_groups": config.n_groups, "gross_exposure": config.gross_limit,
        "fee_rate": fee_rate, "slippage": slippage, "include_funding": True,
        "funding_price_mode": "strict",
    })
    if config.combine_mode != "composite":
        raise ValueError("quarterly comparison requires the daily composite strategy")
    specs = [load_factor(member.path) for member in config.factors]
    value_provider = _ValueQualityCache(
        provider, start=pd.Timestamp(start) - pd.Timedelta(days=max(s.setting["warmup_bars"] for s in specs)),
        end=min(pd.Timestamp(end), pd.Timestamp(as_of)),
    )
    values, standardized, diagnostics = {}, {}, {"static_findings": findings}
    for member, spec in zip(config.factors, specs):
        matrix, diag = compute_factor(spec, value_provider, start=start, end=min(pd.Timestamp(end), pd.Timestamp(as_of)))
        values[spec.factor_id] = matrix
        standardized[spec.factor_id] = zscore(matrix) * int(spec.setting["factor_direction"])
        diagnostics[spec.factor_id] = {
            **diag, "direction": spec.setting["factor_direction"],
            "warmup_bars": spec.setting["warmup_bars"],
            "source_sha256": hashlib.sha256(member.path.read_bytes()).hexdigest(),
        }
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            matrix.to_parquet(Path(cache_dir) / f"{spec.factor_id}.parquet")
        print(f"factor {spec.factor_id}: {matrix.shape}, valid={diag['valid_count']}", flush=True)
    index = pd.date_range(start, min(pd.Timestamp(end), pd.Timestamp(as_of)), name="date")
    columns = next(iter(values.values())).columns
    opens = provider.get_single_data("open", start=index[0], end=index[-1]).reindex(index=index, columns=columns)
    closes = provider.get_single_data("close", start=index[0], end=index[-1]).reindex(index=index, columns=columns)
    settlements = pd.DataFrame(np.nan, index=index, columns=columns)
    for symbol, day in HISTORICAL_CONTRACT_END_DATES.items():
        day = pd.Timestamp(day)
        if day in index and symbol in columns:
            settlements.loc[day, symbol] = closes.loc[day, symbol]
    events = provider.get_funding(start=index[0], end=index[-1], symbols=columns)
    quality = provider.get_quality(start=index[0], end=index[-1], symbols=columns)
    return ResearchPanel(config, profile, values, standardized, opens, events, quality, settlements, diagnostics)


def build_targets(panel, weights):
    """Daily weights renormalize over each coin's available factors, then scale risk."""
    if list(weights.columns) != panel.names or not weights.index.equals(panel.opens.index):
        raise ValueError("daily factor weights must match panel axes")
    if (not np.isfinite(weights.to_numpy()).all() or (weights.to_numpy() < 0).any()
            or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("weights must be finite, nonnegative and sum to one")
    standardized = {
        name: panel.standardized[name].reindex(panel.opens.index)
        for name in panel.names
    }
    score = weighted_composite_score(standardized, weights)
    unit = replace(panel.profile, gross_exposure=1.0, factor_direction=1)
    member, diagnostics = composite_targets(score, unit, panel.config.min_valid_instruments)
    target, risk = combine_targets({"composite": member}, {"composite": 1.0}, panel.config)
    return target, diagnostics, risk
