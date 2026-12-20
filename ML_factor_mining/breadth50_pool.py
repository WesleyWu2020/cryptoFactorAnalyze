"""Frozen 50-factor research pool: seven production factors plus 43 additions.

The 43 additions are frozen from
``reports/portfolio/ml_50_factor_research_plan_v1/final_pool.csv``.  The plan's
markdown table differs on nine entries; the reconciliation is recorded here and
written to ``pool_diff.csv`` at run time.  Membership is never re-selected from
realised returns, and the direction is applied exactly once downstream.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FACTOR_ROOT = ROOT / "factor_analyse"
POOL_CSV = ROOT / "reports/portfolio/ml_50_factor_research_plan_v1/final_pool.csv"
PLAN_MD = ROOT / "reports/portfolio/ml_50_factor_research_plan_v1.md"

#: The seven production factors, in the order used by the frozen panel.
BASELINE = (
    ("GP_0006a47b612eaf9b", "factor_mining/GP_Factor/GP_0006a47b612eaf9b.py"),
    ("GP_064185107a8f267e", "factor_mining/GP_Factor/GP_064185107a8f267e.py"),
    ("GP_3eaff470cdb222f5", "factor_mining/GP_Factor/GP_3eaff470cdb222f5.py"),
    ("GP_77282e814dac81a8", "factor_mining/GP_Factor/GP_77282e814dac81a8.py"),
    ("GP_a37c60cf4492e9f1", "factor_mining/GP_Factor/GP_a37c60cf4492e9f1.py"),
    ("GP_ed2c09f43439ff39", "factor_mining/GP_Factor/GP_ed2c09f43439ff39.py"),
    ("Retail_Friction_Illiquidity_Factor", "factor_mining/Retail_Friction_Illiquidity_Factor.py"),
)

BASELINE_DIRECTION = {
    "GP_0006a47b612eaf9b": -1,
    "GP_064185107a8f267e": -1,
    "GP_3eaff470cdb222f5": 1,
    "GP_77282e814dac81a8": -1,
    "GP_a37c60cf4492e9f1": -1,
    "GP_ed2c09f43439ff39": 1,
    "Retail_Friction_Illiquidity_Factor": -1,
}

#: Signal family for each addition, aligned with the plan's quota table.
FAMILY = {
    "GP_d3bb94b552df08af": "GP",
    "GP_b758abf817d2518b": "GP",
    "GP_7008d7895cac50bb": "GP",
    "GP_213d40636430a461": "GP",
    "GP_212688dd69968a80": "GP",
    "GP_31a1016a6d0a74b7": "GP",
    "GP_c9bc24bbcfb2f0da": "GP",
    "GP_88ac71f3d45fb099": "GP",
    "Alpha33_Factor": "Alpha101",
    "Alpha21_Factor": "Alpha101",
    "Alpha37_Factor": "Alpha101",
    "Alpha23_Factor": "Alpha101",
    "Alpha34_Factor": "Alpha101",
    "Alpha46_Factor": "Alpha101",
    "Alpha44_Factor": "Alpha101",
    "Alpha32_Factor": "Alpha101",
    "Alpha17_Factor": "Alpha101",
    "TBQ_Acc_Factor": "订单流",
    "crypto_alpha_taker_buy_ratio_persist10": "订单流",
    "Rolling_Corr_BuyQuote_Factor": "订单流",
    "Smart_Money_Accum_Divergence_Factor": "订单流",
    "Momentum_TakerBuyQuote_Extreme": "订单流",
    "crypto_alpha_vmacd_volume": "波动率",
    "crypto_alpha_volume_sorted_volatility_efficiency_ratio": "波动率",
    "crypto_alpha_volume_surge_trend_decay_h10": "波动率",
    "crypto_alpha_price_volume_convergence_factor": "波动率",
    "crypto_alpha_vol_squeeze_position_20_120": "波动率",
    "crypto_alpha_amplitude_sorted_momentum_ratio": "动量",
    "Momentum_Volume_Extreme": "动量",
    "crypto_alpha_ad_volume_momentum": "动量",
    "crypto_alpha_klinger_volume_oscillator": "动量",
    "crypto_alpha_vroc_dollar_volume": "动量",
    "crypto_alpha_large_move_liqbucket_rev_20d": "流动性",
    "crypto_alpha_ppo_8_0_20260625_dollar_volume_rank": "流动性",
    "Fragility_Premium_Composite_Factor": "行为",
    "Retail_FOMO_Ratio_Factor": "行为",
    "crypto_alpha_cgo_volume_ratio_turnover_conservative": "行为",
    "crypto_alpha_bybit_heat_premium_20_120": "资金费",
    "crypto_alpha_ticket_shift_premium_20_120_rev": "资金费",
    "crypto_alpha_breakout_funding_dv_confirm_20d": "资金费",
    "crypto_alpha_pv_corr_regimesplit_10d": "量价",
    "crypto_alpha_pv_diverge_exhaustion_10d": "量价",
    "crypto_alpha_volume_short_mean_anomaly": "量价",
}

#: Deliberate high-correlation probes retained so H2 (mere re-expression of the
#: seven baseline factors) stays testable rather than assumed away.
REDUNDANCY_PROBES = frozenset({"GP_c9bc24bbcfb2f0da", "Fragility_Premium_Composite_Factor"})


@dataclass(frozen=True)
class PoolMember:
    ordinal: int
    factor_id: str
    relative_path: str
    direction: int
    family: str
    in67: int
    in19: int
    is_baseline: bool
    declared_inputs: str
    cache_start: str | None
    cache_end: str | None

    @property
    def path(self) -> Path:
        return (FACTOR_ROOT / self.relative_path).resolve()

    def source_sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


def _plan_table_names() -> tuple[list[str], list[str]]:
    """Read the numbered pool table from the plan markdown (1-50)."""
    import re

    if not PLAN_MD.is_file():
        return [], []
    numbers = []
    for line in PLAN_MD.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\|\s*(\d+)\s*\|\s*([A-Za-z0-9_]+)\s*\|", line)
        if match:
            numbers.append((int(match.group(1)), match.group(2)))
    numbers.sort()
    return [name for _, name in numbers[:7]], [name for ordinal, name in numbers if ordinal >= 8]


def load_pool() -> list[PoolMember]:
    """Return the frozen 50 members in plan order: 7 baseline then 43 additions."""
    frame = pd.read_csv(POOL_CSV)
    required = {"n", "factor", "path", "dir", "in67", "in19"}
    if not required.issubset(frame.columns):
        raise ValueError(f"final_pool.csv is missing columns: {sorted(required - set(frame.columns))}")
    members: list[PoolMember] = []
    for _, row in frame.iterrows():
        factor_id = str(row["factor"])
        members.append(
            PoolMember(
                ordinal=int(row["n"]) + 7,
                factor_id=factor_id,
                relative_path=str(row["path"]),
                direction=int(row["dir"]),
                family=FAMILY.get(factor_id, "未分类"),
                in67=int(row["in67"]),
                in19=int(row["in19"]),
                is_baseline=factor_id in BASELINE_DIRECTION,
                declared_inputs=str(row.get("inputs", "")),
                cache_start=str(row["start"]) if pd.notna(row.get("start")) else None,
                cache_end=str(row["end"]) if pd.notna(row.get("end")) else None,
            )
        )
    baseline = [
        PoolMember(ordinal=index + 1, factor_id=name, relative_path=path,
                   direction=BASELINE_DIRECTION[name],
                   family="GP" if name.startswith("GP_") else "流动性",
                   in67=1, in19=0, is_baseline=True, declared_inputs="",
                   cache_start=None, cache_end=None)
        for index, (name, path) in enumerate(BASELINE)
    ]
    pool = baseline + members
    identifiers = [member.factor_id for member in pool]
    if len(identifiers) != len(set(identifiers)):
        duplicates = sorted({name for name in identifiers if identifiers.count(name) > 1})
        raise ValueError(f"pool contains duplicate factor ids: {duplicates}")
    if len(pool) != 50:
        raise ValueError(f"pool must contain exactly 50 factors, found {len(pool)}")
    missing = [member.relative_path for member in pool if not member.path.is_file()]
    if missing:
        raise ValueError(f"pool sources are missing: {missing}")
    return pool


def reconcile() -> dict[str, list[dict[str, str]]]:
    """Record the nine plan-table / CSV disagreements with a concrete reason."""
    _, plan_additions = _plan_table_names()
    csv_additions = [str(name) for name in pd.read_csv(POOL_CSV)["factor"]]
    plan_only = [name for name in plan_additions if name not in csv_additions]
    csv_only = [name for name in csv_additions if name not in plan_additions]
    reasons = {
        "Alpha19_Factor": "正文保留，CSV 以 TBQ_Acc_Factor 替代；CSV 为准，正文列入差异记录",
        "Volume_TakerBuyBase_Extreme": "正文保留，CSV 未收录；CSV 为准",
        "crypto_alpha_002": "正文保留，CSV 未收录；alpha191 同族由其它条目代表",
        "crypto_alpha_006": "正文保留，CSV 未收录",
        "crypto_alpha_008": "正文保留，CSV 未收录",
        "crypto_alpha_acceleration_short_reversal": "正文保留，CSV 未收录",
        "crypto_alpha_acd_accumulation_distribution": "正文保留，CSV 以 crypto_alpha_ad_volume_momentum 替代",
        "crypto_alpha_ticket_shift_premium_20_120": "原版；CSV 收录的是反向版 _rev，方向由 dir 字段单独给出",
        "crypto_alpha_volume_surge_trend_decay_h10_fullvote": "全文表决版；CSV 收录的是基础版 _h10",
        "TBQ_Acc_Factor": "CSV 独有，替代正文 Alpha19_Factor；源码与缓存均存在",
        "crypto_alpha_ad_volume_momentum": "CSV 独有，替代正文 A/D 累积版",
        "crypto_alpha_breakout_funding_dv_confirm_20d": "CSV 独有；使用 funding 原始字段，起始日 2024-01-06",
        "crypto_alpha_klinger_volume_oscillator": "CSV 独有",
        "crypto_alpha_price_volume_convergence_factor": "CSV 独有",
        "crypto_alpha_taker_buy_ratio_persist10": "CSV 独有",
        "crypto_alpha_ticket_shift_premium_20_120_rev": "反向版；与正文原版同源不同方向",
        "crypto_alpha_volume_surge_trend_decay_h10": "基础版；与正文全表决版同源",
        "crypto_alpha_vroc_dollar_volume": "CSV 独有",
    }
    rows = [{"side": "plan_only", "factor": name, "reason": reasons.get(name, "未记录")} for name in plan_only]
    rows += [{"side": "csv_only", "factor": name, "reason": reasons.get(name, "未记录")} for name in csv_only]
    return {"plan_only": [row for row in rows if row["side"] == "plan_only"],
            "csv_only": [row for row in rows if row["side"] == "csv_only"],
            "shared": [name for name in csv_additions if name in plan_additions]}


def manifest() -> pd.DataFrame:
    """Per-member provenance table written to ``MANIFEST.csv``."""
    rows = []
    for member in load_pool():
        rows.append({
            "ordinal": member.ordinal,
            "factor_id": member.factor_id,
            "source_path": str(member.path),
            "relative_path": member.relative_path,
            "source_sha256": member.source_sha256(),
            "direction": member.direction,
            "family": member.family,
            "is_baseline": int(member.is_baseline),
            "in67": member.in67,
            "in19": member.in19,
            "declared_inputs": member.declared_inputs,
            "cache_start": member.cache_start,
            "cache_end": member.cache_end,
            "redundancy_probe": int(member.factor_id in REDUNDANCY_PROBES),
        })
    return pd.DataFrame(rows).sort_values("ordinal").reset_index(drop=True)


__all__ = [
    "BASELINE",
    "BASELINE_DIRECTION",
    "FAMILY",
    "REDUNDANCY_PROBES",
    "PoolMember",
    "load_pool",
    "manifest",
    "reconcile",
]
