"""Block 1's admission rule: what may enter the set, and what a hit is worth.

History
-------
v1 of this module treated ``token_closed`` — "the candidate's semantic token carries
a reject decision and no accept" — as **blocking**, and it closed Block 1 at K = 0.
That was wrong as a rule, even though the archives it read were right. A rejected
*sibling* is evidence about a mechanism, not about a formula: it says someone tried
an idea in that family and it failed. A different construction inside the same
family is exactly the kind of thing a research round exists to distinguish. Using
the token as a veto silently converts "one attempt failed" into "the family is
unreachable", which is a claim the archives do not support.

So in v2 the token and the raw-field correlation are **risk notes**: they are
reported, with the old factor, its trial scope, direction, holding period,
conclusion and source, but they do not decide anything. What still decides:

``name_collision``     a factor script already uses the name. A rename by construction.
``formula_collision``  the formula is already in an archived pool. Normalised, so
                       whitespace cannot smuggle a duplicate through.
``factor_redundancy``  **measured on the complete factors**, not on their inputs, over
                       the comparable PIT sample, at the library's own threshold
                       (``factor_common/research/runner.py`` rejects at ``rho >= .85``).
                       This is the only correlation that may reject, and only after
                       both signals exist as factor values.

A hit on ``token_closed`` records ``eligibility = "label_free_recheck"``: the
candidate may be rebuilt and compared without labels. It does not make anything
return-runnable. ``label_free_recheck`` gates that, and it is computed elsewhere.
"""
from __future__ import annotations

import glob
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import common

FACTOR_DIR = common.ROOT / "factor_analyse" / "factor_mining"
LOG = common.ROOT / "outputs" / "factor_mine_semantic_log.jsonl"
_WS = re.compile(r"\s+")

REJECTS = ("STATISTICAL_REJECT", "OOS_REJECT", "REDUNDANCY_REJECT")
ACCEPTS = ("ACCEPTED", "FAIL_OOS_BOUNDARY_EXPOSED")
"""A token is *live* when it has at least one of these. Its presence is recorded
because it says which family a probe joins; it decides nothing either way."""

REDUNDANCY_RHO = 0.85
"""``factor_common/research/runner.py`` rejects at ``rho >= .85``. Used unchanged so
the dedup speaks the library's own language instead of a threshold invented here."""

INFORMATIONAL = ("token_live", "inputs_unused")
"""Checks that are recorded and never decide anything."""


@dataclass(frozen=True)
class Candidate:
    """One registered probe, with everything the rule needs to judge it."""
    name: str
    formula: str
    mechanism: tuple[str, ...]
    inputs: tuple[str, ...]
    direction: int
    control: str
    rejection: str
    prior_rejection_override: str = ""
    redundancy_pairs: tuple[tuple[str, str], ...] = ()
    """(field, reference) raw-input pairs. Reported as a risk hint, never blocking:
    two inputs being collinear says nothing about whether the factors built from
    them rank the same."""
    neighbour: str = ""
    """The complete reference factor a measured ``factor_redundancy`` is taken against."""

    def as_dict(self) -> dict:
        return {"name": self.name, "formula": self.formula, "mechanism": list(self.mechanism),
                "inputs": list(self.inputs), "direction": self.direction,
                "control": self.control, "rejection": self.rejection,
                "prior_rejection_override": self.prior_rejection_override,
                "redundancy_pairs": [list(p) for p in self.redundancy_pairs],
                "neighbour": self.neighbour}


def _norm(formula: str) -> str:
    return _WS.sub("", str(formula)).lower()


def _source_ref(row: dict):
    ref = row.get("evidence_plan_ref")
    if isinstance(ref, dict):
        return ref.get("path") or ref.get("artifact_hash")
    if isinstance(ref, str):
        return ref
    refs = row.get("evidence_refs")
    return (refs or [None])[0] if isinstance(refs, list) else None


def _history(rows) -> list[dict]:
    """The old factor's trial, kept whole: scope, direction, horizon, verdict, source.

    Every field is read off the archived log row or left ``None``. Nothing here is
    reconstructed from memory of the family — a reader must be able to check each
    line against ``outputs/factor_mine_semantic_log.jsonl``.
    """
    out = []
    for row in rows:
        scope = row.get("conclusion_scope") or {}
        contract = row.get("label_contract")
        variants = scope.get("tested_variants") if isinstance(scope, dict) else None
        out.append({"factor_id": row.get("factor_id"),
                    "decision_class": row.get("decision_class"),
                    "rankic": row.get("rankic"),
                    "trial_scope": contract or (scope.get("sample") if isinstance(scope, dict) else None),
                    "tested_variants": variants,
                    "tested_prediction": scope.get("tested_prediction") if isinstance(scope, dict) else None,
                    "conclusion": row.get("conclusion"),
                    "source": _source_ref(row)})
    return out


class Corpus:
    """The three archives, loaded once."""

    def __init__(self) -> None:
        self.factor_names: dict[str, str] = {}
        for path in sorted(glob.glob(str(FACTOR_DIR / "*.py"))):
            self.factor_names[Path(path).stem] = Path(path).read_text(
                encoding="utf-8", errors="replace")
        self.member_formulas: dict[str, str] = {}
        for path in glob.glob(str(common.ROOT / "Reinforcement_Learning" / "runs"
                                    / "**" / "pool_*.json"), recursive=True):
            try:
                body = json.loads(Path(path).read_text())
            except Exception:
                continue
            for member in body.get("members", []):
                name = member.get("name") or member.get("formula") or ""
                self.member_formulas.setdefault(_norm(member.get("formula") or name), name)
        self.log: list[dict] = []
        if LOG.is_file():
            self.log = [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()]
        self.log_by_token: dict[str, list[dict]] = {}
        for row in self.log:
            token = str(row.get("semantic_key") or "").split("|")[0]
            if token:
                self.log_by_token.setdefault(token, []).append(row)

    def sizes(self) -> dict:
        return {"factors": len(self.factor_names),
                "member_formulas": len(self.member_formulas),
                "log_rows": len(self.log), "log_tokens": len(self.log_by_token)}


_CACHE: Corpus | None = None


def corpus() -> Corpus:
    global _CACHE
    if _CACHE is None:
        _CACHE = Corpus()
    return _CACHE


def audit(candidate: Candidate, archives: Corpus | None = None,
          field_measured: dict | None = None,
          factor_measured: dict | None = None) -> dict:
    """Return the candidate's admission verdict and every check behind it."""
    archives = archives or corpus()
    field_measured = field_measured or {}
    factor_measured = factor_measured or {}
    checks: list[dict] = []

    hit = candidate.name in archives.factor_names
    checks.append({"check": "name_collision", "hit": hit,
                   "detail": "a factor script already uses this name" if hit else ""})

    key = _norm(candidate.formula)
    hit = key in archives.member_formulas
    checks.append({"check": "formula_collision", "hit": hit,
                   "detail": archives.member_formulas.get(key, "") if hit else ""})

    closed, live = [], []
    for token in candidate.mechanism:
        rows = archives.log_by_token.get(token, [])
        accepts = [r for r in rows if r.get("decision_class") in ACCEPTS]
        rejects = [r for r in rows if r.get("decision_class") in REJECTS]
        if accepts:
            live.append({"token": token,
                         "accepted": sorted({str(r.get("factor_id")) for r in accepts})})
        elif rejects:
            closed.append({"token": token, "history": _history(rejects)})
    checks.append({"check": "token_closed", "hit": bool(closed), "detail": closed,
                   "override": candidate.prior_rejection_override or None,
                   "blocking": False,
                   "note": "a rejected sibling is evidence about the mechanism, not a veto "
                           "on a new construction inside it"})
    checks.append({"check": "token_live", "hit": bool(live), "detail": live})

    unused = [f for f in candidate.inputs
              if not any(f in src for src in archives.factor_names.values())]
    checks.append({"check": "inputs_unused", "hit": bool(unused), "detail": unused})

    field_rows = []
    for pair in candidate.redundancy_pairs:
        rho = field_measured.get("|".join(pair))
        field_rows.append({"fields": list(pair), "rho": rho, "threshold": REDUNDANCY_RHO,
                           "over": rho is not None and abs(rho) >= REDUNDANCY_RHO})
    checks.append({"check": "field_redundancy", "hit": any(r["over"] for r in field_rows),
                   "detail": field_rows, "blocking": False,
                   "unmeasured": [r["fields"] for r in field_rows if r["rho"] is None],
                   "note": "input collinearity is a hint; only complete factors may reject"})

    rho = factor_measured.get(candidate.neighbour) if candidate.neighbour else None
    checks.append({"check": "factor_redundancy", "hit": rho is not None and abs(rho) >= REDUNDANCY_RHO,
                   "detail": {"against": candidate.neighbour or None, "rho": rho,
                              "threshold": REDUNDANCY_RHO,
                              "basis": "complete factor values on the comparable PIT sample"},
                   "measured": rho is not None})

    blocking = [c["check"] for c in checks if c["hit"] and c["check"] not in INFORMATIONAL
                and c.get("blocking", True)]
    risks = [c["check"] for c in checks
             if c["hit"] and not c.get("blocking", True)]
    return {"candidate": candidate.as_dict(), "checks": checks, "blocking": blocking,
            "risks": risks,
            "verdict": "reject" if blocking else "admit",
            "eligibility": "blocked" if blocking else "label_free_recheck",
            "reason": ("; ".join(blocking) if blocking
                       else ("admitted with risk notes: " + "; ".join(risks) if risks
                             else "no collision with any archive"))}


def measure_collinearity(pairs, *, start: str, end: str, provider=None) -> dict:
    """Cross-sectional rank correlation per day, averaged, for each (field, reference).

    No label is touched: this compares two inputs to each other. Days with fewer than
    ten overlapping instruments are skipped, so a thin early panel cannot masquerade
    as high collinearity. This measures *raw inputs* only; a hard reject needs
    :func:`measure_factor_collinearity` on the built factor values.
    """
    import numpy as np
    import pandas as pd

    if provider is None:
        from factor_common.data_provider import DataProvider
        provider = DataProvider(common.DATA)
    out = {}
    for field, reference in pairs:
        key = f"{field}|{reference}"
        if key in out:
            continue
        a = provider.get_single_data(field, start=start, end=end)
        b = provider.get_single_data(reference, start=start, end=end)
        index = a.index.intersection(b.index)
        A = np.log(a.loc[index].where(a.loc[index] > 0))
        B = np.log(b.loc[index].where(b.loc[index] > 0))
        values = []
        for t in index:
            x, y = A.loc[t], B.loc[t]
            mask = x.notna() & y.notna()
            if int(mask.sum()) >= 10:
                values.append(x[mask].corr(y[mask], method="spearman"))
        series = pd.Series(values).dropna()
        out[key] = float(series.mean()) if len(series) else None
    return out


def measure_factor_collinearity(left, right, *, start: str, end: str) -> dict:
    """Daily cross-sectional Spearman between two **built factor panels**.

    Daily correlation then mean over days, the library's own dedup convention
    (``reference/factor-mine/references/correlation-gate.md``): a pooled Pearson on
    the flattened panel would be polluted by universe composition. Only days with
    at least ten names valid on both sides are counted, so coverage differences
    cannot manufacture either high or low correlation.
    """
    import pandas as pd

    index = left.index[(left.index >= pd.Timestamp(start)) & (left.index <= pd.Timestamp(end))]
    index = index.intersection(right.index)
    values, names, common_counts = [], [], []
    for t in index:
        x, y = left.loc[t], right.loc[t]
        mask = x.notna() & y.notna()
        names.append(int(mask.sum()))
        if int(mask.sum()) >= 10:
            values.append(x[mask].corr(y[mask], method="spearman"))
    series = pd.Series(values).dropna()
    return {"rho": float(series.mean()) if len(series) else None,
            "days": int(len(series)),
            "median_common_names": float(pd.Series(names).median()) if names else None,
            "start": start, "end": end}


# ---------------------------------------------------------------------------
# The probes Block 1's rule was run against.
# ---------------------------------------------------------------------------

PROBED: tuple[Candidate, ...] = (
    Candidate(
        name="rv_semivariance_asymmetry_amplitude_gated",
        formula="downside_share_5m_daily 20d mean, gated on cross-sectional range_fraction top half",
        mechanism=("tail_asymmetry",),
        inputs=("downside_share_5m_daily",),
        direction=-1,
        control="unconditional downside share; rv level alone",
        rejection="RankIC opposite the registered -1, or |t| < 2",
        neighbour="downside_share_persistence_factor",
    ),
    Candidate(
        name="jump_variation_share_premium",
        formula="jump_variation_share_5m_daily_v5 20d mean",
        mechanism=("jump_intensity", "tail_asymmetry"),
        inputs=("jump_variation_share_5m_daily_v5",),
        direction=1,
        control="bipower variation alone (continuous variance)",
        rejection="RankIC indistinguishable from 0",
    ),
    Candidate(
        name="bipower_continuous_variance_premium",
        formula="bipower_variation_5m_daily_v5 20d mean",
        mechanism=("idio_vol",),
        inputs=("bipower_variation_5m_daily_v5",),
        direction=-1,
        control="realized_vol_5m_daily alone",
        rejection="no incremental RankIC over realized vol",
        redundancy_pairs=(("bipower_variation_5m_daily_v5", "realized_vol_5m_daily"),),
    ),
    Candidate(
        name="realized_quarticity_reliability_gate",
        formula="realized_quarticity_5m_daily_v5 cross-sectional rank",
        mechanism=("idio_vol",),
        inputs=("realized_quarticity_5m_daily_v5",),
        direction=1,
        control="rv level",
        rejection="non-directional by construction; cannot clear +2 bp/day",
        redundancy_pairs=(("realized_quarticity_5m_daily_v5", "realized_vol_5m_daily"),),
    ),
    Candidate(
        name="path_efficiency_5m_level",
        formula="path_efficiency_5m_daily 20d mean",
        mechanism=("flow_path_efficiency", "path_noisy"),
        inputs=("path_efficiency_5m_daily",),
        direction=1,
        control="realized vol alone",
        rejection="RankIC indistinguishable from 0",
    ),
    Candidate(
        name="lag_flow_return_corr_lead",
        formula="lag_flow_return_corr_5m_daily 20d mean",
        mechanism=("intraday_structure",),
        inputs=("lag_flow_return_corr_5m_daily",),
        direction=1,
        control="contemporaneous flow-return corr",
        rejection="RankIC indistinguishable from 0",
    ),
    Candidate(
        name="intraday_event_pressure_response",
        formula="event_pressure_5m_daily_v4 / event_response_5m_daily_v4 20d mean",
        mechanism=("intraday_structure", "taker_imbalance"),
        inputs=("event_pressure_5m_daily_v4", "event_response_5m_daily_v4"),
        direction=1,
        control="taker share alone",
        rejection="RankIC indistinguishable from 0",
    ),
    Candidate(
        name="funding_carry_level",
        formula="-1 * funding 3d mean",
        mechanism=("funding_extreme",),
        inputs=("funding",),
        direction=-1,
        control="funding change vs funding level",
        rejection="RankIC indistinguishable from 0",
    ),
)


def audit_all(candidates=PROBED, archives: Corpus | None = None,
              field_measured: dict | None = None,
              factor_measured: dict | None = None) -> dict:
    archives = archives or corpus()
    rows = [audit(c, archives, field_measured, factor_measured) for c in candidates]
    admitted = [r for r in rows if r["verdict"] == "admit"]
    return {"corpus": archives.sizes(), "probed": rows,
            "admitted": [r["candidate"]["name"] for r in admitted],
            "blocked": [r["candidate"]["name"] for r in rows if r["verdict"] != "admit"],
            "K": len(admitted),
            "measured_fields": dict(field_measured or {}),
            "measured_factors": dict(factor_measured or {}),
            "redundancy_rho_threshold": REDUNDANCY_RHO}


def decision_block1(audit_result: dict, *, label_free: dict | None = None) -> dict:
    """Turn the audit into the decision the registration asks for.

    ``label_free`` maps a candidate name to its label-free recheck result. Without
    it nothing is return-runnable: admission buys a rebuild, not a label read.
    """
    k = audit_result["K"]
    reasons: dict[str, int] = {}
    risks: dict[str, int] = {}
    for row in audit_result["probed"]:
        for name in row["blocking"]:
            reasons[name] = reasons.get(name, 0) + 1
        for name in row["risks"]:
            risks[name] = risks.get(name, 0) + 1
    label_free = label_free or {}
    runnable = [name for name in audit_result["admitted"]
                if (label_free.get(name) or {}).get("passed") is True]
    return {
        "block": "Block 1 v2 — token_closed demoted to a risk note",
        "rule": ("K <= 4 after archive dedup; a renamed variant may not enter. Only a "
                 "name or formula collision, or a measured complete-factor redundancy "
                 "at rho >= 0.85, may reject."),
        "probed": len(audit_result["probed"]),
        "admitted": audit_result["admitted"],
        "K": k,
        "blocking_reasons": reasons,
        "risk_reasons": risks,
        "label_free_recheck": audit_result["admitted"],
        "returns_runnable": runnable,
        "S1": "not evaluable" if not runnable else "pending the four-fold run",
        "S3": "not evaluable" if not runnable else "pending the four-fold run",
        "verdict": (f"K = {k}: admitted to the label-free recheck, {len(runnable)} cleared "
                    f"for a return read" if k else "K = 0: nothing survives the archives"),
        "supersedes": {
            "record": "runs/dfq_v5_2026-12-10/block1_decision.json",
            "previous_K": 0,
            "note": ("K = 0 was produced under v1 of this rule, which treated a rejected "
                     "sibling in the same semantic token as a veto. That record stands as "
                     "history and is not rewritten; this round supersedes its interpretation.")},
        "labels_read": 0,
    }
