"""Accept/reject gate for a DFQ candidate under the marginal-IC protocol.

Two callers exist and they must not be confused:

``gate_candidate`` — the archived five-condition gate of
``research/dfq_mining_2026/PLAN.md`` §4 over a *single* evaluation window:

1. the 10-day block-bootstrap 95% interval of the marginal IC excludes 0;
2. the same interval for the residual IC excludes 0;
3. ``redundancy < 0.70``;
4. ``coverage >= 0.95``;
5. ``quarter_stability >= 3`` of 4 quarters.

``selection_gate`` — the corrected H1 selector of
``research/dfq_mining_2026_r2/PLAN.md`` §4. A half-year window cannot carry the
four-quarter condition, and computing it on the full year would let the
selection step see the confirmation half. Selection therefore runs rules 1–4
only; ``quarter_stability`` is still *reported* (as a descriptive column) but is
never part of the verdict.

``layered_gate`` — kept for historical replay. It now evaluates the selection
half with :func:`selection_gate`, so it no longer injects the full-window
quarter count into ``select.checks`` (that override biased H1 towards
candidates that happened to alternate sign across the whole year).

Neither gate looks at pool IC, single-factor IC or any in-sample ranking: those
are the old criterion this toolkit replaces.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .inference import interval
from . import marginal as M

REDUNDANCY_MAX = 0.70
COVERAGE_MIN = 0.95
QUARTER_MIN = 3

#: Rules that may enter a verdict. ``quarters`` is deliberately absent: it is
#: a four-quarter statistic and cannot be evaluated on a half-year window.
SELECT_RULES = ("marginal_ci", "residual_ci", "redundancy", "coverage")
ALL_RULES = SELECT_RULES + ("quarters",)


def _ci_excludes_zero(series: pd.Series) -> tuple[float, float, bool]:
    low, high = interval(series.dropna())
    ok = bool(np.isfinite(low) and np.isfinite(high) and (low > 0 or high < 0))
    return float(low), float(high), ok


@dataclass
class GateResult:
    name: str
    marginal: float
    marginal_low: float
    marginal_high: float
    residual: float
    residual_low: float
    residual_high: float
    redundancy: float
    coverage: float
    quarters: int
    checks: dict = field(default_factory=dict)
    verdict: str = "REJECT"

    @property
    def accepted(self) -> bool:
        return self.verdict == "ACCEPT"

    def row(self) -> dict:
        return {
            "candidate": self.name,
            "marginal_ic": self.marginal,
            "marginal_ci_low": self.marginal_low,
            "marginal_ci_high": self.marginal_high,
            "residual_ic": self.residual,
            "residual_ci_low": self.residual_low,
            "residual_ci_high": self.residual_high,
            "redundancy": self.redundancy,
            "coverage": self.coverage,
            "quarters_same_sign": self.quarters,
            **{f"pass_{key}": value for key, value in self.checks.items()},
            "verdict": self.verdict,
        }


def _score(name: str, f: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
           base_signals: dict, members: list, eligible, rules: tuple) -> GateResult:
    """All five statistics on one window; the verdict only uses ``rules``."""
    marginal_series = M.marginal_series(f, base, labels, eligible=eligible)
    residual_series = M.residual_series(f, base_signals, labels, eligible=eligible)
    m_low, m_high, m_ok = _ci_excludes_zero(marginal_series)
    r_low, r_high, r_ok = _ci_excludes_zero(residual_series)
    redundancy = M.redundancy(f, members, eligible=eligible)
    covered = M.coverage(f, eligible)
    quarters = M.quarter_stability(marginal_series)
    checks = {
        "marginal_ci": m_ok,
        "residual_ci": r_ok,
        "redundancy": bool(redundancy < REDUNDANCY_MAX),
        "coverage": bool(covered >= COVERAGE_MIN),
        "quarters": bool(quarters >= QUARTER_MIN),
    }
    verdict = "ACCEPT" if all(checks[rule] for rule in rules) else "REJECT"
    return GateResult(
        name=name,
        marginal=float(marginal_series.mean()),
        marginal_low=m_low, marginal_high=m_high,
        residual=float(residual_series.mean()),
        residual_low=r_low, residual_high=r_high,
        redundancy=redundancy, coverage=covered, quarters=quarters,
        checks=checks, verdict=verdict,
    )


def gate_candidate(name: str, f: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
                   base_signals: dict, members: list, eligible) -> GateResult:
    """Archived five-condition gate over one window (see module docstring)."""
    return _score(name, f, base, labels, base_signals, members, eligible, ALL_RULES)


def selection_gate(name: str, f: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
                   base_signals: dict, members: list, eligible) -> GateResult:
    """H1 selector: rules 1–4 only, quarter stability reported but not binding.

    ``f`` must already be the *directed* panel (``sign(w_train) * formula``) and
    every frame must be restricted to dates whose label matured inside H1.
    """
    return _score(name, f, base, labels, base_signals, members, eligible, SELECT_RULES)


@dataclass
class LayeredResult:
    """Full-window metrics plus the three-layer disposition of one candidate.

    ``full`` describes the whole evaluation window (the table the reader sees);
    ``select`` is the gate that decides ACCEPT/REJECT; ``confirm`` must
    independently reproduce the marginal and residual increment with the same
    sign. ``verdict`` is ACCEPT only when both hold.
    """

    name: str
    full: GateResult
    select: GateResult
    confirm: GateResult
    same_sign: bool
    verdict: str
    rejected_because: str

    def row(self) -> dict:
        row = self.full.row()
        row.update({
            "marginal_select": self.select.marginal,
            "select_ci_low": self.select.marginal_low,
            "select_ci_high": self.select.marginal_high,
            "select_residual_ic": self.select.residual,
            "select_residual_ci_low": self.select.residual_low,
            "select_residual_ci_high": self.select.residual_high,
            "select_redundancy": self.select.redundancy,
            "select_coverage": self.select.coverage,
            "gate_verdict_select": self.select.verdict,
            **{f"select_pass_{key}": value for key, value in self.select.checks.items()},
            "marginal_confirm": self.confirm.marginal,
            "confirm_ci_low": self.confirm.marginal_low,
            "confirm_ci_high": self.confirm.marginal_high,
            "confirm_residual_ic": self.confirm.residual,
            "confirm_residual_ci_low": self.confirm.residual_low,
            "confirm_residual_ci_high": self.confirm.residual_high,
            "sign_consistent": self.same_sign,
            "confirmed": bool(self.same_sign and self.confirm.checks["marginal_ci"]
                              and self.confirm.checks["residual_ci"]),
            "final_verdict": self.verdict,
            "rejected_because": self.rejected_because,
        })
        return row


def _reason(result: GateResult, checks: dict) -> str:
    failed = [name for name, passed in checks.items() if not passed]
    return "passed" if not failed else "failed:" + ",".join(failed)


def layered_gate(name: str, panel: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
                 base_signals: dict, members: list, eligible,
                 select_dates: pd.DatetimeIndex, confirm_dates: pd.DatetimeIndex) -> LayeredResult:
    """Two-window gate: select on ``select_dates``, verify on ``confirm_dates``.

    The selection verdict comes from :func:`selection_gate`, i.e. rules 1–4 on
    the selection window only. ``full`` is reported for the reader and is
    computed *after* the decision; it never feeds back into it (a previous
    version copied ``full.quarters`` into ``select.checks["quarters"]``, which
    let the selection half see the confirmation half's sign structure).
    """
    chosen = panel.loc[select_dates]
    select = selection_gate(name, chosen, base.loc[select_dates], labels.loc[select_dates],
                            {k: v.loc[select_dates] for k, v in base_signals.items()},
                            [m.loc[select_dates] for m in members], eligible.loc[select_dates])

    later = panel.loc[confirm_dates]
    confirm = gate_candidate(name, later, base.loc[confirm_dates], labels.loc[confirm_dates],
                             {k: v.loc[confirm_dates] for k, v in base_signals.items()},
                             [m.loc[confirm_dates] for m in members],
                             eligible.loc[confirm_dates])
    full = gate_candidate(name, panel, base, labels, base_signals, members, eligible)

    same_sign = bool(np.isfinite(select.marginal) and np.isfinite(confirm.marginal)
                     and np.sign(select.marginal) == np.sign(confirm.marginal))
    confirmed = bool(same_sign and confirm.checks["marginal_ci"] and confirm.checks["residual_ci"])
    verdict = "ACCEPT" if (select.verdict == "ACCEPT" and confirmed) else "REJECT"
    if select.verdict == "ACCEPT" and not confirmed:
        reason = "confirmation_failed" if same_sign else "sign_flip"
    else:
        reason = _reason(select, select.checks)
    return LayeredResult(name=name, full=full, select=select, confirm=confirm,
                         same_sign=same_sign, verdict=verdict, rejected_because=reason)
