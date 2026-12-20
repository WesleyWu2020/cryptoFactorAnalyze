"""A/B/C/D plus risk-matched benchmark accounts for one candidate.

A: frozen base; B: standalone signed candidate; C: point-in-time residual;
D: fixed-risk target blend; E: base scaled to D's training volatility. The
scale is frozen on training ledgers before any outer-period account is opened.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_robustness import alpha
from Reinforcement_Learning.pool import normalize

ACCOUNT_NAMES = ("A_base", "B_independent", "C_residual", "D_combined", "E_risk_matched_base")


def point_in_time_residual(candidate, anchors, eligible):
    """Cross-sectional daily fit only; no full-sample residual coefficients."""
    return alpha.residual(candidate, anchors, eligible)


def targets(account, base, candidate, anchors, eligible, *, direction=1, risk_share=.1):
    if direction not in (-1, 1):
        raise ValueError("candidate direction must be frozen to -1 or 1")
    if not 0 < risk_share <= .30:
        raise ValueError("risk_share must be in (0, .30]")
    signed = candidate * direction
    z = normalize(signed.to_numpy(), eligible.to_numpy(), fill=False)
    independent = pd.DataFrame(z, index=candidate.index, columns=candidate.columns)
    residual, quality = point_in_time_residual(signed, anchors, eligible)
    combined = alpha.blend(account, base, residual, risk_share)
    result = {"A_base": account.targets(base), "B_independent": account.targets(independent),
              "C_residual": account.targets(residual), "D_combined": combined}
    return result, {"independent": independent, "residual": residual,
                    "residual_quality": quality, "risk_share": risk_share}


def risk_match_scale(base_net, combined_net, *, lookback=60, minimum=40):
    """Scale A to D's trailing training volatility, capped to base gross risk."""
    pair = pd.concat([pd.Series(base_net, name="base"), pd.Series(combined_net, name="combined")], axis=1)
    pair = pair.dropna().tail(lookback)
    if len(pair) < minimum:
        return 0., {"status": "insufficient", "days": len(pair), "coefficient": 0.}
    base_sd, combined_sd = pair.std(ddof=1)
    if not np.isfinite(base_sd + combined_sd) or base_sd <= 0 or combined_sd <= 0:
        return 0., {"status": "zero_or_invalid_volatility", "days": len(pair), "coefficient": 0.}
    coefficient = float(min(1., combined_sd / base_sd))
    return coefficient, {"status": "ok", "days": len(pair), "base_sd_bp": float(base_sd),
                         "combined_sd_bp": float(combined_sd), "coefficient": coefficient,
                         "fit_end": str(pair.index[-1])}


def add_risk_matched(target, base_net, combined_net):
    coefficient, diagnostics = risk_match_scale(base_net, combined_net)
    target["E_risk_matched_base"] = coefficient * target["A_base"]
    return target, diagnostics


def run(account, target):
    books = {name: account.run(weights) for name, weights in target.items()}
    if tuple(books) != ACCOUNT_NAMES:
        raise RuntimeError("incomplete five-account plan")
    return books


def _sign(evidence):
    """Use a paired interval when available; otherwise demand a nonzero mean."""
    if evidence is None:
        return "unknown"
    mean = evidence.get("mean")
    low, high = evidence.get("low"), evidence.get("high")
    if mean is None or not np.isfinite(mean):
        return "unknown"
    if low is not None and high is not None and low <= 0 <= high:
        return "unknown"
    return "positive" if mean > 0 else "negative" if mean < 0 else "unknown"


def classify(independent, residual, combined):
    """Classify economic roles without treating noisy zero-crossings as signs."""
    b, c, d = map(_sign, (independent, residual, combined))
    if "unknown" in (b, c, d):
        return "pending"
    if (b, c, d) == ("positive", "positive", "positive"):
        return "promote"
    if (b, c, d) == ("positive", "positive", "negative"):
        return "keep_factor_check_construction"
    if b == "positive" and c == "negative" and d == "negative":
        return "check_duplicate"
    if b == "negative" and c == "positive" and d == "positive":
        return "check_complement_or_hedge"
    if (b, c, d) == ("negative", "negative", "negative"):
        return "reject"
    return "pending"
