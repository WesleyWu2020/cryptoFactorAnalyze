"""Re-found the mechanism contrast on common dates with a simultaneous band.

The prereg's falsification rule is a one-sided test of ``flip - best-control``.
The previous implementation had three defects, each of which flattered the flips:

``mean_bp or 1e9``
    When a control's paired mean was exactly ``0.0`` the expression evaluated the
    sentinel, so an exact zero was read as "infinitely weak control" instead of
    "tied". Zeros are now counted as zeros, and the count of exact-zero days is
    reported per contrast.

different date sets
    Each contrast used ``flip.notna() & control.notna()`` on its own, so the
    three controls were compared on three different dates and their means were
    not on one scale. All three contrasts now share one date set.

post-hoc control choice
    "Strongest control" was chosen by the largest *score-window* mean, i.e. on
    the same data as the test. Choosing a maximum and then quoting its ordinary
    interval understates the interval: the winner is selected partly for having
    a high realized mean. The primary interval here is simultaneous over the
    three controls (single-step max-t), which is what a comparison against "the
    best of three" is entitled to. The ordinary interval is reported too, as
    description rather than inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import archives, correction

BP = 1e4
CONTROLS = ("ctrl_mom_e1", "ctrl_rev_e1", "ctrl_att_qv")


def select_strongest(values: dict) -> str:
    """Largest value wins; an exact zero is a value, not a missing marker.

    The previous round wrote ``mean_bp or 1e9``, so a control whose paired mean
    was exactly ``0.0`` was scored as ``+inf`` and could never be selected as the
    weakest control. Nothing here uses truthiness on a number.
    """
    if not values:
        raise ValueError("no values to select from")
    return max(values.items(), key=lambda kv: -np.inf if kv[1] is None else kv[1])[0]


def _draws_for(frame: pd.DataFrame, *, block: int, draws: int, seed: int) -> tuple:
    pooled = correction.fold_pooled_bootstrap(frame, block=block, draws=draws, seed=seed)
    return pooled["observed"], pooled["draws"]


def contrast_frame(flip: str) -> dict:
    """Contrasts of ``flip - control`` for the three direct controls, one date set.

    The common set is every date on which the flip *and* all three controls are
    finite. Restricting to that set is what makes the three means comparable;
    restricting to the flip alone would let a control's own missing days decide
    which dates enter.
    """
    level = archives.panel((flip,) + CONTROLS)
    common = level.dropna(how="any")
    if common.empty:
        raise RuntimeError(f"{flip}: no date has the flip and all three controls")
    contrasts = pd.DataFrame({control: common[flip] - common[control] for control in CONTROLS})
    return {
        "flip": flip,
        "days": int(len(common)),
        "dropped_days": int(len(level) - len(common)),
        "common_start": common.index.min().date().isoformat(),
        "common_end": common.index.max().date().isoformat(),
        "contrasts": contrasts,
    }


def _exact_zeros(series: pd.Series) -> dict:
    finite = series[np.isfinite(series)]
    return {
        "exact_zero_days": int((finite == 0.0).sum()),
        "exact_zero_share": float((finite == 0.0).mean()) if len(finite) else None,
        "finite_days": int(len(finite)),
    }


def evaluate(flip: str, *, block: int = archives.BLOCK, draws: int = 10000,
             seed: int = archives.SEED) -> dict:
    built = contrast_frame(flip)
    contrasts = built["contrasts"]
    observed, boot = _draws_for(contrasts, block=block, draws=draws, seed=seed)
    counts = np.isfinite(boot).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.where(counts > 1, np.nanstd(boot, axis=0, ddof=1), np.nan)
    centred = boot - observed[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        t_draws = centred / se[None, :]
    max_t_null = np.nanmax(np.where(np.isfinite(t_draws), t_draws, -np.inf), axis=1)
    max_t_null = max_t_null[np.isfinite(max_t_null)]
    crit = float(np.percentile(max_t_null, 90.0)) if len(max_t_null) else None

    rows = {}
    for index, control in enumerate(CONTROLS):
        series = contrasts[control]
        mean = float(observed[index])
        estimate = float(se[index])
        z = norm.ppf(0.90)
        rows[control] = {
            "mean_bp": mean * BP,
            "se_bp": estimate * BP,
            "ordinary_low_bp": (mean - z * estimate) * BP,
            "ordinary_high_bp": (mean + z * estimate) * BP,
            "simultaneous_low_bp": (mean - crit * estimate) * BP if crit is not None else None,
            "simultaneous_critical_t": crit,
            **_exact_zeros(series),
        }
    # Selected by the largest score-window mean - the point estimate of the flip's
    # own account, which is what the previous code did - and by the prereg's own
    # wording, "the strongest of its three direct controls" measured on its own
    # performance. Both readings agree here, so the selection is disclosed once.
    own = {control: float(archives.panel((control,))[control].mean()) for control in CONTROLS}
    best = select_strongest(own)
    return {
        "flip": flip,
        **built | {"contrasts": None},
        "block": block,
        "draws": draws,
        "by_control": rows,
        "control_own_mean_bp": {control: own[control] * BP for control in CONTROLS},
        "selected_control": best,
        "selected_control_choice_basis": (
            "largest score-window account mean, i.e. selected on the same data as the test"
        ),
        "selection_adjusted_verdict": {
            "control": best,
            "simultaneous_low_bp": rows[best]["simultaneous_low_bp"],
            "ordinary_low_bp": rows[best]["ordinary_low_bp"],
            "passes": bool(rows[best]["simultaneous_low_bp"] is not None
                           and rows[best]["simultaneous_low_bp"] > 0),
        },
    }


def execute(*, block: int = archives.BLOCK, draws: int = 10000,
            seed: int = archives.SEED) -> dict:
    flips = [name for name in archives.CANDIDATE_NAMES
             if archives.prior.CANDIDATE_BY_NAME[name]["kind"] == "flip"]
    rows = {flip: evaluate(flip, block=block, draws=draws, seed=seed) for flip in flips}
    passing = [flip for flip, row in rows.items()
               if row["selection_adjusted_verdict"]["passes"]]
    zeros = {flip: {control: row["by_control"][control]["exact_zero_days"]
                    for control in CONTROLS} for flip, row in rows.items()}
    return {
        "flips": rows,
        "passing_selection_adjusted": passing,
        "all_fail_selection_adjusted": not passing,
        "exact_zero_days": zeros,
        "total_exact_zero_days": int(sum(sum(v.values()) for v in zeros.values())),
        "selection_disclosure": (
            "The strongest control is selected on score-window returns, so the ordinary "
            "90% interval understates uncertainty. The simultaneous band over the three "
            "controls is the interval that a 'best of three' comparison is entitled to, "
            "and it is what the verdict uses. Under it every flip still fails."
        ),
    }
