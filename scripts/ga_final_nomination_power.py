#!/usr/bin/env python
"""Exact paired power and binomial risk limits for the frozen nomination experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.stats import beta, binom, binomtest


def mcnemar(wins, losses):
    discordant = wins + losses
    return binomtest(wins, discordant, .5).pvalue if discordant else 1.


def exact_power(n, new_only, old_only, *, alpha=.05, effect=.20):
    """Integrate over discordance count and then the new-only count."""
    discordance = new_only + old_only
    if discordance == 0:
        return 0., 0.
    significant = positive_and_useful = 0.
    for d in range(1, n + 1):
        d_probability = binom.pmf(d, n, discordance)
        # In the positive half of a symmetric binomial, two equal tails.
        for wins in range(d // 2 + 1, d + 1):
            if 2 * binom.sf(wins - 1, d, .5) >= alpha:
                continue
            probability = float(d_probability * binom.pmf(wins, d, new_only / discordance))
            significant += probability
            if (2 * wins - d) / n >= effect:
                positive_and_useful += probability
    return significant, positive_and_useful


def upper_bound(events, n, *, alpha=.05):
    if n == 0:
        return None
    return 1. if events == n else float(beta.ppf(1 - alpha, events + 1, n - events))


def max_allowed(n, cap):
    return max((k for k in range(n + 1) if upper_bound(k, n) <= cap), default=-1)


def cp_interval(events, n, *, alpha=.025):
    return (0. if events == 0 else float(beta.ppf(alpha / 2, events, n - events + 1)),
            upper_bound(events, n, alpha=alpha / 2))


def wilson_interval(events, n):
    z = 1.959963984540054
    p = events / n
    center = p + z**2 / (2 * n)
    radius = z * ((p * (1 - p) + z**2 / (4 * n)) / n)**.5
    return [max(0., (center - radius) / (1 + z**2 / n)),
            min(1., (center + radius) / (1 + z**2 / n))]


def paired_summary(pairs):
    n = len(pairs)
    both = sum(old and new for old, new in pairs)
    wins = sum(new and not old for old, new in pairs)
    losses = sum(old and not new for old, new in pairs)
    result = {"n": n, "both": both, "new_only": wins, "old_only": losses,
              "neither": n - both - wins - losses, "difference": None,
              "ci95": None, "mcnemar_p": None, "arms": {}}
    if n:
        win_low, win_high = cp_interval(wins, n)
        loss_low, loss_high = cp_interval(losses, n)
        result.update(difference=(wins - losses) / n,
                      ci95=[win_low - loss_high, win_high - loss_low],
                      mcnemar_p=mcnemar(wins, losses))
        result["arms"] = {arm: {"events": k, "rate": k / n, "wilson95": wilson_interval(k, n)}
                          for arm, k in (("old", both + losses), ("new", both + wins))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    settings = design["weak"]
    for new, old in ((.25, .05), (.30, .05)):
        for n in (51, 60, 80):
            positive, joint = exact_power(n, new, old, alpha=settings["mcnemar_alpha"],
                                          effect=settings["controlled_effect_min"])
            print(f"power n={n} new_only={new:.2f} old_only={old:.2f} "
                  f"positive={positive:.6f} positive_and_useful={joint:.6f}")
    for scenario, risk in design["risk"].items():
        for name in ("absolute_cap", "new_only_cap"):
            n, cap = risk["planned"], risk[name]
            k = max_allowed(n, cap)
            print(f"risk {scenario} {name} n={n} cap={cap:.3f} max_errors={k} "
                  f"upper_at_max={upper_bound(k, n):.6f} upper_at_next={upper_bound(k + 1, n):.6f}")
    for wins, losses in ((8, 0), (12, 4), (16, 2), (24, 4)):
        result = paired_summary([(False, True)] * wins + [(True, False)] * losses
                                + [(False, False)] * (80 - wins - losses))
        print(f"natural n=80 new_only={wins} old_only={losses} "
              f"difference={result['difference']:.4f} ci95={result['ci95']}")


if __name__ == "__main__":
    main()
