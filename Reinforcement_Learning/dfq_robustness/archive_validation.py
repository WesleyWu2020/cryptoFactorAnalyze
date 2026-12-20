"""Freeze screened archive members before replaying their target portfolios."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from Reinforcement_Learning.pool import daily_ic
from . import alpha
from .archive import target_keys
from .common import Account
from .evaluate import basis
from .selection import Candidate, Inner, max_test


def _candidates(banks, magnitude):
    for arm, members in banks.items():
        for member in members:
            yield Candidate({**member, "weight": magnitude * member["direction"]},
                            member["key"], arm, member["seed"])


def _panel(market, grammar, candidate, anchors):
    node = grammar.parse_rpn(("BEG", *candidate.member["rpn"], "SEP"))
    if node.record() != candidate.member["ast"]:
        raise ValueError("candidate AST and RPN differ")
    return alpha.residual(market.evaluator(node) * candidate.sign, anchors, market.eligible)[0]


def select(market, grammar, base_members, banks, start, outer, *, positive_months=8, draws=10000):
    anchors, base = basis(market, {"base": base_members})
    inner = Inner(market, start, outer, base)
    magnitude = .1 * np.mean([abs(item["weight"]) for item in base_members])
    targets_base = pd.concat([account.targets(base) for account in inner.accounts])
    residuals, targets, records, family = {}, {}, {}, {}
    candidates = list(_candidates(banks, magnitude))
    for candidate in candidates:
        key = candidate.arm, candidate.key
        panel = _panel(market, grammar, candidate, anchors)
        residuals[key] = panel
        target = pd.concat([account.targets(panel) for account in inner.accounts])
        targets[key] = target
        ic, levels, coverage = inner.ic(panel.loc[inner.mature].to_numpy())
        row = inner.record("independent", candidate, ic, levels, coverage)
        family_key = (candidate.key, candidate.sign, target_keys(target)[0])
        representative = family.setdefault(family_key, row)
        records[key] = row
        if representative is not row and not np.array_equal(representative["series"], row["series"],
                                                             equal_nan=True):
            raise ValueError("validation family entry is inconsistent")

    gate = max_test(list(family.values()), inner.segments, draws=draws)
    decisions, frozen, overlaps, budget_rows = [], {}, [], []
    for arm in banks:
        counts = Counter()
        selected, selected_panels = [], {}
        current_net = 0.
        group = sorted((item for item in candidates if item.arm == arm),
                       key=lambda item: (-item.member["quality"], item.key))
        for candidate in group:
            key = arm, candidate.key
            row = records[key]
            target = targets[key]
            representative = family[candidate.key, candidate.sign, target_keys(target)[0]]
            panel = residuals[key]
            reason = None
            details = {}
            name = candidate.member["family"]
            if not row["valid"]:
                reason = "coverage"
            elif not representative.get("max_t_pass"):
                reason = "max_t"
            elif sum(ic > 0 for ic in row["ic"]) < positive_months:
                reason = "months"
            elif counts[name] >= 2 or len(selected) >= 10:
                reason = "capacity"
            else:
                current = [None, *selected]
                for other in current:
                    ref_target = targets_base if other is None else targets[arm, other.key]
                    overlap = alpha.signed_overlap(target, ref_target)
                    corr = None
                    valid_corr = other is None
                    if other is not None:
                        corr_vec, count = daily_ic(panel.loc[inner.mature].to_numpy(),
                                                  selected_panels[other.key].loc[inner.mature].to_numpy())
                        valid = (count >= 8) & np.isfinite(corr_vec)
                        valid_corr = valid.sum() >= 40
                        if valid_corr:
                            corr = float(np.mean(np.abs(corr_vec[valid])))
                    overlap_ok = overlap is not None and overlap <= .70
                    corr_ok = valid_corr and (corr is None or corr <= .50)
                    overlaps.append(dict(arm=arm, key=candidate.key, comparison=other.key if other else "base",
                                         overlap=overlap, corr=corr, passed=overlap_ok and corr_ok))
                    if not overlap_ok or not corr_ok:
                        reason = "overlap" if not overlap_ok else "correlation"
                        break
                if reason is None:
                    single_targets = [alpha.blend(account, base, panel, .10) for account in inner.accounts]
                    single = inner.net(inner.books_for_targets(single_targets))
                    panels = {**selected_panels, candidate.key: panel}
                    proposed = alpha.aggregate([*selected, candidate], panels, anchors, market.eligible)
                    combined_targets = [alpha.blend(account, base, proposed, .10) for account in inner.accounts]
                    total = inner.net(inner.books_for_targets(combined_targets))
                    details.update(single_net=single, incremental_net=total - current_net,
                                   total_net=total)
                    if min(single, total - current_net) <= 0:
                        reason = "economic"
                    elif not any(not u.equals(v) for u, v in zip(
                            combined_targets, [account.targets(base) for account in inner.accounts], strict=True)):
                        reason = "no_target_change"
                    else:
                        selected.append(candidate)
                        selected_panels[candidate.key] = panel
                        counts[name] += 1
                        current_net = total
            decisions.append(dict(arm=arm, key=candidate.key, family=name, reason=reason or "selected",
                                  max_t=representative.get("t"), months=row["ic"], **details))

        panel = alpha.aggregate(selected, selected_panels, anchors, market.eligible)
        alternatives = {}
        standalone = inner.books(panel) if selected else inner.base_books
        for share in (.10, .20, .30):
            coefficient, a_vol, i_vol, observations = alpha.budget(inner.base_books, standalone, share)
            net = inner.net(inner.books_for_targets([alpha.blend(a, base, panel, coefficient)
                                                   for a in inner.accounts])) if selected and coefficient else 0.
            keep = bool(selected) and coefficient > 0 and net > 0
            alternatives[str(share)] = dict(weight=float(coefficient) if keep else 0.,
                                            members=[item.member for item in selected] if keep else [])
            budget_rows.append(dict(arm=arm, share=share, coefficient=coefficient, net=net,
                                    a_vol=a_vol, i_vol=i_vol, observations=observations, kept=keep))
        frozen[arm] = alternatives
    return frozen, gate, decisions, overlaps, budget_rows


def replay(market, grammar, base_members, frozen, start, end, *, cutoff_check=False):
    anchors, base = basis(market, {"base": base_members})
    account = Account(market, start, end)
    targets = {"A": account.targets(base)}
    for arm, variants in frozen.items():
        main = variants["0.2"]
        group = list(_candidates({arm: main["members"]}, 1.))
        if not group or not main["weight"]:
            targets[arm] = targets["A"].copy()
            continue
        panels = {candidate.key: _panel(market, grammar, candidate, anchors) for candidate in group}
        independent = alpha.aggregate(group, panels, anchors, market.eligible)
        targets[arm] = alpha.blend(account, base, independent, main["weight"])
    if cutoff_check:
        return targets, {}
    ledgers = {arm: account.run(weights) for arm, weights in targets.items()}
    return targets, ledgers
