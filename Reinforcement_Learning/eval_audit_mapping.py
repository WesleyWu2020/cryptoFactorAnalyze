"""Post-calibration mapping, attribution, and horizon diagnostics for the DFQ audit."""
from __future__ import annotations

import hashlib
from itertools import combinations
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from factor_common.grouping import group_weights

from .dfq_v6 import flow, inference
from .dfq_v6_diagnose import (
    ARMS,
    BP,
    HORIZONS,
    TOL,
    Resampling,
    account_components,
    dependence,
    number,
    overlap_stats,
    rank_ic,
)

HISTORICAL_SE_BP = 7.634
M1_ALPHA_PER_TAIL = 0.10 / (2 * 2 * len(list(combinations(ARMS, 2))))
CALIBRATION_ERROR = "post-calibration diagnostics require both C1 and C3 to pass"


def _paired(frame):
    return inference.utc_frame(frame).replace([np.inf, -np.inf], np.nan).dropna()


def _coverage(frame):
    iso = frame.index.strftime("%Y-%m-%d")
    return {
        "paired_dates_sha256": hashlib.sha256("\n".join(iso).encode()).hexdigest(),
        "first_date": iso[0] if len(iso) else None,
        "last_date": iso[-1] if len(iso) else None,
        "paired_days": len(iso),
    }


def _required_summary(plan, series):
    summary = plan.summary(series)
    if summary["ci90"][0] is None:
        raise ValueError("registered paired fold support is insufficient for a 90% interval")
    return summary


def _sign(interval):
    low, high = interval
    if low is None or high is None:
        raise ValueError("registered M1 support is insufficient for a simultaneous interval")
    return int(low > 0) - int(high < 0)


def _mapping_comparisons(ic, net, registration):
    ordinary_ic = Resampling(ic, registration)
    ordinary_net = Resampling(net, registration)
    corrected_registration = {
        "inference": {**registration["inference"], "alpha_per_tail": M1_ALPHA_PER_TAIL}
    }
    corrected_ic = Resampling(ic, corrected_registration)
    corrected_net = Resampling(net, corrected_registration)
    comparisons = []
    for left, right in combinations(ARMS, 2):
        raw = {}
        simultaneous = {}
        for key, frame, base, corrected in (
            ("rank_ic", ic, ordinary_ic, corrected_ic),
            ("net_bp_per_day", net, ordinary_net, corrected_net),
        ):
            difference = frame[left] - frame[right]
            raw[key] = _required_summary(base, difference)
            simultaneous[key] = corrected.summary(difference)["ci90"]
        point_sign = {key: int(np.sign(value["mean"])) for key, value in raw.items()}
        inverse = (point_sign["rank_ic"] * point_sign["net_bp_per_day"] < 0
                   and all(_sign(interval) == point_sign[key]
                           for key, interval in simultaneous.items()))
        comparisons.append({
            "left": left, "right": right, "left_minus_right": raw,
            "simultaneous_intervals": simultaneous, "inverse_order": inverse,
        })
    by_ic = sorted(ARMS, key=lambda arm: ic[arm].mean())
    return {
        "triggered": any(row["inverse_order"] for row in comparisons),
        "point_means_monotone": bool(net[by_ic].mean().is_monotonic_increasing),
        "pairs": comparisons,
        "ic_support": _coverage(ic),
        "net_support": _coverage(net),
        "family_two_sided_intervals": 2 * len(comparisons),
        "simultaneous_tail_probability": M1_ALPHA_PER_TAIL,
        "criterion": ("Any observed arm pair with opposite IC and net-return order over "
                      "the full common window, with both signs confirmed by simultaneous "
                      "90% registered-fold intervals. Bonferroni across six pairs and two metrics."),
    }


def _by_symbol(events, template, column):
    if events.empty:
        return pd.DataFrame(0.0, index=template.index, columns=template.columns)
    return (events.groupby(["date", "instrument"])[column].sum().unstack(fill_value=0)
            .reindex(index=template.index, columns=template.columns, fill_value=0))


def _coin_pnl(panel, scenario):
    """Book price and cost legs on the exact valuation dates of all-costs NAV."""
    from .eval_audit import account_contribution

    ledger = scenario["ledger"]
    prior_nav = ledger["equity"].shift(1, fill_value=panel.profile.initial_equity)
    quantity = scenario["positions"].shift(1, fill_value=0.0)
    gross = account_contribution(panel, scenario)
    orders = scenario["orders"]
    filled = orders.loc[orders["status"].eq("filled")]
    funding = scenario["funding"].loc[lambda frame: frame["resolved"]].copy()
    if not funding.empty:
        funding["date"] = pd.to_datetime(funding["funding_time"], utc=True).dt.normalize().dt.tz_localize(None)
    funding_cash = _by_symbol(funding, quantity, "cashflow")
    fees = _by_symbol(filled, quantity, "fee")
    slippage = _by_symbol(filled, quantity, "slippage")
    for booked, column in ((funding_cash, "funding_cashflow"), (fees, "fee"), (slippage, "slippage")):
        np.testing.assert_allclose(booked.sum(axis=1), ledger[column], atol=TOL, rtol=0)
    net = gross + (funding_cash - fees - slippage).div(prior_nav, axis=0)
    for booked, expected in ((gross.sum(axis=1), ledger["price_pnl"] / prior_nav),
                             (net.sum(axis=1), ledger["return"])):
        np.testing.assert_allclose(booked, expected, atol=TOL, rtol=0)
    return gross * BP, net * BP, quantity


def _concentration(daily, plan):
    contribution = daily.loc[:, daily.ne(0).any()].mean()
    total = contribution.sum()
    absolute = contribution.abs().sort_values(ascending=False, kind="stable")
    mass = absolute.sum()
    return {
        "signed_sum_bp_per_day": float(total),
        "abs_sum_bp_per_day": float(mass),
        "top_five_majority_of_abs_contribution": (
            bool(absolute.head(5).sum() > mass / 2) if mass else None
        ),
        "top": {
            str(count): {
                "coins": [str(coin) for coin in absolute.head(count).index],
                "abs_share": number(absolute.head(count).sum() / mass) if mass else None,
                "signed_bp_per_day": float(contribution.loc[absolute.head(count).index].sum()),
                "remaining_signed_bp_per_day": float(
                    contribution.drop(absolute.head(count).index).sum()
                ),
                "remaining_daily_pnl": _required_summary(
                    plan, daily.drop(columns=absolute.head(count).index).sum(axis=1)
                ),
            }
            for count in (1, 3, 5)
        },
        "coin_signed_bp_per_day": {str(coin): float(value)
                                    for coin, value in contribution.items()},
    }


def _liquidity_tiers(quote):
    # Classify a valuation at D open using the completed D-1 UTC quote volumes.
    calendar = pd.date_range(quote.index.min(), quote.index.max(), freq="D")
    lagged = quote.reindex(calendar).shift(1)
    pct = lagged.where((lagged > 0) & np.isfinite(lagged)).rank(axis=1, pct=True)
    return {
        "low": pct.le(1 / 3),
        "mid": pct.gt(1 / 3) & pct.le(2 / 3),
        "high": pct.gt(2 / 3),
        "unavailable": pct.isna(),
    }


def _utilization(armlabel, panel, scenario):
    scores = panel.scores[armlabel].where(panel.support)
    supported = scores.notna()
    labels = panel.labels[3]
    common = supported & labels.notna()
    return {
        "score_supported_names": supported.sum(axis=1).where(panel.support.any(axis=1)),
        "label_supported_names_h3": common.sum(axis=1).where(panel.support.any(axis=1)),
        "held_names": scenario["positions"].ne(0).sum(axis=1),
        "gross_exposure_fraction": (scenario["positions"] * scenario["valuation_prices"])
        .abs().sum(axis=1) / scenario["ledger"]["equity"],
    }


def _group_returns(panel, arm, account, registration):
    scores = panel.scores[arm].where(panel.support)
    label = panel.labels[3]
    usable = pd.to_datetime(account["diagnostics"]["usable_execution_dates"])
    signal_dates = usable - pd.Timedelta(days=panel.profile.signal_delay_days)
    # Direction-adjusted scores: group 5 is the long leg and group 1 the short leg.
    group, _ = group_weights(scores, panel.profile.n_groups, panel.profile.group_tie_policy)
    label = label.reindex(signal_dates)
    h3 = {}
    returns = {}
    for key, weights in group.items():
        weights = weights.reindex(signal_dates)
        # Weight-only rescaling for missing label cells, with the observed mass disclosed.
        available = weights.where(label.notna()).sum(axis=1, min_count=1)
        returns[key] = (weights * label).sum(axis=1, min_count=1).div(
            available.where(available.gt(0))
        ) * BP
        h3[key] = {
            "mean_observed_weight": number(available.mean()),
            "full_weight_days": int(np.isclose(available, 1.0).sum()),
        }
    paired = _paired(pd.DataFrame(returns))
    plan = Resampling(paired, registration)
    for key in group:
        h3[key]["h3_forward_bp_per_entry"] = _required_summary(plan, paired[key])
    spread = (paired[f"group_{panel.profile.n_groups}"] - paired["group_1"]) / 2
    return h3, spread


def _attribution(panel, account, arm, registration, tiers):
    scenario = account["scenarios"]["all_costs"]
    gross, net, previous_quantity = _coin_pnl(panel, scenario)
    days = gross.index
    plan = Resampling(pd.DataFrame({"net": net.sum(axis=1)}), registration)
    groups, spread = _group_returns(panel, arm, account, registration)
    liquidity = {}
    for name, tier in tiers.items():
        mask = tier.reindex(index=days, columns=gross.columns, fill_value=False)
        gross_tier = _required_summary(plan, gross.where(mask, 0.0).sum(axis=1))
        net_tier = _required_summary(plan, net.where(mask, 0.0).sum(axis=1))
        liquidity[name] = {
            "gross_bp_per_day": gross_tier["mean"],
            "gross_ci90": gross_tier["ci90"],
            "net_bp_per_day": net_tier["mean"],
            "net_ci90": net_tier["ci90"],
            "held_coin_days": int((previous_quantity.ne(0) & mask).to_numpy().sum()),
        }

    extrema = {}
    for name, mask in (("opening_long", previous_quantity.gt(0)),
                       ("opening_short", previous_quantity.lt(0))):
        extrema[name] = float(gross.where(mask, 0.0).sum(axis=1).mean())
    extrema["same_day_settlement_remainder"] = (
        float(gross.sum(axis=1).mean()) - sum(extrema.values())
    )
    return {
        "scope": ("Actual all-costs holdings and cashflows on valuation days; arithmetic "
                  "daily contribution using prior NAV, inclusive of fee, slippage and funding."),
        "group_measure": ("Five symmetric fractional group portfolios measured by panel h3 "
                          "forward return at account signal dates, in bp per entry. Missing "
                          "label weight is removed and observed weights renormalized."),
        "group_h3_forward": groups,
        "actual_gross_by_opening_leg_bp_per_day": extrema,
        "gross_coins": _concentration(gross, plan),
        "net_coins": _concentration(net, plan),
        "concentration_measure": ("Top coins are ranked by absolute full-sample contribution. "
                                  "Remaining-series intervals condition on this descriptive ranking."),
        "liquidity_measure": "Daily cross-sectional thirds of positive D-1 quote volume.",
        "liquidity_tiers": liquidity,
    }, spread


def _pair_test(left, right, registration):
    paired = _paired(pd.DataFrame({"left": left, "right": right}))
    plan = Resampling(paired, registration)
    return {
        **_coverage(paired),
        "candidate": _required_summary(plan, paired["left"]),
        "placebo": _required_summary(plan, paired["right"]),
        "candidate_minus_placebo": _required_summary(plan, paired["left"] - paired["right"]),
    }


def _candidate_placebo(ic, components, utilization, spreads, registration):
    candidate, placebo = flow.CANDIDATE, flow.PLACEBO
    tests = {"rank_ic": _pair_test(ic[candidate], ic[placebo], registration)}
    for key in ("gross", "net", "turnover"):
        factor = 1 if key == "turnover" else BP
        tests[key] = _pair_test(components[candidate][key] * factor,
                                components[placebo][key] * factor, registration)
    for key in utilization[candidate]:
        tests[key] = _pair_test(utilization[candidate][key], utilization[placebo][key], registration)
    tests["group_5_minus_1_half_spread"] = _pair_test(
        spreads[candidate], spreads[placebo], registration,
    )
    return {
        "historical_rank_ic_and_gross_bp_per_day": {
            "candidate": {"rank_ic": 0.03453, "rank_ic_ci90": [-0.00298, 0.04052],
                          "gross_bp_per_day": 2.2424, "turnover": 0.1778},
            "placebo": {"rank_ic": 0.01652, "gross_bp_per_day": 4.8304, "turnover": 0.2176},
        },
        "tests": tests,
        "diagnostic_interpretation": {
            "ic_advantage_established": _sign(tests["rank_ic"]["candidate_minus_placebo"]["ci90"]) > 0,
            "lower_candidate_gross_established": _sign(
                tests["gross"]["candidate_minus_placebo"]["ci90"]
            ) < 0,
            "lower_candidate_turnover_established": _sign(
                tests["turnover"]["candidate_minus_placebo"]["ci90"]
            ) < 0,
            "lower_candidate_outer_group_spread_established": _sign(
                tests["group_5_minus_1_half_spread"]["candidate_minus_placebo"]["ci90"]
            ) < 0,
            "support_difference_established": _sign(
                tests["label_supported_names_h3"]["candidate_minus_placebo"]["ci90"]
            ) != 0,
        },
    }


def _scatter_svg(real, synthetic, groups):
    width, height = 760, 465
    points = [*real, *synthetic, *groups]
    x_values = [p["achieved_ic"] for p in points]
    y_values = [p["net_bp_per_day"] for p in points]
    x_min, x_max = min(0, *x_values), max(0.01, *x_values)
    y_min, y_max = min(-1, *y_values), max(1, *y_values)

    def x(value):
        return 78 + (value - x_min) / (x_max - x_min) * 622

    def y(value):
        return 365 - (value - y_min) / (y_max - y_min) * 295

    markup = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Achieved RankIC and net portfolio return</title>',
        '<desc id="desc">Four observed arms and synthetic calibration draws and means.</desc>',
        '<metadata>{"synthetic":true,"candidate":false}</metadata>',
        '<rect width="760" height="465" fill="#fff"/>',
        '<g font-family="sans-serif" fill="#172734" font-size="12">',
        '<text x="25" y="32" font-size="19" font-weight="bold">Achieved RankIC and net return</text>',
    ]
    for value in np.linspace(y_min, y_max, 6):
        markup.append(f'<path d="M78 {y(value):.2f}H700" stroke="#e4ebef"/>'
                      f'<text x="69" y="{y(value)+4:.2f}" text-anchor="end">{value:.1f}</text>')
    for value in np.linspace(x_min, x_max, 6):
        markup.append(f'<text x="{x(value):.2f}" y="385" text-anchor="middle">{value:.3f}</text>')
    markup += [f'<path d="M78 {y(0):.2f}H700" stroke="#647883" stroke-dasharray="4 3"/>',
               '<path d="M78 70V365H700" fill="none" stroke="#647883"/>',
               '<text x="389" y="411" text-anchor="middle">Achieved RankIC</text>',
               '<text x="18" y="222" text-anchor="middle" transform="rotate(-90 18 222)">'
               'Net (bp/day)</text>']
    styles = (
        (synthetic, "synthetic draw", "#7798ad", 3, 0.6),
        (groups, "synthetic mean", "#36566d", 5, 1),
        (real, "observed arm", "#b34922", 6, 1),
    )
    for rows, description, color, radius, opacity in styles:
        for row in rows:
            point_x, point_y = x(row["achieved_ic"]), y(row["net_bp_per_day"])
            label = escape(str(row.get("arm", description)))
            detail = (f'{label}: IC {row["achieved_ic"]:.5f}, '
                      f'net {row["net_bp_per_day"]:.2f} bp/day')
            markup.append(
                f'<circle cx="{point_x:.2f}" cy="{point_y:.2f}" r="{radius}" fill="{color}" '
                f'opacity="{opacity}"><title>{detail}</title></circle>'
            )
    for idx, (_, label, color, radius, opacity) in enumerate(styles):
        legend_x = 128 + idx * 175
        markup.append(f'<circle cx="{legend_x}" cy="438" r="{radius}" fill="{color}" '
                      f'opacity="{opacity}"/><text x="{legend_x+12}" y="442">{label}</text>')
    return "\n".join([*markup, "</g>", "</svg>", ""])


def _residual(panel, registration):
    names = (flow.CANDIDATE, "day_only", "intraday_residual")
    scores = {name: panel.scores[name].where(panel.support) for name in names}
    # Residual scores were projected on jointly visible signal ranks before any label read.
    label = panel.labels[3].where(np.logical_and.reduce([frame.notna() for frame in scores.values()]))
    paired = _paired(pd.DataFrame({name: rank_ic(frame, label) for name, frame in scores.items()}))
    plan = Resampling(paired, registration)
    summaries = {name: _required_summary(plan, paired[name]) for name in names}
    low, high = summaries["intraday_residual"]["ci90"]
    day_low = summaries["day_only"]["ci90"][0]
    return {
        "rank_ic_h3": summaries,
        "support": _coverage(paired),
        "inference_scope": "Full paired-window means; intervals use the registered folds.",
        "signal_projection": ("Within UTC day, center the candidate and day-only percentile "
                              "ranks and regress the first on the second before label pairing."),
        "R1": {"triggered": bool(-0.005 <= low <= high <= 0.005 and day_low > 0)},
        "R2": {"triggered": bool(low >= 0.01)},
        "R4_R5": "Carry forward the previous diagnostic; no retest.",
    }


def _horizons(panel, accounts, components, registration):
    from .eval_audit import account

    candidate = flow.CANDIDATE
    base = components[candidate]
    curve = {}
    rows = {}
    for hold in HORIZONS:
        if hold == 3:
            rows[hold] = base
            continue
        run = account(panel, panel.scores[candidate], hold=hold)
        if run["status"] != "complete":
            raise ValueError(f"candidate hold={hold} accounting failed: {run['diagnostics']}")
        rows[hold] = account_components(run["scenarios"]["all_costs"]["ledger"])

    net = _paired(pd.DataFrame({hold: row.net * BP for hold, row in rows.items()}))
    scores = panel.scores[candidate].where(panel.support)
    common_labels = np.logical_and.reduce([panel.labels[h].notna() for h in HORIZONS])
    ic_full = {hold: rank_ic(scores, panel.labels[hold]) for hold in HORIZONS}
    ic_common = {hold: rank_ic(scores, panel.labels[hold].where(common_labels)) for hold in HORIZONS}
    paired_ic = _paired(pd.DataFrame(ic_common))
    net_plan, ic_plan = Resampling(net, registration), Resampling(paired_ic, registration)
    for hold in HORIZONS:
        series = net[hold]
        curve[str(hold)] = {
            "rank_ic": _required_summary(ic_plan, paired_ic[hold]),
            "rank_ic_all_available_dates": int(ic_full[hold].count()),
            "mean_net_bp_per_day": float(series.mean()),
            "net_bp_per_day": _required_summary(net_plan, series),
            "gross_bp_per_day": float(rows[hold].gross.reindex(net.index).mean() * BP),
            "turnover_mean_daily": float(rows[hold].turnover.reindex(net.index).mean()),
            "minus_h3_net_bp_per_day": _required_summary(net_plan, series - net[3]),
            "net_dependence": dependence(series, hold),
            "rank_ic_dependence": dependence(paired_ic[hold], hold),
        }
    peak = int(net.mean().idxmax())
    gain = float((net[peak] - net[3]).mean())

    main = flow.CONTROL_SIMPLE
    account_pair = _paired(pd.DataFrame({
        candidate: accounts[candidate]["scenarios"]["all_costs"]["ledger"]["return"],
        main: accounts[main]["scenarios"]["all_costs"]["ledger"]["return"],
    }))
    spread = (account_pair[candidate] - account_pair[main]) * BP
    spread_plan = Resampling(account_pair, registration)
    overlap = overlap_stats(spread, spread_plan, 3)
    for row in [overlap["all_dates_block_bootstrap"], *overlap["nonoverlapping_phases"].values()]:
        se = row["bootstrap_se"]
        row["bootstrap_se_over_historical_se"] = se / HISTORICAL_SE_BP if se is not None else None
    return {
        "notice": "持有期扫描仅供诊断，记录持有期固定为 3 日。采用其他期限需重新预注册。",
        "valuation_date_support": _coverage(net),
        "rank_ic_support": _coverage(paired_ic),
        "comparison_support_note": ("Net account comparisons share valuation dates; "
                                    "RankIC comparisons share dates and finite coin rows. "
                                    "Means use the full paired window; intervals use the registered folds."),
        "candidate_curve": curve,
        "peak_h": peak,
        "peak_ties": [int(hold) for hold, value in net.mean().items() if value == net[peak].mean()],
        "peak_minus_h3_bp_per_day": gain,
        "R3": {"triggered": bool(peak <= 2 and gain >= 5.0)},
        "candidate_h3_net_overlap": overlap_stats(net[3], net_plan, 3),
        "candidate_h3_rank_ic_overlap": overlap_stats(paired_ic[3], ic_plan, 3),
        "h3_primary_account_spread": overlap,
        "archived_plugin_se_bp_per_day": HISTORICAL_SE_BP,
        "se_comparison_note": ("The historical SE is a non-overlapping block plug-in. "
                               "The full and fixed UTC mod-3 phase SEs use a 5-day moving "
                               "block bootstrap. Thinning changes sample size and dates."),
    }


def results(panel, accounts, calibration, registration):
    """Return §5/§6 diagnostics on an already materialized, calibrated audit panel."""
    if not calibration["rules"]["C1"]["passed"] or calibration["rules"]["C3"]["hard_stop"]:
        raise ValueError(CALIBRATION_ERROR)

    components = {name: account_components(accounts[name]["scenarios"]["all_costs"]["ledger"])
                  for name in ARMS}
    common = panel.labels[3].where(panel.support)
    ic = _paired(pd.DataFrame({
        name: rank_ic(panel.scores[name].where(panel.support), common) for name in ARMS
    }))
    gross = _paired(pd.DataFrame({name: val.gross * BP for name, val in components.items()}))
    net = _paired(pd.DataFrame({name: val.net * BP for name, val in components.items()}))
    plans = [Resampling(frame, registration) for frame in (ic, gross, net)]
    real = []
    for name in ARMS:
        summaries = [_required_summary(plan, frame[name]) for plan, frame in
                     zip(plans, (ic, gross, net), strict=True)]
        real.append({
            "arm": name, "achieved_ic": summaries[0]["mean"], "net_bp_per_day": summaries[2]["mean"],
            "rank_ic": summaries[0], "gross": summaries[1], "net": summaries[2],
        })

    attribution, outer_group_spread = {}, {}
    tiers = _liquidity_tiers(panel.liquidity)
    for name in ARMS:
        attribution[name], outer_group_spread[name] = _attribution(
            panel, accounts[name], name, registration, tiers,
        )
    utilization = {
        name: _utilization(name, panel, accounts[name]["scenarios"]["all_costs"])
        for name in ARMS
    }
    synthetic = calibration["points"]
    groups = calibration["groups"]
    mapping = {
        "inference_scope": "Full paired-window means; intervals use the registered folds.",
        "real_points": real,
        "synthetic_points": synthetic,
        "synthetic_group_means": groups,
        "M1": _mapping_comparisons(ic, net, registration),
        "candidate_placebo": _candidate_placebo(ic, components, utilization,
                                                  outer_group_spread, registration),
        "attribution": attribution,
        "scatter_svg": _scatter_svg(real, synthetic, groups),
    }
    return mapping, _residual(panel, registration), _horizons(panel, accounts, components, registration)
