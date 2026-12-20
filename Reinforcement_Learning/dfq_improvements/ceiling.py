"""Information-ceiling diagnostic on the same D2 feature set.

Before spending more on formula search, fit two simple walk-forward models on
the 23 D2 features and the 5-day forward-return rank:

* cross-sectional ridge (alpha chosen by four contiguous date-block CV);
* histogram gradient boosting (shallow, regularised).

Features are cross-sectionally rank-transformed per date; labels are
cross-sectional return ranks; training dates are purged by six calendar days
before the test start.  Test scores are evaluated as (i) daily rank IC and
(ii) a full-cost long-short account (standalone and an A2 overlay at the v3
magnitude).
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import head_v3, joint_head, net_eval
from Reinforcement_Learning.dfq_robustness import common, evaluate
from Reinforcement_Learning.pool import daily_ic, normalize


def _cross_rank(values, eligible):
    """Per-date cross-sectional rank to [-1, 1]; missing/ineligible become 0."""
    mask = eligible & np.isfinite(values)
    frame = pd.DataFrame(np.where(mask, values, np.nan))
    count = mask.sum(axis=1)
    ranks = frame.rank(axis=1, method="average").to_numpy(dtype=np.float32)
    scaled = (ranks - 0.5) / np.maximum(count[:, None], 1) * 2.0 - 1.0
    out = np.where(mask & (count[:, None] >= 3), scaled, 0.0)
    return out.astype(np.float32)


def _label_rank(labels, eligible):
    mask = eligible & np.isfinite(labels)
    frame = pd.DataFrame(np.where(mask, labels, np.nan))
    count = mask.sum(axis=1)
    ranks = frame.rank(axis=1, method="average").to_numpy(dtype=np.float32)
    scaled = (ranks - 0.5) / np.maximum(count[:, None], 1) * 2.0 - 1.0
    return np.where(mask & (count[:, None] >= 3), scaled, np.nan).astype(np.float32)


class PanelData:
    def __init__(self, market):
        self.market = market
        self.dates = market.open.index
        self.columns = market.open.columns
        self.eligible = market.eligible.to_numpy()
        self.labels = market.labels.to_numpy(dtype=float)
        names = list(market.evaluator.feature_names)
        self.names = names
        self.X = np.stack([
            _cross_rank(market.evaluator.features[name].to_numpy(dtype=float), self.eligible)
            for name in names], axis=-1)
        self.y = _label_rank(self.labels, self.eligible)
        self.T, self.N, self.P = self.X.shape

    def rows(self, date_mask, *, require_label=True):
        Xs, ys, codes = [], [], []
        index = np.where(date_mask)[0]
        for code, t in enumerate(index):
            mask = self.eligible[t].copy()
            if require_label:
                mask &= np.isfinite(self.y[t])
            if int(mask.sum()) < 2:
                continue
            Xs.append(self.X[t, mask])
            ys.append(self.y[t, mask] if require_label else np.zeros(int(mask.sum()), dtype=np.float32))
            codes.append(np.full(int(mask.sum()), code, dtype=np.int32))
        if not Xs:
            return (np.zeros((0, self.P), dtype=np.float32),
                    np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), index)
        return (np.concatenate(Xs).astype(np.float32), np.concatenate(ys).astype(np.float32),
                np.concatenate(codes), index)

    def predict(self, model, sign, date_mask):
        out = np.full((self.T, self.N), np.nan, dtype=float)
        for t in np.where(date_mask)[0]:
            mask = self.eligible[t]
            if not mask.any():
                continue
            out[t, mask] = sign * model.predict(self.X[t, mask])
        return out


def _row_ic(prediction, target, codes):
    values = []
    for code in np.unique(codes):
        part = codes == code
        left, right = prediction[part], target[part]
        if len(left) >= 8 and np.std(left) > 0 and np.std(right) > 0:
            values.append(float(np.corrcoef(left, right)[0, 1]))
    return float(np.mean(values)) if values else None


def _fit_ridge(X, y, codes, blocks=4):
    dates = np.unique(codes)
    fold = np.minimum((np.searchsorted(dates, codes) * blocks // max(len(dates), 1)).astype(int),
                      blocks - 1)
    best = None
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        prediction = np.zeros_like(y)
        for index in range(blocks):
            keep = fold != index
            if keep.sum() == 0 or (~keep).sum() == 0:
                continue
            model = Ridge(alpha=alpha, fit_intercept=True)
            model.fit(X[keep], y[keep])
            prediction[~keep] = model.predict(X[~keep])
        cv_ic = _row_ic(prediction, y, codes)
        if cv_ic is not None and (best is None or cv_ic > best[0]):
            best = (cv_ic, alpha)
    if best is None:
        best = (0.0, 1.0)
    model = Ridge(alpha=best[1], fit_intercept=True)
    model.fit(X, y)
    return model, best[0], {"alpha": best[1]}


def _fit_gbdt(X, y, codes):
    model = HistGradientBoostingRegressor(
        max_iter=80, learning_rate=0.08, max_depth=3, max_leaf_nodes=15,
        min_samples_leaf=200, max_bins=64, l2_regularization=1.0, random_state=20261215)
    model.fit(X, y)
    train_ic = _row_ic(model.predict(X), y, codes)
    return model, train_ic, {}


def _panel(prediction, dates, columns):
    return pd.DataFrame(prediction, index=dates, columns=columns)


def _stats(diff):
    stats = joint_head.block_stats(diff, block=10, draws=4000)
    return {"mean_bp": stats["mean"], "low90": stats["low90"], "high90": stats["high90"],
            "t": stats["t"]}


def evaluate_prediction(market, prediction, base_scores, base_book, base_targets,
                        test_start, test_end, magnitudes, model_name):
    """IC and full-cost account metrics for one walk-forward prediction panel."""
    dates = market.open.index
    mask_dates = (dates >= test_start) & (dates <= test_end)
    eligible = market.eligible.to_numpy()
    labels = market.labels.loc[mask_dates].to_numpy(dtype=float)
    values = prediction[mask_dates]
    values = np.where(eligible[mask_dates], values, np.nan)
    ic, count = daily_ic(values, labels, rank=True)
    valid = np.isfinite(ic) & (count >= 8)
    rank_ic = float(np.nanmean(ic[valid])) if valid.any() else None
    base_values = base_scores.loc[mask_dates].to_numpy(dtype=float)
    base_ic_series, base_count = daily_ic(base_values, labels, rank=True)
    base_valid = np.isfinite(base_ic_series) & (base_count >= 8)
    base_ic = float(np.nanmean(base_ic_series[base_valid])) if base_valid.any() else None
    panel = _panel(prediction, dates, market.open.columns)
    account = common.Account(market, pd.Timestamp(test_start), pd.Timestamp(test_end))
    standalone = account.run(account.targets(panel))
    overlay_new = None
    new_magnitude = float(magnitudes["new"])
    normed = normalize(prediction, eligible, fill=True)
    combined = normalize(base_scores.to_numpy(dtype=float) + new_magnitude * normed,
                         eligible, fill=True)
    combined_panel = pd.DataFrame(combined, index=dates, columns=market.open.columns)
    book = account.run(account.targets(combined_panel))
    diff = book.net_bp - base_book.net_bp
    overlay_new = _stats(diff)
    base_mean = float(base_book.net_bp.mean())
    return {
        "model": model_name, "rank_ic": rank_ic, "base_rank_ic": base_ic,
        "ic_days": int(valid.sum()), "base_ic_days": int(base_valid.sum()),
        "standalone_net_bp": float(standalone.net_bp.mean()),
        "standalone_price_bp": float(standalone.price_pnl_bp.mean()),
        "standalone_fee_bp": float(standalone.fee_bp.mean()),
        "standalone_slip_bp": float(standalone.slip_bp.mean()),
        "standalone_funding_bp": float(standalone.funding_bp.mean()),
        "standalone_turnover": float(standalone.turnover.mean()),
        "overlay_new_mean_bp": overlay_new["mean_bp"],
        "overlay_new_low90": overlay_new["low90"],
        "overlay_new_high90": overlay_new["high90"],
        "overlay_new_t": overlay_new["t"], "base_mean_bp": base_mean,
    }


def _period(role, train_start, train_end, test_start, test_end, base, magnitudes, label):
    market = joint_head.data_market(role)
    panel = PanelData(market)
    dates = panel.dates
    train_mask = ((dates >= pd.Timestamp(train_start)) & (dates <= pd.Timestamp(train_end))
                  & (dates <= pd.Timestamp(test_start) - pd.Timedelta(days=6)))
    test_mask = (dates >= pd.Timestamp(test_start)) & (dates <= pd.Timestamp(test_end))
    X_train, y_train, codes, _ = panel.rows(train_mask)
    generated = {"cutoff": str(joint_head.TRAIN_END.date()), "base": base, "banks": []}
    _, base_scores = evaluate.basis(market, generated)
    account = common.Account(market, pd.Timestamp(test_start), pd.Timestamp(test_end))
    base_targets = account.targets(base_scores)
    base_book = account.run(base_targets)
    rows = []
    print(f"{label}: train rows {len(y_train)}, dates {int(train_mask.sum())} "
          f"-> test {int(test_mask.sum())} dates", flush=True)
    for name, fitter in (("ridge", _fit_ridge), ("gbdt", _fit_gbdt)):
        started = time.perf_counter()
        model, train_ic, info = fitter(X_train, y_train, codes)
        print(f"{label} {name} fit {time.perf_counter() - started:.1f}s", flush=True)
        sign = 1.0 if (train_ic or 0.0) >= 0 else -1.0
        prediction = panel.predict(model, sign, test_mask)
        result = evaluate_prediction(market, prediction, base_scores, base_book, base_targets,
                                     test_start, test_end, magnitudes, name)
        result.update({"period": label, "train_ic": train_ic, "sign": int(sign), **info})
        rows.append(result)
        print(f"{label} {name}: rank_ic={result['rank_ic']} standalone={result['standalone_net_bp']:.3f} "
              f"overlay={result['overlay_new_mean_bp']:.3f} bp/day", flush=True)
    del market, panel
    return rows


def run(out=head_v3.RUN):
    out = Path(out)
    folder = out / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    base = head_v3._public_base(head_v3._base_members())
    magnitudes = net_eval.magnitude_stats(base)
    rows = []
    rows += _period("validation", "2024-01-01", "2024-06-30",
                    "2024-07-01", "2024-12-31", base, magnitudes, "2024H2")
    rows += _period("validation", "2024-01-01", "2024-12-31",
                    "2025-01-01", head_v3.VAL_END, base, magnitudes, "2025")
    rows += _period("test", "2024-01-01", "2025-12-31",
                    "2026-01-01", head_v3.TEST_END, base, magnitudes, "2026")
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "information_ceiling.csv", index=False)
    runner.dump(folder / "information_ceiling.json", {"rows": rows, "magnitude": magnitudes})
    print(frame[["period", "model", "train_ic", "rank_ic", "base_rank_ic", "standalone_net_bp",
                 "overlay_new_mean_bp", "overlay_new_low90", "overlay_new_high90"]].round(5).to_string())
    return frame
