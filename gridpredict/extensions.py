"""Exploratory robustness analyses.

Nothing here changes the pre-declared result (Random Forest vs two baselines
on the 70/15/15 test period; recommended start vs fixed 16:00). These
analyses were added afterwards to answer two jury-style questions:

1. *Does the conclusion depend on which months happen to be in the test set?*
   -> :func:`walk_forward` retrains an expanding-window forest every quarter
   and evaluates both experiments on each following quarter.
2. *Can a peak-aware forecast rescue the scheduling decision?*
   -> :func:`quantile_scheduling` schedules with an upper-quantile forecast
   whose level is chosen on the validation period only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config, features, metrics, models, scheduling
from .config import ApplianceScenario


def _days(rows: pd.DataFrame, column: str) -> dict:
    out = {}
    for day, g in rows.groupby("date"):
        g = g.sort_index()
        if len(g) == 24:
            out[day] = g[column].to_numpy(dtype=float)
    return out


# ------------------------------------------------------------------ statistics
def bootstrap_p(values, n_boot: int = 10_000, seed: int = config.SEED) -> float:
    """Two-sided bootstrap p-value for 'mean = 0' (CI inversion), floor 1/n_boot."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    p = 2 * min(np.mean(means <= 0), np.mean(means >= 0))
    return float(min(1.0, max(p, 1 / n_boot)))


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


# ------------------------------------------------------------------ walk-forward
def walk_forward(table: pd.DataFrame, depth: int, scenario: ApplianceScenario,
                 first_origin: str = "2008-01-01", months: int = 3) -> pd.DataFrame:
    """Expanding-window backtest: refit every quarter, evaluate the next quarter.

    The depth is the one chosen on the main validation period; this is a
    robustness check, not a second model selection.
    """
    eligible = table[table["eligible"]]
    last_day = table["date"].max()
    origins = list(pd.date_range(first_origin, last_day, freq=f"{months}MS"))
    rows = []
    for i, start in enumerate(origins):
        end = origins[i + 1] if i + 1 < len(origins) else last_day + pd.Timedelta(days=1)
        train = eligible[eligible["date"] < start]
        fold = table[(table["date"] >= start) & (table["date"] < end)].copy()
        ok = fold["features_complete"]
        if ok.sum() == 0:
            continue
        model = models.fit_forest(train, depth)
        fold["pred_random_forest"] = np.nan
        fold.loc[ok, "pred_random_forest"] = models.predict_forest(model, fold[ok])
        fold["pred_previous_day"] = models.previous_day(fold)
        fold["pred_previous_week"] = models.previous_week(fold)
        ev = fold[fold["eligible"]]
        complete = fold[fold["date"].isin(features.complete_days(fold))]
        actual = _days(complete, "target_kw")
        rec = {"fold_start": str(start.date()), "fold_end": str((end - pd.Timedelta(days=1)).date()),
               "quarter": f"{start.year} Ç{(start.month - 1) // 3 + 1}",
               "train_rows": int(len(train)), "eligible_hours": int(len(ev)), "complete_days": len(actual)}
        for m in config.METHODS:
            rec[f"mae_{m}"] = metrics.mae(ev["target_kw"], ev[f"pred_{m}"])
            pred = _days(complete, f"pred_{m}")
            hits = [metrics.peak_hit(pred[d], actual[d]) for d in actual]
            rec[f"hit_{m}"] = 100 * float(np.mean(hits)) if hits else np.nan
            if m != "previous_week":
                imps = [scheduling.evaluate_day(pred[d], actual[d], scenario)["improvement_kw"] for d in actual]
                rec[f"sched_{m}"] = float(np.mean(imps)) if imps else np.nan
        rec["sched_oracle"] = float(np.mean([scheduling.evaluate_day(actual[d], actual[d], scenario)
                                             ["improvement_kw"] for d in actual])) if actual else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def summarise_walk_forward(wf: pd.DataFrame) -> dict:
    w = wf["eligible_hours"]
    pooled = {m: float(np.average(wf[f"mae_{m}"], weights=w)) for m in config.METHODS}
    d = wf["complete_days"]
    return {
        "n_folds": int(len(wf)),
        "first_fold": wf["fold_start"].iloc[0],
        "last_fold_end": wf["fold_end"].iloc[-1],
        "total_eligible_hours": int(w.sum()),
        "total_complete_days": int(d.sum()),
        "pooled_mae_kw": pooled,
        "folds_rf_beats_previous_day": int((wf["mae_random_forest"] < wf["mae_previous_day"]).sum()),
        "folds_rf_beats_previous_week": int((wf["mae_random_forest"] < wf["mae_previous_week"]).sum()),
        "pooled_schedule_improvement_rf_kw": float(np.average(wf["sched_random_forest"], weights=d)),
        "pooled_schedule_improvement_oracle_kw": float(np.average(wf["sched_oracle"], weights=d)),
        "folds_rf_schedule_positive": int((wf["sched_random_forest"] > config.TIE_TOLERANCE_KW).sum()),
        "best_fold_schedule_rf": wf.loc[wf["sched_random_forest"].idxmax(), "quarter"],
        "worst_fold_schedule_rf": wf.loc[wf["sched_random_forest"].idxmin(), "quarter"],
    }


# ------------------------------------------------------------------ peak-aware scheduling
def _quantile_model(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                         random_state=config.SEED)


def quantile_scheduling(train: pd.DataFrame, val_table: pd.DataFrame, test_table: pd.DataFrame,
                        fit_rows: pd.DataFrame, scenario: ApplianceScenario,
                        quantiles=(0.5, 0.6, 0.7, 0.8, 0.9)) -> tuple[dict, pd.DataFrame]:
    """Schedule with an upper-quantile forecast.

    Rationale: the scheduler cares about where the *peaks* will be, and a
    mean forecast smooths them away. An upper quantile describes a plausibly
    busy version of the day, so hours that often spike look expensive.
    The quantile is picked by mean scheduling improvement on validation
    (models fitted on train only); the chosen level is then refitted on
    train + validation and evaluated once on test.
    """
    X = config.FEATURES
    val_ok = val_table[val_table["features_complete"]]
    val_complete = val_table[val_table["date"].isin(features.complete_days(val_table))]
    val_actual = _days(val_complete, "target_kw")
    tuning = []
    for q in quantiles:
        model = _quantile_model(q).fit(train[X].to_numpy(float), train["target_kw"].to_numpy(float))
        vc = val_complete.copy()
        vc["q"] = model.predict(vc[X].to_numpy(float))
        pred = _days(vc, "q")
        imps = [scheduling.evaluate_day(pred[d], val_actual[d], scenario)["improvement_kw"] for d in val_actual]
        cover = float(np.mean(val_ok["target_kw"].to_numpy() <= model.predict(val_ok[X].to_numpy(float))))
        tuning.append({"quantile": q, "validation_mean_improvement_kw": float(np.mean(imps)),
                       "validation_coverage": cover})
    best = max(tuning, key=lambda r: (round(r["validation_mean_improvement_kw"], 9), -abs(r["quantile"] - 0.5)))
    q_star = best["quantile"]

    final = _quantile_model(q_star).fit(fit_rows[X].to_numpy(float), fit_rows["target_kw"].to_numpy(float))
    median = _quantile_model(0.5).fit(fit_rows[X].to_numpy(float), fit_rows["target_kw"].to_numpy(float))
    tt = test_table[test_table["features_complete"]].copy()
    tt["pred_q"] = final.predict(tt[X].to_numpy(float))
    tt["pred_median"] = median.predict(tt[X].to_numpy(float))
    ev = tt[tt["eligible"]]
    complete = tt[tt["date"].isin(features.complete_days(test_table)) & tt["eligible"]]
    actual = _days(complete, "target_kw")
    pred = _days(complete, "pred_q")
    per_day = []
    for d in actual:
        r = scheduling.evaluate_day(pred[d], actual[d], scenario)
        per_day.append({"date": str(pd.Timestamp(d).date()), "recommended_start": r["recommended_start"],
                        "improvement_kw": r["improvement_kw"], "outcome": r["outcome"]})
    per_day = pd.DataFrame(per_day)
    imps = per_day["improvement_kw"].to_numpy()
    lo, hi = metrics.bootstrap_mean_ci(imps)
    tol = config.TIE_TOLERANCE_KW
    summary = {
        "note": "Exploratory; quantile chosen on validation by scheduling improvement.",
        "model": "HistGradientBoostingRegressor(loss='quantile', max_iter=300, learning_rate=0.05)",
        "tuning_on_validation": tuning,
        "selected_quantile": q_star,
        "test_mean_improvement_kw": float(imps.mean()),
        "test_ci95_low_kw": lo, "test_ci95_high_kw": hi,
        "test_p_value": bootstrap_p(imps),
        "days_improved": int((imps > tol).sum()),
        "days_unchanged": int((np.abs(imps) <= tol).sum()),
        "days_worsened": int((imps < -tol).sum()),
        "test_coverage_of_quantile": float(np.mean(ev["target_kw"] <= ev["pred_q"])),
        "median_model_test_mae_kw": metrics.mae(ev["target_kw"], ev["pred_median"]),
        "n_days": int(len(imps)),
    }
    return summary, per_day
