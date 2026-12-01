"""End-to-end experiment: data -> features -> models -> metrics -> scheduling.

Run with ``python -m gridpredict run``. Everything the slides and the
portal text quote is written to ``outputs/`` by this module.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from . import __version__, config, data, extensions, features, flexibility, metrics, models, scheduling, split
from .config import ApplianceScenario

MAIN = list(config.METHODS)                     # pre-declared comparison
BENCH = list(config.BENCHMARKS)                 # retrospective 7-day benchmarks (v1.2)
ALL_FORECASTERS = MAIN + BENCH + ["random_forest_plus"]  # + exploratory extension


def _log(msg: str) -> None:
    print(f"[gridpredict] {msg}", flush=True)


def _write_json(name: str, obj) -> None:
    path = config.OUTPUT_DIR / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n",
                    encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------ helpers
def day_arrays(rows: pd.DataFrame, day, column: str) -> np.ndarray:
    values = rows.loc[rows["date"] == day].sort_index()[column].to_numpy(dtype=float)
    if values.shape != (24,):
        raise ValueError(f"{day}: expected 24 values for {column}")
    return values


def test_day_status(test: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day of the test period, separating two questions.

    * forecastable: all 24 forecasts exist (every input known at midnight);
    * scorable ("complete"): additionally all 24 measurements exist, so the
      day's MAE, peak and schedule outcome can be scored.
    """
    g = test.groupby("date")
    out = pd.DataFrame({
        "n_hours": g.size(),
        "n_forecast_hours": g["features_complete"].sum(),
        "n_measured_hours": g["target_kw"].count(),
        "n_eligible_hours": g["eligible"].sum(),
        "n_missing_lag_24h": g["lag_24h"].apply(lambda v: int(v.isna().sum())),
        "n_missing_lag_168h": g["lag_168h"].apply(lambda v: int(v.isna().sum())),
        "n_missing_same_hour_7d": g["mean_same_hour_7d"].apply(lambda v: int(v.isna().sum())),
    }).astype(int)
    out["status"] = np.where(out["n_eligible_hours"] == 24, "complete",
                             np.where(out["n_forecast_hours"] == 24, "forecast_only", "insufficient_history"))
    out.index = [str(pd.Timestamp(d).date()) for d in out.index]
    return out.rename_axis("date").reset_index()


def breakdown(g: pd.DataFrame, start_col: str, imp_col: str, fixed: int) -> dict:
    """How a policy's moves relate to hindsight opportunity (counts sum to their denominators)."""
    tol = config.TIE_TOLERANCE_KW

    def counts(imps) -> dict:
        imps = np.asarray(imps, dtype=float)
        return {"improved": int((imps > tol).sum()), "unchanged": int((np.abs(imps) <= tol).sum()),
                "worsened": int((imps < -tol).sum()), "n": int(len(imps))}

    opp = g["opportunity"].astype(bool)
    moved = g[start_col] != fixed
    return {
        "n_days": int(len(g)),
        "opportunity_days": int(opp.sum()),
        "no_opportunity_days": int((~opp).sum()),
        "on_opportunity_days": counts(g.loc[opp, imp_col]),
        "on_no_opportunity_days": counts(g.loc[~opp, imp_col]),
        "moved_days": int(moved.sum()),
        "kept_usual_days": int((~moved).sum()),
        "when_moved": counts(g.loc[moved, imp_col]),
        "mean_improvement_kw": float(g[imp_col].mean()),
    }


def score_days(test: pd.DataFrame, days, methods, scenario: ApplianceScenario) -> pd.DataFrame:
    """One row per (complete day, method): peak-hour hit, daily MAE, schedule outcome.

    The schedule columns follow the published rule (earliest start on ties);
    the ``household_*`` columns follow the household rule (keep the usual
    start on ties). Both decide from the forecast only.
    """
    records = []
    for day in days:
        rows = test.loc[test["date"] == day].sort_index()
        actual = rows["target_kw"].to_numpy(dtype=float)
        for m in methods:
            pred = rows[f"pred_{m}"].to_numpy(dtype=float)
            rec = {
                "date": str(pd.Timestamp(day).date()),
                "method": m,
                "daily_mae_kw": metrics.mae(actual, pred),
                "predicted_peak_hour": metrics.peak_hour(pred),
                "actual_peak_hour": metrics.peak_hour(actual),
                "peak_hour_hit": metrics.peak_hit(pred, actual),
                "predicted_peak_kw": float(pred.max()),
                "actual_peak_kw": float(actual.max()),
            }
            rec.update(scheduling.evaluate_day(pred, actual, scenario))
            hh = scheduling.evaluate_day(pred, actual, scenario, policy="household")
            rec.update({"household_start": hh["recommended_start"],
                        "household_improvement_kw": hh["improvement_kw"],
                        "household_outcome": hh["outcome"],
                        "household_moved": hh["recommended_start"] != scenario.fixed_start})
            records.append(rec)
    return pd.DataFrame(records)


def summarise_schedule(daily: pd.DataFrame) -> dict:
    out = {}
    for m, g in daily.groupby("method", sort=False):
        counts = g["outcome"].value_counts()
        n = len(g)
        oracle_total = g["oracle_improvement_kw"].sum()
        out[m] = {
            "n_days": int(n),
            "mean_improvement_kw": float(g["improvement_kw"].mean()),
            "median_improvement_kw": float(g["improvement_kw"].median()),
            "max_improvement_kw": float(g["improvement_kw"].max()),
            "min_improvement_kw": float(g["improvement_kw"].min()),
            "days_improved": int(counts.get("improved", 0)),
            "days_unchanged": int(counts.get("unchanged", 0)),
            "days_worsened": int(counts.get("worsened", 0)),
            "pct_improved": float(100 * counts.get("improved", 0) / n),
            "pct_unchanged": float(100 * counts.get("unchanged", 0) / n),
            "pct_worsened": float(100 * counts.get("worsened", 0) / n),
            "mean_actual_peak_fixed_kw": float(g["actual_peak_fixed_kw"].mean()),
            "mean_actual_peak_recommended_kw": float(g["actual_peak_recommended_kw"].mean()),
            "mean_oracle_improvement_kw": float(g["oracle_improvement_kw"].mean()),
            "share_of_oracle_improvement": float(g["improvement_kw"].sum() / oracle_total)
            if oracle_total > 0 else float("nan"),
            "days_recommended_equals_fixed": int((g["recommended_start"] == g["fixed_start"]).sum()),
            "days_forecast_all_starts_equal": int(g["forecast_all_starts_equal"].sum()),
            "days_actual_all_starts_equal": int(g["actual_all_starts_equal"].sum()),
            "recommended_start_counts": {int(k): int(v) for k, v in
                                         g["recommended_start"].value_counts().sort_index().items()},
            "added_energy_kwh_values": sorted(set(np.round(
                pd.concat([g["added_energy_recommended_kwh"], g["added_energy_fixed_kwh"]]), 9))),
            "published_breakdown": breakdown(g, "recommended_start", "improvement_kw", int(g["fixed_start"].iloc[0])),
            "household_breakdown": breakdown(g, "household_start", "household_improvement_kw",
                                             int(g["fixed_start"].iloc[0])),
        }
    return out


def _round(obj, nd=4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


# ------------------------------------------------------------------ main run
def run() -> dict:
    started = time.time()
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    scenario = config.DEFAULT_SCENARIO
    assert scenario.valid_starts == list(range(10, 17)), scenario.valid_starts

    # 1 ---------------------------------------------------------- data
    download_report = data.download_dataset()     # raises unless the SHA-256 matches
    _log(f"dataset: {download_report['path']} (sha256 verified)")
    minutes, raw_report = data.load_minutes()
    hourly, hourly_report = data.to_hourly(minutes)
    data.save_hourly(hourly)
    del minutes
    hourly = data.load_hourly()   # model from the saved file, exactly as `verify` does
    _log(f"raw rows {raw_report['raw_rows']:,}; valid hourly targets {hourly_report['valid_hourly_targets']:,}")

    # 2 ---------------------------------------------------------- features + split
    table = features.build_feature_table(hourly)
    table, split_info = split.chronological_split(table)
    split.assert_no_overlap(table)
    for name in ("train", "validation", "test"):
        s = split_info[name]
        _log(f"{name:<10} {s['first_date']} .. {s['last_date']}  eligible hours {s['eligible_hours']:,}"
             f"  complete days {s['complete_days']}")
    eligible = table[table["eligible"]]
    train = eligible[eligible["split"] == "train"]
    val = eligible[eligible["split"] == "validation"]

    # 3 ---------------------------------------------------------- validation / selection
    selection = models.select_depth(train, val)
    depth = selection["selected_depth"]
    selection_plus = models.select_depth(train, val, config.EXTENDED_FEATURES)
    depth_plus = selection_plus["selected_depth"]
    _log(f"validation MAE by depth: {selection['candidates']} -> depth {depth}")

    rf_train_only = models.fit_forest(train, depth)
    val_pred_rf = models.predict_forest(rf_train_only, val)
    halfwidths = models.conformal_halfwidths(
        pd.Series(val["target_kw"].to_numpy() - val_pred_rf, index=val.index),
        val["hour"], config.INTERVAL_LEVEL)
    validation_report = {
        "selection_metric": "validation MAE (kW)",
        "random_forest": selection,
        "random_forest_plus": selection_plus,
        "baselines_validation_mae_kw": {
            "previous_day": metrics.mae(val["target_kw"], models.previous_day(val)),
            "previous_week": metrics.mae(val["target_kw"], models.previous_week(val)),
        },
        "refit_on_train_plus_validation": config.REFIT_ON_TRAIN_PLUS_VALIDATION,
        "conformal_level": config.INTERVAL_LEVEL,
        "conformal_halfwidth_kw_by_hour": halfwidths,
        "validation_rows": int(len(val)),
    }

    # 4 ---------------------------------------------------------- final models (frozen)
    fit_rows = pd.concat([train, val]) if config.REFIT_ON_TRAIN_PLUS_VALIDATION else train
    rf_final = models.fit_forest(fit_rows, depth)
    rf_plus = models.fit_forest(fit_rows, depth_plus, config.EXTENDED_FEATURES)
    _log(f"final forest fitted on {len(fit_rows):,} rows (train{' + validation' if config.REFIT_ON_TRAIN_PLUS_VALIDATION else ''})")

    # 5 ---------------------------------------------------------- test predictions
    test = table[table["split"] == "test"].copy()
    ok = test["features_complete"]
    for name, forecaster in models.NAIVE.items():
        test[f"pred_{name}"] = forecaster(test)
    for col, model in (("pred_random_forest", rf_final), ("pred_random_forest_plus", rf_plus),
                       ("pred_random_forest_train_only", rf_train_only)):
        test[col] = np.nan
        test.loc[ok, col] = models.predict_forest(model, test[ok])
    hw = test["hour"].map(halfwidths)
    test["pi_low_kw"] = (test["pred_random_forest"] - hw).clip(lower=0)
    test["pi_high_kw"] = test["pred_random_forest"] + hw
    days = features.complete_days(test)
    test["complete_day"] = test["date"].isin(days)
    day_status = test_day_status(test)

    # 6 ---------------------------------------------------------- forecast metrics
    ev = test[test["eligible"]]
    on_complete = ev[ev["complete_day"]]
    forecast_metrics = {}
    for m in ALL_FORECASTERS + ["random_forest_train_only"]:
        err = ev["target_kw"] - ev[f"pred_{m}"]
        forecast_metrics[m] = {
            "mae_kw": float(err.abs().mean()),
            "mean_error_kw": float(err.mean()),
            "rmse_kw": float(np.sqrt((err ** 2).mean())),
            "mae_on_complete_days_kw": metrics.mae(on_complete["target_kw"], on_complete[f"pred_{m}"]),
        }
    coverage = {
        "test_hours_on_index": int(len(test)),
        "test_hours_with_valid_target": int(test["target_kw"].notna().sum()),
        "eligible_test_hours": int(len(ev)),
        "eligible_share_of_index": float(len(ev) / len(test)),
        "eligible_share_of_valid_targets": float(len(ev) / test["target_kw"].notna().sum()),
        "complete_test_days": int(len(days)),
        "test_calendar_days": int(test["date"].nunique()),
        "forecastable_test_days": int((day_status["n_forecast_hours"] == 24).sum()),
        "forecast_only_test_days": int((day_status["status"] == "forecast_only").sum()),
        "insufficient_history_test_days": int((day_status["status"] == "insufficient_history").sum()),
        "identical_timestamps_for_all_methods": bool(
            ev[[f"pred_{m}" for m in ALL_FORECASTERS]].notna().all().all()),
    }

    daily = score_days(test, days, ALL_FORECASTERS, scenario)
    for m in ALL_FORECASTERS:
        g = daily[daily["method"] == m]
        forecast_metrics[m].update({
            "peak_hour_hits": int(g["peak_hour_hit"].sum()),
            "peak_hour_days": int(len(g)),
            "peak_hour_hit_rate_pct": float(100 * g["peak_hour_hit"].mean()),
            "exact_peak_hour_rate_pct": float(100 * (g["predicted_peak_hour"] == g["actual_peak_hour"]).mean()),
            "peak_magnitude_mae_kw": float((g["predicted_peak_kw"] - g["actual_peak_kw"]).abs().mean()),
        })
    best_main = min(MAIN, key=lambda m: forecast_metrics[m]["mae_kw"])
    best_baseline = min(["previous_day", "previous_week"], key=lambda m: forecast_metrics[m]["mae_kw"])
    covered = (ev["target_kw"] >= ev["pi_low_kw"]) & (ev["target_kw"] <= ev["pi_high_kw"])
    interval_report = {
        "nominal_level": config.INTERVAL_LEVEL,
        "empirical_test_coverage": float(covered.mean()),
        "mean_width_kw": float((ev["pi_high_kw"] - ev["pi_low_kw"]).mean()),
    }
    _log("test MAE: " + ", ".join(f"{m} {forecast_metrics[m]['mae_kw']:.4f}" for m in ALL_FORECASTERS))

    # 7 ---------------------------------------------------------- uncertainty (bootstrap by day)
    per_day = metrics.daily_frame(ev, ALL_FORECASTERS)
    boot = {}
    for other in ["previous_day", "previous_week"]:
        boot[f"mae_diff_random_forest_minus_{other}_kw"] = metrics.bootstrap_days(
            per_day, lambda d, o=other: (d["abs_err_random_forest"].sum() - d[f"abs_err_{o}"].sum())
            / d["n_hours"].sum())
    # retrospective benchmarks (v1.2): same hours, same day-level resampling
    pairs = [("random_forest", "same_hour_median_7d"), ("random_forest", "same_hour_mean_7d"),
             ("same_hour_median_7d", "previous_day")]
    for a, o in pairs:
        boot[f"mae_diff_{a}_minus_{o}_kw"] = metrics.bootstrap_days(
            per_day, lambda d, a=a, o=o: (d[f"abs_err_{a}"].sum() - d[f"abs_err_{o}"].sum()) / d["n_hours"].sum())
    boot["mae_diff_random_forest_plus_minus_random_forest_kw"] = metrics.bootstrap_days(
        per_day, lambda d: (d["abs_err_random_forest_plus"].sum() - d["abs_err_random_forest"].sum())
        / d["n_hours"].sum())
    rf_daily = daily[daily["method"] == "random_forest"].set_index("date")
    boot["mean_schedule_improvement_random_forest_kw"] = metrics.bootstrap_days(
        rf_daily[["improvement_kw"]], lambda d: d["improvement_kw"].mean())
    for other in ["previous_day", "previous_week"]:
        hits = pd.DataFrame({
            "rf": rf_daily["peak_hour_hit"].astype(float),
            "other": daily[daily["method"] == other].set_index("date")["peak_hour_hit"].astype(float),
        })
        boot[f"hit_rate_diff_random_forest_minus_{other}_pct"] = metrics.bootstrap_days(
            hits, lambda d: 100 * (d["rf"].mean() - d["other"].mean()))

    # 8 ---------------------------------------------------------- scheduling summary
    schedule_summary = summarise_schedule(daily)
    rf_s = schedule_summary["random_forest"]
    _log(f"schedule (RF): mean improvement {rf_s['mean_improvement_kw']:.4f} kW; improved "
         f"{rf_s['days_improved']}/unchanged {rf_s['days_unchanged']}/worsened {rf_s['days_worsened']}")

    # every alternative fixed start, same recommendations
    actual_by_day = {d: day_arrays(test, d, "target_kw") for d in days}
    pred_by_day = {m: {d: day_arrays(test, d, f"pred_{m}") for d in days} for m in ALL_FORECASTERS}
    fixed_rows = []
    for fixed in scenario.valid_starts:
        sc = replace(scenario, fixed_start=fixed)
        imps = np.array([scheduling.evaluate_day(pred_by_day["random_forest"][d], actual_by_day[d], sc)
                         ["improvement_kw"] for d in days])
        fixed_rows.append({
            "fixed_start": fixed,
            "mean_improvement_kw": imps.mean(),
            "days_improved": int((imps > config.TIE_TOLERANCE_KW).sum()),
            "days_unchanged": int((np.abs(imps) <= config.TIE_TOLERANCE_KW).sum()),
            "days_worsened": int((imps < -config.TIE_TOLERANCE_KW).sum()),
            "mean_actual_peak_fixed_kw": float(np.mean([scheduling.peak_with_appliance(
                actual_by_day[d], fixed, sc) for d in days])),
        })
    fixed_table = pd.DataFrame(fixed_rows)

    # sensitivity: other appliances / windows (exploratory, defaults stay fixed)
    sens_rows = []
    grid = [ApplianceScenario(power_kw=p, duration_h=d, window_start=10, window_end=18,
                              fixed_start=18 - d) for p in (0.5, 1.0, 2.0, 3.0) for d in (1, 2, 3)]
    grid += [ApplianceScenario(power_kw=p, duration_h=2, window_start=18, window_end=24,
                               fixed_start=18) for p in (1.0, 2.0)]
    for sc in grid:
        for m in ("random_forest", "previous_day"):
            res = [scheduling.evaluate_day(pred_by_day[m][d], actual_by_day[d], sc) for d in days]
            imps = np.array([r["improvement_kw"] for r in res])
            orc = np.array([r["oracle_improvement_kw"] for r in res])
            sens_rows.append({
                "power_kw": sc.power_kw, "duration_h": sc.duration_h,
                "window": f"{sc.window_start:02d}-{sc.window_end:02d}", "fixed_start": sc.fixed_start,
                "method": m, "mean_improvement_kw": imps.mean(),
                "ci95_low_kw": metrics.bootstrap_mean_ci(imps)[0],
                "ci95_high_kw": metrics.bootstrap_mean_ci(imps)[1],
                "p_bootstrap": extensions.bootstrap_p(imps),
                "pct_improved": 100 * (imps > config.TIE_TOLERANCE_KW).mean(),
                "pct_worsened": 100 * (imps < -config.TIE_TOLERANCE_KW).mean(),
                "oracle_mean_improvement_kw": orc.mean(),
                "share_of_oracle": imps.sum() / orc.sum() if orc.sum() > 0 else np.nan,
                "is_default": sc == scenario,
            })
    sensitivity = pd.DataFrame(sens_rows)
    # 28 scenario x method comparisons were tried: correct for multiple testing.
    sensitivity["p_holm"] = extensions.holm(sensitivity["p_bootstrap"])

    # 8b --------------------------------------------------------- decision rules (exploratory)
    # Parameters come from the validation period only, using the forest that
    # was fitted on train only (so validation errors are out-of-sample).
    val_all = table[table["split"] == "validation"].copy()
    okv = val_all["features_complete"]
    val_all["pred_rf_train_only"] = np.nan
    val_all.loc[okv, "pred_rf_train_only"] = models.predict_forest(rf_train_only, val_all[okv])
    val_days = features.complete_days(val_all)
    val_actual = {d: day_arrays(val_all, d, "target_kw") for d in val_days}
    val_pred = {d: day_arrays(val_all, d, "pred_rf_train_only") for d in val_days}
    residual_days = np.array([val_actual[d] - val_pred[d] for d in val_days])
    tuning = []
    for delta in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        imps = [scheduling.outcome_for_start(val_actual[d], scheduling.threshold_start(
            val_pred[d], scenario, delta), scenario) for d in val_days]
        tuning.append({"delta_kw": delta, "validation_mean_improvement_kw": float(np.mean(imps))})
    best_delta = max(tuning, key=lambda r: (round(r["validation_mean_improvement_kw"], 9),
                                            -r["delta_kw"]))["delta_kw"]
    val_default = float(np.mean([scheduling.outcome_for_start(
        val_actual[d], scheduling.best_start(val_pred[d], scenario)[0], scenario) for d in val_days]))
    rules = {
        "default_rule": lambda d: scheduling.best_start(pred_by_day["random_forest"][d], scenario)[0],
        "threshold_rule": lambda d: scheduling.threshold_start(pred_by_day["random_forest"][d],
                                                               scenario, best_delta),
        "scenario_rule": lambda d: scheduling.scenario_start(pred_by_day["random_forest"][d],
                                                             residual_days, scenario),
        "oracle": lambda d: scheduling.best_start(actual_by_day[d], scenario)[0],
    }
    rule_rows, rule_summary = [], {}
    for name, rule in rules.items():
        starts = [rule(d) for d in days]
        imps = np.array([scheduling.outcome_for_start(actual_by_day[d], s, scenario)
                         for d, s in zip(days, starts, strict=True)])
        for d, s_, i_ in zip(days, starts, imps, strict=True):
            rule_rows.append({"date": str(pd.Timestamp(d).date()), "rule": name, "start": s_,
                              "improvement_kw": i_, "outcome": scheduling.classify(i_)})
        rule_summary[name] = {
            "mean_improvement_kw": float(imps.mean()),
            "days_improved": int((imps > config.TIE_TOLERANCE_KW).sum()),
            "days_unchanged": int((np.abs(imps) <= config.TIE_TOLERANCE_KW).sum()),
            "days_worsened": int((imps < -config.TIE_TOLERANCE_KW).sum()),
            "days_moved_from_fixed": int(sum(s != scenario.fixed_start for s in starts)),
            "bootstrap": metrics.bootstrap_days(pd.DataFrame({"i": imps}), lambda x: x["i"].mean()),
        }
    decision_rules = {
        "note": "Exploratory: designed after the pre-declared result; parameters chosen on validation only.",
        "threshold_tuning_on_validation": tuning,
        "validation_mean_improvement_default_rule_kw": val_default,
        "selected_delta_kw": best_delta,
        "residual_scenario_days_from_validation": int(len(residual_days)),
        "test": rule_summary,
    }
    _log("decision rules (test mean improvement kW): " + ", ".join(
        f"{k} {v['mean_improvement_kw']:.4f}" for k, v in rule_summary.items()))

    # household rule (v1.2): bootstrap of its mean change vs the usual start
    boot["mean_schedule_improvement_household_random_forest_kw"] = metrics.bootstrap_days(
        rf_daily[["household_improvement_kw"]], lambda d: d["household_improvement_kw"].mean())

    # 8d --------------------------------------------------------- evening timer comparator (exploratory)
    # The "timer" is the fixed evening start with the lowest mean realised peak
    # on complete *validation* days. Test days are only used for the final score.
    evening_timer = {}
    for power in (1.0, 2.0):
        sc_e = ApplianceScenario(power_kw=power, duration_h=2, window_start=config.EVENING_WINDOW[0],
                                 window_end=config.EVENING_WINDOW[1], fixed_start=config.EVENING_WINDOW[0])
        val_peaks = {s: float(np.mean([scheduling.peak_with_appliance(val_actual[d], s, sc_e) for d in val_days]))
                     for s in sc_e.valid_starts}
        lowest = min(val_peaks.values())
        timer = min(s for s, v in val_peaks.items() if v <= lowest + config.TIE_TOLERANCE_KW)
        entry = {"validation_days": int(len(val_days)), "validation_mean_peak_by_start_kw": val_peaks,
                 "timer_start": int(timer), "usual_start": sc_e.fixed_start, "n_test_days": int(len(days))}
        for policy in config.POLICIES:
            starts = {d: scheduling.policy_start(pred_by_day["random_forest"][d], sc_e, policy) for d in days}
            entry[policy] = {}
            for label, ref in (("vs_usual", sc_e.fixed_start), ("vs_timer", timer)):
                imps = np.array([scheduling.peak_with_appliance(actual_by_day[d], ref, sc_e)
                                 - scheduling.peak_with_appliance(actual_by_day[d], starts[d], sc_e) for d in days])
                lo, hi = metrics.bootstrap_mean_ci(imps)
                entry[policy][label] = {
                    "reference_start": int(ref), "mean_improvement_kw": float(imps.mean()),
                    "ci95_low_kw": lo, "ci95_high_kw": hi, "p_bootstrap": extensions.bootstrap_p(imps),
                    "days_improved": int((imps > config.TIE_TOLERANCE_KW).sum()),
                    "days_unchanged": int((np.abs(imps) <= config.TIE_TOLERANCE_KW).sum()),
                    "days_worsened": int((imps < -config.TIE_TOLERANCE_KW).sum()),
                }
        timer_vs_usual = np.array([scheduling.peak_with_appliance(actual_by_day[d], sc_e.fixed_start, sc_e)
                                   - scheduling.peak_with_appliance(actual_by_day[d], timer, sc_e) for d in days])
        entry["timer_vs_usual_mean_kw"] = float(timer_vs_usual.mean())
        evening_timer[str(power)] = entry
    e1 = evening_timer["1.0"]["published"]
    _log(f"evening timer (validation): {evening_timer['1.0']['timer_start']}:00; RF vs 18:00 "
         f"{e1['vs_usual']['mean_improvement_kw']:.4f}, vs timer {e1['vs_timer']['mean_improvement_kw']:.4f} kW")

    # 8c --------------------------------------------------------- robustness (exploratory)
    wf = extensions.walk_forward(table, depth, scenario)
    wf_summary = extensions.summarise_walk_forward(wf)
    _log(f"walk-forward: {wf_summary['n_folds']} quarters; RF beats previous day in "
         f"{wf_summary['folds_rf_beats_previous_day']}; pooled schedule gain RF "
         f"{wf_summary['pooled_schedule_improvement_rf_kw']:.4f} kW")
    quantile_summary, quantile_days = extensions.quantile_scheduling(
        train, val_all, test, fit_rows, scenario)
    _log(f"quantile scheduling: q={quantile_summary['selected_quantile']} -> test mean "
         f"{quantile_summary['test_mean_improvement_kw']:.4f} kW")

    # 9 ---------------------------------------------------------- error analysis
    err_hour = ev.groupby("hour").apply(
        lambda g: pd.Series({m: (g["target_kw"] - g[f"pred_{m}"]).abs().mean() for m in ALL_FORECASTERS}),
        include_groups=False)
    err_month = ev.groupby(ev["date"].dt.to_period("M").astype(str)).apply(
        lambda g: pd.Series({**{m: (g["target_kw"] - g[f"pred_{m}"]).abs().mean() for m in ALL_FORECASTERS},
                             "n_hours": len(g)}), include_groups=False)
    perm = permutation_importance(
        rf_train_only, val[config.FEATURES].to_numpy(dtype=float), val["target_kw"].to_numpy(),
        scoring="neg_mean_absolute_error", n_repeats=10, random_state=config.SEED, n_jobs=-1)
    importance = pd.DataFrame({
        "feature": config.FEATURES,
        "permutation_mae_increase_kw": perm.importances_mean,
        "permutation_std_kw": perm.importances_std,
        "impurity_importance": rf_final.feature_importances_,
    }).sort_values("permutation_mae_increase_kw", ascending=False)

    # 10 --------------------------------------------------------- demo day + example week
    demo_day = pd.Timestamp(days[0])
    week_end = demo_day - pd.Timedelta(days=1)
    in_week = (table["date"] > week_end - pd.Timedelta(days=7)) & (table["date"] <= week_end)
    week = table.loc[in_week, ["date", "hour", "target_kw"]].join(hourly["n_valid_minutes"])

    # 11 --------------------------------------------------------- save
    keep = ["date", "hour", "day_of_week", "month", "target_kw", "lag_24h", "lag_168h",
            "mean_same_hour_7d", "median_same_hour_7d", "n_valid_same_hour_7d", "is_holiday", "prev_day_mean",
            "last_known_kw", "features_complete", "eligible", "complete_day",
            "pred_previous_day", "pred_previous_week", "pred_same_hour_mean_7d", "pred_same_hour_median_7d",
            "pred_random_forest",
            "pred_random_forest_plus", "pred_random_forest_train_only", "pi_low_kw", "pi_high_kw"]
    out = test[keep].copy()
    out["date"] = out["date"].dt.date.astype(str)
    out.to_csv(config.OUTPUT_DIR / "predictions_test.csv", index_label="timestamp", float_format="%.6f")
    daily.to_csv(config.OUTPUT_DIR / "daily_test.csv", index=False, float_format="%.6f")
    day_status.to_csv(config.OUTPUT_DIR / "test_days.csv", index=False)
    fixed_table.to_csv(config.OUTPUT_DIR / "fixed_start_comparison.csv", index=False, float_format="%.6f")
    wf.to_csv(config.OUTPUT_DIR / "walk_forward.csv", index=False, float_format="%.6f")
    quantile_days.to_csv(config.OUTPUT_DIR / "quantile_scheduling_test.csv", index=False, float_format="%.6f")
    context_start = pd.Timestamp(split_info["test"]["first_date"]) - pd.Timedelta(days=8)
    hourly.loc[hourly.index >= context_start].to_csv(
        config.OUTPUT_DIR / "hourly_context.csv", float_format="%.6f")
    pd.DataFrame(rule_rows).to_csv(config.OUTPUT_DIR / "decision_rules_test.csv", index=False,
                                   float_format="%.6f")
    sensitivity.to_csv(config.OUTPUT_DIR / "sensitivity.csv", index=False, float_format="%.6f")
    err_hour.to_csv(config.OUTPUT_DIR / "error_by_hour.csv", float_format="%.6f")
    err_month.to_csv(config.OUTPUT_DIR / "error_by_month.csv", float_format="%.6f")
    importance.to_csv(config.OUTPUT_DIR / "feature_importance.csv", index=False, float_format="%.6f")
    w = week.copy()
    w["date"] = w["date"].dt.date.astype(str)
    w.to_csv(config.OUTPUT_DIR / "example_week.csv", index_label="timestamp", float_format="%.6f")
    weekend = hourly.index.day_of_week >= 5
    profile = pd.DataFrame({
        "weekday_kw": hourly.loc[~weekend, "power_kw"].groupby(hourly.index[~weekend].hour).mean(),
        "weekend_kw": hourly.loc[weekend, "power_kw"].groupby(hourly.index[weekend].hour).mean(),
    }).rename_axis("hour")
    profile.to_csv(config.OUTPUT_DIR / "hourly_profile.csv", float_format="%.6f")
    monthly_cov = hourly["power_kw"].notna().groupby(hourly.index.to_period("M").astype(str)).mean()
    monthly_cov.rename("valid_share").to_csv(config.OUTPUT_DIR / "monthly_coverage.csv", float_format="%.6f")

    _write_json("data_quality.json", {"download": download_report, "raw": raw_report,
                                      "hourly": hourly_report,
                                      "rules": {"minutes_per_valid_hour": config.MINUTES_PER_HOUR,
                                                "mean7_min_valid_days": config.MEAN7_MIN_VALID}})
    _write_json("splits.json", split_info)
    _write_json("validation.json", _round(validation_report, 6))

    flex_summary, flex_daily = flexibility.evaluate(out)
    flex_daily.to_csv(config.OUTPUT_DIR / "flexibility_test.csv", index=False, float_format="%.6f")

    results = {
        "flexibility_exploratory": flex_summary,
        "project": "GridPredict",
        "dataset": config.DATASET_CITATION,
        "forecast_issue_time": "00:00 of the target date; all 24 hours forecast together",
        "primary_method": config.PRIMARY_METHOD,
        "test_period": {"first_date": split_info["test"]["first_date"],
                        "last_date": split_info["test"]["last_date"]},
        "coverage": coverage,
        "forecast": forecast_metrics,
        "best_main_method_by_mae": best_main,
        "best_baseline_by_mae": best_baseline,
        "selected_depth": depth,
        "selected_depth_plus": depth_plus,
        "interval": interval_report,
        "bootstrap": boot,
        "scenario": {**asdict(scenario), "valid_starts": scenario.valid_starts,
                     "energy_kwh": scenario.energy_kwh},
        "scheduling": schedule_summary,
        "decision_rules": decision_rules,
        "household_policy": {
            "note": ("Household-facing advice (v1.2): keep the usual start when it ties for the lowest forecast "
                     "peak. Requests are simulated; the dataset records no household acceptance or refusal."),
            "random_forest": schedule_summary["random_forest"]["household_breakdown"],
            "bootstrap": boot["mean_schedule_improvement_household_random_forest_kw"],
        },
        "evening_timer_exploratory": evening_timer,
        "walk_forward": wf_summary,
        "quantile_scheduling": quantile_summary,
        "sensitivity_multiple_testing": {
            "n_comparisons": int(len(sensitivity)),
            "significant_after_holm": sensitivity.loc[sensitivity["p_holm"] < 0.05,
                                                      ["power_kw", "duration_h", "window", "method",
                                                       "mean_improvement_kw", "p_holm"]].to_dict("records"),
        },
        "evening_window_exploratory": {
            str(r["power_kw"]): {k: r[k] for k in ("mean_improvement_kw", "ci95_low_kw", "ci95_high_kw", "p_bootstrap",
                                                   "pct_improved", "pct_worsened", "oracle_mean_improvement_kw",
                                                   "share_of_oracle", "p_holm")}
            for r in sensitivity.to_dict("records") if r["window"] == "18-24" and r["method"] == "random_forest"},
        "default_demo_date": str(demo_day.date()),
        "tie_tolerance_kw": config.TIE_TOLERANCE_KW,
        "peak_hit_window_h": config.PEAK_HIT_WINDOW_H,
    }
    _write_json("metrics.json", _round(results, 6))
    write_results_table(results)

    _write_json("run_manifest.json", {
        "gridpredict_version": __version__,
        "run_seconds": round(time.time() - started, 1),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "seed": config.SEED, "n_trees": config.N_TREES, "candidate_depths": list(config.CANDIDATE_DEPTHS),
        "data_sha256": download_report["sha256"],
    })
    _log(f"done in {time.time() - started:.1f} s; outputs in {config.OUTPUT_DIR}")
    return results


RESULTS_ORDER = ["previous_day", "previous_week", "same_hour_mean_7d", "same_hour_median_7d",
                 "random_forest", "random_forest_plus"]


def write_results_table(results: dict) -> None:
    rows = []
    for m in RESULTS_ORDER:
        f = results["forecast"][m]
        s = results["scheduling"][m]
        rows.append({
            "Yöntem": config.METHOD_LABELS_TR[m],
            "Tür": config.METHOD_KIND_TR[m],
            "Saatlik MAE (kW)": round(f["mae_kw"], 3),
            "Tepe saati isabeti (%)": round(f["peak_hour_hit_rate_pct"], 1),
            "İsabet / gün": f"{f['peak_hour_hits']}/{f['peak_hour_days']}",
            "Ort. tepe düşüşü, yayımlanan kural (kW)": round(s["mean_improvement_kw"], 3),
            "İyileşen/aynı/kötüleşen gün": f"{s['days_improved']}/{s['days_unchanged']}/{s['days_worsened']}",
        })
    table = pd.DataFrame(rows)
    table.to_csv(config.OUTPUT_DIR / "results_table.csv", index=False)
    cov = results["coverage"]
    lines = [
        f"Test dönemi: {results['test_period']['first_date']} – {results['test_period']['last_date']}; "
        f"{cov['eligible_test_hours']} uygun saat, {cov['complete_test_days']} tam gün.",
        "",
        "| " + " | ".join(table.columns) + " |",
        "|" + "|".join("---" for _ in table.columns) + "|",
    ]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    lines += ["", "Önceden ilan edilen karşılaştırma: dünün aynı saati, geçen haftanın aynı saati ve Random Forest. "
              "Son 7 gün ortalaması ve medyanı v1.2'de, test sonuçları bilindikten sonra eklenen geriye dönük "
              "kıyaslardır; Random Forest+ yalnızca keşif amaçlıdır. Tüm yöntemler aynı saatlerde değerlendirildi."]
    (config.OUTPUT_DIR / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
