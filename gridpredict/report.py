"""Single source of every number quoted in the slides and Turkish texts.

``numbers()`` reads the saved outputs and returns Turkish-formatted strings,
each paired with the file and key it came from. The slides, the portal text
and the speaking script are all filled from this dictionary, and
``submission/sayilarin_kaynagi.md`` lists where each number comes from.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config
from .textfmt import saat_e, tr_date, tr_num


def tr_int(n: int) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def tr_dmy(day: str) -> str:
    d = pd.Timestamp(day)
    return f"{d.day:02d}.{d.month:02d}.{d.year}"


class Numbers(dict):
    """dict of key -> formatted string; ``sources`` maps key -> (file, path)."""

    def __init__(self):
        super().__init__()
        self.sources: dict[str, tuple[str, str]] = {}

    def add(self, key: str, value: str, file: str, path: str) -> None:
        self[key] = value
        self.sources[key] = (file, path)


def _read(name):
    return json.loads((config.OUTPUT_DIR / name).read_text(encoding="utf-8"))


def numbers() -> Numbers:
    q, sp, va, m = _read("data_quality.json"), _read("splits.json"), _read("validation.json"), _read("metrics.json")
    ver = _read("verification.json")
    daily = pd.read_csv(config.OUTPUT_DIR / "daily_test.csv")
    fixed = pd.read_csv(config.OUTPUT_DIR / "fixed_start_comparison.csv").set_index("fixed_start")
    prof = pd.read_csv(config.OUTPUT_DIR / "hourly_profile.csv").set_index("hour")
    N = Numbers()
    raw, hr = q["raw"], q["hourly"]
    N.add("raw_rows", tr_int(raw["raw_rows"]), "data_quality.json", "raw.raw_rows")
    N.add("missing_rows", tr_int(raw["rows_with_missing_marker"]), "data_quality.json", "raw.rows_with_missing_marker")
    nb = lambda t: t.replace(" ", "\u00a0")  # noqa: E731 - keep a date on one line
    N.add("first_ts", nb(tr_date(raw["first_timestamp"][:10], weekday=False)), "data_quality.json", "raw.first_timestamp")
    N.add("last_ts", nb(tr_date(raw["last_timestamp"][:10], weekday=False)), "data_quality.json", "raw.last_timestamp")
    N.add("valid_hours", tr_int(hr["valid_hourly_targets"]), "data_quality.json", "hourly.valid_hourly_targets")
    N.add("index_hours", tr_int(hr["hours_on_index"]), "data_quality.json", "hourly.hours_on_index")
    N.add("valid_share", tr_num(100 * hr["valid_hourly_targets"] / hr["hours_on_index"], 1),
          "data_quality.json", "hourly.valid_hourly_targets / hours_on_index")
    N.add("excluded_hours", tr_int(hr["excluded_hours_total"]), "data_quality.json", "hourly.excluded_hours_total")
    N.add("excluded_zero", tr_int(hr["excluded_hours_with_zero_valid_minutes"]), "data_quality.json",
          "hourly.excluded_hours_with_zero_valid_minutes")
    N.add("excluded_partial", tr_int(hr["excluded_hours_partially_valid"]), "data_quality.json",
          "hourly.excluded_hours_partially_valid")
    N.add("excluded_padding", tr_int(hr["excluded_hours_outside_recording_padding"]), "data_quality.json",
          "hourly.excluded_hours_outside_recording_padding")
    N.add("full_days", tr_int(hr["days_with_24_valid_hours"]), "data_quality.json", "hourly.days_with_24_valid_hours")
    N.add("max_minute_kw", tr_num(hr["max_minute_power_kw"], 2), "data_quality.json", "hourly.max_minute_power_kw")
    N.add("max_hour_kw", tr_num(hr["max_hourly_power_kw"], 2), "data_quality.json", "hourly.max_hourly_power_kw")
    N.add("mean_hour_kw", tr_num(hr["mean_hourly_power_kw"], 2), "data_quality.json", "hourly.mean_hourly_power_kw")

    for s in ("train", "validation", "test"):
        N.add(f"{s}_first", tr_dmy(sp[s]["first_date"]), "splits.json", f"{s}.first_date")
        N.add(f"{s}_last", tr_dmy(sp[s]["last_date"]), "splits.json", f"{s}.last_date")
        N.add(f"{s}_split_days", tr_int(sp[s]["days_with_eligible_rows"]), "splits.json", f"{s}.days_with_eligible_rows")
        N.add(f"{s}_hours", tr_int(sp[s]["eligible_hours"]), "splits.json", f"{s}.eligible_hours")
        N.add(f"{s}_pct", tr_num(100 * sp["fractions_of_usable_days"][s], 1), "splits.json", f"fractions_of_usable_days.{s}")
    N.add("test_first_long", tr_date(sp["test"]["first_date"], weekday=False), "splits.json", "test.first_date")
    N.add("test_last_long", tr_date(sp["test"]["last_date"], weekday=False), "splits.json", "test.last_date")

    cands = {c["max_depth"]: c["validation_mae_kw"] for c in va["random_forest"]["candidates"]}
    N.add("val_mae_d8", tr_num(cands[8], 3), "validation.json", "random_forest.candidates[depth=8]")
    N.add("val_mae_d16", tr_num(cands[16], 3), "validation.json", "random_forest.candidates[depth=16]")
    N.add("depth", str(va["random_forest"]["selected_depth"]), "validation.json", "random_forest.selected_depth")

    f, cov = m["forecast"], m["coverage"]
    N.add("test_hours", tr_int(cov["eligible_test_hours"]), "metrics.json", "coverage.eligible_test_hours")
    N.add("test_valid_hours", tr_int(cov["test_hours_with_valid_target"]), "metrics.json", "coverage.test_hours_with_valid_target")
    N.add("test_cov_pct", tr_num(100 * cov["eligible_share_of_valid_targets"], 1), "metrics.json",
          "coverage.eligible_share_of_valid_targets")
    N.add("test_days", tr_int(cov["complete_test_days"]), "metrics.json", "coverage.complete_test_days")
    N.add("test_cal_days", tr_int(cov["test_calendar_days"]), "metrics.json", "coverage.test_calendar_days")
    for k in ("previous_day", "previous_week", "random_forest", "random_forest_plus"):
        N.add(f"mae_{k}", tr_num(f[k]["mae_kw"], 3), "metrics.json", f"forecast.{k}.mae_kw")
        N.add(f"hit_{k}", tr_num(f[k]["peak_hour_hit_rate_pct"], 1), "metrics.json", f"forecast.{k}.peak_hour_hit_rate_pct")
        N.add(f"hits_{k}", str(f[k]["peak_hour_hits"]), "metrics.json", f"forecast.{k}.peak_hour_hits")
    N.add("mae_rf_complete", tr_num(f["random_forest"]["mae_on_complete_days_kw"], 3), "metrics.json",
          "forecast.random_forest.mae_on_complete_days_kw")
    N.add("mae_rf_train_only", tr_num(f["random_forest_train_only"]["mae_kw"], 3), "metrics.json",
          "forecast.random_forest_train_only.mae_kw")
    red = 100 * (1 - f["random_forest"]["mae_kw"] / f["previous_day"]["mae_kw"])
    N.add("mae_reduction_pct", tr_num(red, 0), "metrics.json", "1 - forecast.random_forest.mae_kw / forecast.previous_day.mae_kw")
    b = m["bootstrap"]
    bd = b["mae_diff_random_forest_minus_previous_day_kw"]
    N.add("mae_diff", tr_num(bd["estimate"], 3), "metrics.json", "bootstrap.mae_diff_random_forest_minus_previous_day_kw.estimate")
    N.add("mae_diff_lo", tr_num(bd["ci95_low"], 3), "metrics.json", "bootstrap.mae_diff_random_forest_minus_previous_day_kw.ci95_low")
    N.add("mae_diff_hi", tr_num(bd["ci95_high"], 3), "metrics.json", "bootstrap.mae_diff_random_forest_minus_previous_day_kw.ci95_high")
    bh = b["hit_rate_diff_random_forest_minus_previous_day_pct"]
    N.add("hit_diff_lo", tr_num(bh["ci95_low"], 1), "metrics.json", "bootstrap.hit_rate_diff_random_forest_minus_previous_day_pct.ci95_low")
    N.add("hit_diff_hi", tr_num(bh["ci95_high"], 1), "metrics.json", "bootstrap.hit_rate_diff_random_forest_minus_previous_day_pct.ci95_high")
    bp = b["mae_diff_random_forest_plus_minus_random_forest_kw"]
    N.add("plus_diff", tr_num(bp["estimate"], 3), "metrics.json", "bootstrap.mae_diff_random_forest_plus_minus_random_forest_kw.estimate")

    for k in ("previous_day", "random_forest"):
        g = daily[daily["method"] == k]
        bias = (g["predicted_peak_kw"] - g["actual_peak_kw"]).mean()
        N.add(f"peak_bias_{k}", tr_num(bias, 2), "daily_test.csv",
              f"mean(predicted_peak_kw - actual_peak_kw) where method={k}")
        N.add(f"peak_under_{k}", tr_num(abs(bias), 2), "daily_test.csv",
              f"abs(mean(predicted_peak_kw - actual_peak_kw)) where method={k}")
    N.add("interval_cov", tr_num(100 * m["interval"]["empirical_test_coverage"], 1), "metrics.json",
          "interval.empirical_test_coverage")

    sch = m["scheduling"]
    for k in ("previous_day", "previous_week", "random_forest"):
        s = sch[k]
        N.add(f"imp_{k}", tr_num(s["mean_improvement_kw"], 3), "metrics.json", f"scheduling.{k}.mean_improvement_kw")
        for o in ("improved", "unchanged", "worsened"):
            N.add(f"{o}_{k}", str(s[f"days_{o}"]), "metrics.json", f"scheduling.{k}.days_{o}")
    bi = b["mean_schedule_improvement_random_forest_kw"]
    N.add("imp_lo", tr_num(bi["ci95_low"], 3), "metrics.json", "bootstrap.mean_schedule_improvement_random_forest_kw.ci95_low")
    N.add("imp_hi", tr_num(bi["ci95_high"], 3), "metrics.json", "bootstrap.mean_schedule_improvement_random_forest_kw.ci95_high")
    dr = m["decision_rules"]
    o = dr["test"]["oracle"]
    N.add("oracle_imp", tr_num(o["mean_improvement_kw"], 3), "metrics.json", "decision_rules.test.oracle.mean_improvement_kw")
    N.add("oracle_days", str(o["days_improved"]), "metrics.json", "decision_rules.test.oracle.days_improved")
    N.add("thr_imp", tr_num(dr["test"]["threshold_rule"]["mean_improvement_kw"], 3), "metrics.json",
          "decision_rules.test.threshold_rule.mean_improvement_kw")
    N.add("thr_lo", tr_num(dr["test"]["threshold_rule"]["bootstrap"]["ci95_low"], 3), "metrics.json",
          "decision_rules.test.threshold_rule.bootstrap.ci95_low")
    N.add("thr_hi", tr_num(dr["test"]["threshold_rule"]["bootstrap"]["ci95_high"], 3), "metrics.json",
          "decision_rules.test.threshold_rule.bootstrap.ci95_high")
    N.add("scen_imp", tr_num(dr["test"]["scenario_rule"]["mean_improvement_kw"], 3), "metrics.json",
          "decision_rules.test.scenario_rule.mean_improvement_kw")
    N.add("val_default_imp", tr_num(dr["validation_mean_improvement_default_rule_kw"], 3), "metrics.json",
          "decision_rules.validation_mean_improvement_default_rule_kw")
    N.add("imp_vs_fixed10", tr_num(fixed.loc[10, "mean_improvement_kw"], 3), "fixed_start_comparison.csv",
          "mean_improvement_kw where fixed_start=10")
    N.add("profile_16_weekday", tr_num(prof.loc[16, "weekday_kw"], 2), "hourly_profile.csv", "weekday_kw at hour 16")
    N.add("profile_peak_weekday", tr_num(prof["weekday_kw"].max(), 2), "hourly_profile.csv", "max weekday_kw")

    ev = m["evening_window_exploratory"]["1.0"]
    N.add("eve_imp", tr_num(ev["mean_improvement_kw"], 3), "metrics.json", "evening_window_exploratory.1.0.mean_improvement_kw")
    N.add("eve_lo", tr_num(ev["ci95_low_kw"], 3), "metrics.json", "evening_window_exploratory.1.0.ci95_low_kw")
    N.add("eve_hi", tr_num(ev["ci95_high_kw"], 3), "metrics.json", "evening_window_exploratory.1.0.ci95_high_kw")
    N.add("eve_share", tr_num(100 * ev["share_of_oracle"], 0), "metrics.json", "evening_window_exploratory.1.0.share_of_oracle")

    N.add("eve_p_holm", tr_num(ev["p_holm"], 3), "metrics.json", "evening_window_exploratory.1.0.p_holm")
    ev2 = m["evening_window_exploratory"]["2.0"]
    N.add("eve2_imp", tr_num(ev2["mean_improvement_kw"], 3), "metrics.json", "evening_window_exploratory.2.0.mean_improvement_kw")
    N.add("eve2_p_holm", tr_num(ev2["p_holm"], 3), "metrics.json", "evening_window_exploratory.2.0.p_holm")
    sens = pd.read_csv(config.OUTPUT_DIR / "sensitivity.csv")
    pd_eve = sens[(sens["window"] == "18-24") & (sens["power_kw"] == 1.0) & (sens["method"] == "previous_day")].iloc[0]
    N.add("eve_pd_imp", tr_num(pd_eve["mean_improvement_kw"], 3), "sensitivity.csv",
          "mean_improvement_kw where window=18-24, power=1, method=previous_day")
    N.add("n_comparisons", str(m["sensitivity_multiple_testing"]["n_comparisons"]), "metrics.json",
          "sensitivity_multiple_testing.n_comparisons")
    wf = m["walk_forward"]
    N.add("wf_folds", str(wf["n_folds"]), "metrics.json", "walk_forward.n_folds")
    N.add("wf_rf_wins_pd", str(wf["folds_rf_beats_previous_day"]), "metrics.json", "walk_forward.folds_rf_beats_previous_day")
    N.add("wf_rf_wins_pw", str(wf["folds_rf_beats_previous_week"]), "metrics.json", "walk_forward.folds_rf_beats_previous_week")
    N.add("wf_mae_rf", tr_num(wf["pooled_mae_kw"]["random_forest"], 3), "metrics.json", "walk_forward.pooled_mae_kw.random_forest")
    N.add("wf_mae_pd", tr_num(wf["pooled_mae_kw"]["previous_day"], 3), "metrics.json", "walk_forward.pooled_mae_kw.previous_day")
    N.add("wf_sched_pos", str(wf["folds_rf_schedule_positive"]), "metrics.json", "walk_forward.folds_rf_schedule_positive")
    N.add("wf_sched_rf", tr_num(wf["pooled_schedule_improvement_rf_kw"], 3), "metrics.json",
          "walk_forward.pooled_schedule_improvement_rf_kw")
    N.add("wf_sched_oracle", tr_num(wf["pooled_schedule_improvement_oracle_kw"], 3), "metrics.json",
          "walk_forward.pooled_schedule_improvement_oracle_kw")
    N.add("wf_days", tr_int(wf["total_complete_days"]), "metrics.json", "walk_forward.total_complete_days")
    qs = m["quantile_scheduling"]
    N.add("q_sel", tr_num(qs["selected_quantile"], 1), "metrics.json", "quantile_scheduling.selected_quantile")
    N.add("q_imp", tr_num(qs["test_mean_improvement_kw"], 3), "metrics.json", "quantile_scheduling.test_mean_improvement_kw")
    N.add("q_p", tr_num(qs["test_p_value"], 2), "metrics.json", "quantile_scheduling.test_p_value")
    N.add("hgb_mae", tr_num(qs["median_model_test_mae_kw"], 3), "metrics.json", "quantile_scheduling.median_model_test_mae_kw")
    N.add("thr_p", tr_num(dr["test"]["threshold_rule"]["bootstrap"]["share_of_resamples_below_zero"], 2), "metrics.json",
          "decision_rules.test.threshold_rule.bootstrap.share_of_resamples_below_zero")

    demo = m["default_demo_date"]
    dd = daily[(daily["date"] == demo) & (daily["method"] == "random_forest")].iloc[0]
    N.add("demo_date", tr_date(demo), "metrics.json", "default_demo_date")
    N.add("demo_mae", tr_num(dd["daily_mae_kw"], 3), "daily_test.csv", f"daily_mae_kw date={demo} method=random_forest")
    N.add("demo_rec", f"{int(dd['recommended_start']):02d}.00", "daily_test.csv", f"recommended_start date={demo}")
    N.add("demo_imp", tr_num(dd["improvement_kw"], 3), "daily_test.csv", f"improvement_kw date={demo}")
    N.add("demo_peak_rec", tr_num(dd["actual_peak_recommended_kw"], 2), "daily_test.csv", f"actual_peak_recommended_kw date={demo}")
    N.add("demo_peak_fixed", tr_num(dd["actual_peak_fixed_kw"], 2), "daily_test.csv", f"actual_peak_fixed_kw date={demo}")

    # ---- v1.2: benchmarks, coverage, household rule, opportunities, evening timer
    for k in ("same_hour_median_7d", "same_hour_mean_7d"):
        N.add(f"mae_{k}", tr_num(f[k]["mae_kw"], 3), "metrics.json", f"forecast.{k}.mae_kw")
        N.add(f"mae5_{k}", tr_num(f[k]["mae_kw"], 5), "metrics.json", f"forecast.{k}.mae_kw")
        N.add(f"hit_{k}", tr_num(f[k]["peak_hour_hit_rate_pct"], 1), "metrics.json", f"forecast.{k}.peak_hour_hit_rate_pct")
    for k in ("previous_day", "random_forest"):
        N.add(f"mae5_{k}", tr_num(f[k]["mae_kw"], 5), "metrics.json", f"forecast.{k}.mae_kw")
    red_med = 100 * (1 - f["same_hour_median_7d"]["mae_kw"] / f["previous_day"]["mae_kw"])
    N.add("median_reduction_pct", tr_num(red_med, 0), "metrics.json",
          "1 - forecast.same_hour_median_7d.mae_kw / forecast.previous_day.mae_kw")
    bm = b["mae_diff_random_forest_minus_same_hour_median_7d_kw"]
    N.add("rf_vs_median_lo", tr_num(bm["ci95_low"], 3), "metrics.json",
          "bootstrap.mae_diff_random_forest_minus_same_hour_median_7d_kw.ci95_low")
    N.add("rf_vs_median_hi", tr_num(bm["ci95_high"], 3, signed=True), "metrics.json",
          "bootstrap.mae_diff_random_forest_minus_same_hour_median_7d_kw.ci95_high")
    N.add("rf_vs_median_abs", tr_num(abs(bm["estimate"]), 4), "metrics.json",
          "abs(bootstrap.mae_diff_random_forest_minus_same_hour_median_7d_kw.estimate)")
    bmp = b["mae_diff_same_hour_median_7d_minus_previous_day_kw"]
    N.add("median_vs_pd_lo", tr_num(bmp["ci95_low"], 3), "metrics.json",
          "bootstrap.mae_diff_same_hour_median_7d_minus_previous_day_kw.ci95_low")
    N.add("median_vs_pd_hi", tr_num(bmp["ci95_high"], 3), "metrics.json",
          "bootstrap.mae_diff_same_hour_median_7d_minus_previous_day_kw.ci95_high")
    N.add("fc_days", tr_int(cov["forecastable_test_days"]), "metrics.json", "coverage.forecastable_test_days")
    N.add("fc_only_days", tr_int(cov["forecast_only_test_days"]), "metrics.json", "coverage.forecast_only_test_days")
    N.add("no_fc_days", tr_int(cov["insufficient_history_test_days"]), "metrics.json",
          "coverage.insufficient_history_test_days")
    for pol, tag in (("published", "pub"), ("household", "hh")):
        br = m["scheduling"]["random_forest"][f"{pol}_breakdown"]
        base = f"scheduling.random_forest.{pol}_breakdown"
        N.add(f"{tag}_moved", str(br["moved_days"]), "metrics.json", f"{base}.moved_days")
        N.add(f"{tag}_kept", str(br["kept_usual_days"]), "metrics.json", f"{base}.kept_usual_days")
        for grp, g in (("opp", "on_opportunity_days"), ("noopp", "on_no_opportunity_days"), ("mv", "when_moved")):
            for o in ("improved", "unchanged", "worsened"):
                N.add(f"{tag}_{grp}_{o}", str(br[g][o]), "metrics.json", f"{base}.{g}.{o}")
        N.add(f"{tag}_imp", tr_num(br["mean_improvement_kw"], 3, signed=True), "metrics.json",
              f"{base}.mean_improvement_kw")
    N.add("opp_days", str(m["scheduling"]["random_forest"]["published_breakdown"]["opportunity_days"]), "metrics.json",
          "scheduling.random_forest.published_breakdown.opportunity_days")
    N.add("noopp_days", str(m["scheduling"]["random_forest"]["published_breakdown"]["no_opportunity_days"]),
          "metrics.json", "scheduling.random_forest.published_breakdown.no_opportunity_days")
    hb = m["household_policy"]["bootstrap"]
    N.add("hh_imp_lo", tr_num(hb["ci95_low"], 3), "metrics.json", "household_policy.bootstrap.ci95_low")
    N.add("hh_imp_hi", tr_num(hb["ci95_high"], 3, signed=True), "metrics.json", "household_policy.bootstrap.ci95_high")
    et = m["evening_timer_exploratory"]["1.0"]
    N.add("timer", f"{et['timer_start']:02d}.00", "metrics.json", "evening_timer_exploratory.1.0.timer_start")
    N.add("timer_e", saat_e(et["timer_start"]), "metrics.json", "evening_timer_exploratory.1.0.timer_start")
    N.add("timer_val_days", str(et["validation_days"]), "metrics.json", "evening_timer_exploratory.1.0.validation_days")
    vt = et["published"]["vs_timer"]
    N.add("eve_vs_timer", tr_num(vt["mean_improvement_kw"], 3), "metrics.json",
          "evening_timer_exploratory.1.0.published.vs_timer.mean_improvement_kw")
    N.add("eve_vs_timer_lo", tr_num(vt["ci95_low_kw"], 3), "metrics.json",
          "evening_timer_exploratory.1.0.published.vs_timer.ci95_low_kw")
    N.add("eve_vs_timer_hi", tr_num(vt["ci95_high_kw"], 3), "metrics.json",
          "evening_timer_exploratory.1.0.published.vs_timer.ci95_high_kw")
    N.add("interval_target", tr_num(100 * m["interval"]["nominal_level"], 0), "metrics.json", "interval.nominal_level")
    N.add("demo_peak_rec_minus_fixed", tr_num(dd["actual_peak_recommended_kw"] - dd["actual_peak_fixed_kw"], 2),
          "daily_test.csv", f"actual_peak_recommended_kw - actual_peak_fixed_kw date={demo}")
    N.add("demo_fc_peak", tr_num(dd["forecast_peak_fixed_kw"], 2), "daily_test.csv",
          f"forecast_peak_fixed_kw date={demo} method=random_forest")
    N.add("demo_fc_peak_moved", tr_num(dd["forecast_peak_recommended_kw"], 2), "daily_test.csv",
          f"forecast_peak_recommended_kw date={demo} method=random_forest")
    N.add("demo_hh_start", f"{int(dd['household_start']):02d}.00", "daily_test.csv", f"household_start date={demo}")

    N.add("mae5_previous_week", tr_num(f["previous_week"]["mae_kw"], 5), "metrics.json", "forecast.previous_week.mae_kw")
    tm_path = config.OUTPUT_DIR / "turkey_demand_monthly.json"
    if tm_path.exists():
        tm = json.loads(tm_path.read_text(encoding="utf-8"))
        mo = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
        N.add("tr_n", str(tm["n_days"]), "turkey_demand_monthly.json", "n_days")
        N.add("tr_peak_puant", str(tm["days_peak_in_puant"]), "turkey_demand_monthly.json", "days_peak_in_puant")
        N.add("tr_peak_day", str(tm["days_peak_daytime"]), "turkey_demand_monthly.json", "days_peak_daytime")
        N.add("tr_puant_gt_late", str(tm["days_puant_above_late"]), "turkey_demand_monthly.json", "days_puant_above_late")
        N.add("tr_puant_gap", tr_num(tm["mean_puant_minus_late_gw"], 1), "turkey_demand_monthly.json",
              "mean_puant_minus_late_gw")
        f, l_ = tm["first_date"], tm["last_date"]
        N.add("tr_first", f"{mo[int(f[5:7]) - 1]} {f[:4]}", "turkey_demand_monthly.json", "first_date")
        N.add("tr_last", f"{mo[int(l_[5:7]) - 1]} {l_[:4]}", "turkey_demand_monthly.json", "last_date")

    checks = ver["checks"]
    N.add("checks_passed", f"{sum(c['passed'] for c in checks)}/{len(checks)}", "verification.json", "checks[].passed")
    flex = m["flexibility_exploratory"]
    for key, plan in flex["plans"].items():
        for field, digits in (("shifted_kwh", 0), ("mean_shifted_kwh", 2), ("mean_peak_improvement_kw", 3),
                              ("days_worsened", 0), ("days_improved", 0), ("days_moved", 0)):
            N.add(f"flex_{key}_{field}", tr_num(plan[field], digits), "metrics.json",
                  f"flexibility_exploratory.plans.{key}.{field}")
    for field in ("flex_vs_timer_mean_peak_improvement_kw", "flex_vs_timer_ci95_low_kw", "flex_vs_timer_ci95_high_kw"):
        N.add(field, tr_num(flex[field], 4), "metrics.json", f"flexibility_exploratory.{field}")
    external = _read("external_validation.json")["pooled_household_days"] if (config.OUTPUT_DIR / "external_validation.json").exists() else None
    if external:
        for key, value, digits, path in [
            ("ext_days", external["days"], 0, "days"),
            ("ext_mae_median", external["median_mae_kw"], 3, "median_mae_kw"),
            ("ext_mae_yesterday", external["yesterday_mae_kw"], 3, "yesterday_mae_kw"),
            ("ext_shift", external["flexibility"]["shifted_kwh"], 0, "flexibility.shifted_kwh"),
            ("ext_timer_shift", external["timer"]["shifted_kwh"], 0, "timer.shifted_kwh"),
            ("ext_harm", external["flexibility"]["days_worsened"], 0, "flexibility.days_worsened"),
            ("ext_timer_harm", external["timer"]["days_worsened"], 0, "timer.days_worsened"),
            ("ext_peak_shift", external["peak"]["shifted_kwh"], 0, "peak.shifted_kwh"),
            ("ext_peak_harm", external["peak"]["days_worsened"], 0, "peak.days_worsened"),
            ("ext_per_cycle", external["flexibility"]["shifted_kwh"]/external["days"], 3, "flexibility.shifted_kwh / days"),
        ]:
            N.add(key, tr_int(value) if digits == 0 else tr_num(value, digits), "external_validation.json", "pooled_household_days."+path)
        N.add("ext_mae_gain", tr_num(100*(1-external["median_mae_kw"]/external["yesterday_mae_kw"]),0),
              "external_validation.json", "1 - pooled_household_days.median_mae_kw / yesterday_mae_kw")
    ext_path = config.OUTPUT_DIR / "external_validation.json"
    agg = json.loads(ext_path.read_text(encoding="utf-8")).get("aggregate") if ext_path.exists() else None
    if agg:
        src = "external_validation.json"
        for key, value, digits, path in [
            ("agg_days", agg["days"], 0, "aggregate.days"),
            ("agg_homes", agg["mean_homes"], 1, "aggregate.mean_homes"),
            ("agg_usual", agg["plans"]["usual"]["mean_peak_kw"], 2, "aggregate.plans.usual.mean_peak_kw"),
            ("agg_timer", agg["plans"]["timer"]["mean_peak_kw"], 2, "aggregate.plans.timer.mean_peak_kw"),
            ("agg_peak", agg["plans"]["peak"]["mean_peak_kw"], 2, "aggregate.plans.peak.mean_peak_kw"),
            ("agg_flex", agg["plans"]["flexibility"]["mean_peak_kw"], 2, "aggregate.plans.flexibility.mean_peak_kw"),
            ("agg_gap", agg["timer_minus_flexibility_kw"], 2, "aggregate.timer_minus_flexibility_kw"),
            ("agg_ci_lo", agg["ci95_low_kw"], 2, "aggregate.ci95_low_kw"),
            ("agg_ci_hi", agg["ci95_high_kw"], 2, "aggregate.ci95_high_kw"),
            ("agg_lower", agg["days_flexibility_lower"], 0, "aggregate.days_flexibility_lower"),
            ("agg_higher", agg["days_flexibility_higher"], 0, "aggregate.days_flexibility_higher"),
            ("agg_timer_22", agg["plans"]["timer"]["peak_hour_counts"].get("22", 0)
             + agg["plans"]["timer"]["peak_hour_counts"].get("23", 0), 0, "aggregate.plans.timer.peak_hour_counts[22,23]"),
        ]:
            N.add(key, tr_int(value) if digits == 0 else tr_num(value, digits), src, path)
        N.add("agg_pct", tr_num(100 * agg["timer_minus_flexibility_kw"] / agg["plans"]["timer"]["mean_peak_kw"], 0), src,
              "aggregate.timer_minus_flexibility_kw / plans.timer.mean_peak_kw")
    lcl_path = config.OUTPUT_DIR / "feeder_lcl.json"
    if lcl_path.exists():
        lc = json.loads(lcl_path.read_text(encoding="utf-8"))
        src, pl, cmp_ = "feeder_lcl.json", lc["plans"], lc["others_minus_flexibility"]
        N.add("lcl_homes", tr_int(lc["homes"]), src, "homes")
        N.add("lcl_feeders", tr_int(lc["feeders"]), src, "feeders")
        N.add("lcl_feeder_days", tr_int(lc["feeder_days"]), src, "feeder_days")
        N.add("lcl_eligible", tr_int(lc["eligible_households"]), src, "eligible_households")
        for p in ("usual", "timer", "random_all", "random_late", "flexibility"):
            N.add(f"lcl_peak_{p}", tr_num(pl[p]["mean_feeder_peak_kw"], 1), src, f"plans.{p}.mean_feeder_peak_kw")
            N.add(f"lcl_shift_{p}", tr_int(round(pl[p]["mean_shifted_kwh_per_feeder_day"])), src,
                  f"plans.{p}.mean_shifted_kwh_per_feeder_day")
        for o in ("usual", "timer", "random_all"):
            c = cmp_[o]
            N.add(f"lcl_gap_{o}", tr_num(abs(c["mean_kw"]), 1), src, f"others_minus_flexibility.{o}.mean_kw (|.|)")
            N.add(f"lcl_gap_{o}_lo", tr_num(min(abs(c["ci95_low_kw"]), abs(c["ci95_high_kw"])), 1), src,
                  f"others_minus_flexibility.{o}.ci95")
            N.add(f"lcl_gap_{o}_hi", tr_num(max(abs(c["ci95_low_kw"]), abs(c["ci95_high_kw"])), 1), src,
                  f"others_minus_flexibility.{o}.ci95")
            N.add(f"lcl_lower_{o}", tr_int(c["feeder_days_flexibility_lower"]), src,
                  f"others_minus_flexibility.{o}.feeder_days_flexibility_lower")
            N.add(f"lcl_higher_{o}", tr_int(c["feeder_days_flexibility_higher"]), src,
                  f"others_minus_flexibility.{o}.feeder_days_flexibility_higher")
        N.add("lcl_pct_timer", tr_num(100 * cmp_["timer"]["mean_kw"] / pl["timer"]["mean_feeder_peak_kw"], 0), src,
              "others_minus_flexibility.timer.mean_kw / plans.timer.mean_feeder_peak_kw")
        N.add("lcl_shift_ratio", tr_num(pl["flexibility"]["mean_shifted_kwh_per_feeder_day"]
                                        / pl["random_all"]["mean_shifted_kwh_per_feeder_day"], 1), src,
              "flexibility / random_all shifted kWh")
        N.add("lcl_per1000_kw", tr_int(round(10 * cmp_["timer"]["mean_kw"])), src, "10 x feeder gap vs timer (1,000 homes)")
        N.add("lcl_per1000_kwh", tr_int(round(10 * pl["flexibility"]["mean_shifted_kwh_per_feeder_day"])), src,
              "10 x flexibility shifted kWh per feeder-day (1,000 homes)")
    coord_path = config.OUTPUT_DIR / "feeder_coord.json"
    if coord_path.exists():
        co = json.loads(coord_path.read_text(encoding="utf-8"))
        src, pl, cmp_ = "feeder_coord.json", co["plans"], co["others_minus_coordinated"]
        N.add("co_group_days", tr_int(co["group_days"]), src, "group_days")
        N.add("co_days_per_group", tr_int(round(co["group_days"] / 10)), src, "group_days / 10 groups")
        for p in ("usual", "timer", "random_all", "flexibility", "coordinated"):
            N.add(f"co_peak_{p}", tr_num(pl[p]["mean_group_peak_kw"], 1), src, f"plans.{p}.mean_group_peak_kw")
            N.add(f"co_shift_{p}", tr_int(round(pl[p]["mean_shifted_kwh_per_group_day"])), src,
                  f"plans.{p}.mean_shifted_kwh_per_group_day")
            N.add(f"co_loss_{p}", tr_num(-100 * pl[p]["loss_proxy_vs_usual"], 1), src, f"plans.{p}.loss_proxy_vs_usual (-%)")
        for o in ("usual", "timer", "random_all", "flexibility"):
            c = cmp_[o]
            N.add(f"co_gap_{o}", tr_num(c["mean_kw"], 1), src, f"others_minus_coordinated.{o}.mean_kw")
            N.add(f"co_gap_{o}_lo", tr_num(c["ci95_low_kw"], 1), src, f"others_minus_coordinated.{o}.ci95_low_kw")
            N.add(f"co_gap_{o}_hi", tr_num(c["ci95_high_kw"], 1), src, f"others_minus_coordinated.{o}.ci95_high_kw")
            N.add(f"co_lower_{o}", tr_int(c["group_days_coordinated_lower"]), src,
                  f"others_minus_coordinated.{o}.group_days_coordinated_lower")
        N.add("co_pct_timer", tr_num(100 * cmp_["timer"]["mean_kw"] / pl["timer"]["mean_group_peak_kw"], 0), src,
              "timer gap / timer peak")
        N.add("co_shift_vs_random_pct", tr_num(100 * (pl["coordinated"]["mean_shifted_kwh_per_group_day"]
                                                      / pl["random_all"]["mean_shifted_kwh_per_group_day"] - 1), 0), src,
              "coordinated / random_all shifted kWh - 1")
        N.add("co_per1000_kw", tr_int(round(10 * cmp_["timer"]["mean_kw"])), src, "10 x group gap vs timer")
        N.add("co_per1000_kwh", tr_int(round(10 * pl["coordinated"]["mean_shifted_kwh_per_group_day"])), src,
              "10 x coordinated shifted kWh per group-day")
        tariff_file = config.OUTPUT_DIR / "tariff_illustration.json"
        if tariff_file.exists():
            diff = json.loads(tariff_file.read_text(encoding="utf-8"))["puant_minus_gece_tl_per_kwh"]
            N.add("co_per1000_tl", tr_int(round(10 * pl["coordinated"]["mean_shifted_kwh_per_group_day"] * diff)),
                  "feeder_coord.json + tariff_illustration.json", "10 x shifted kWh x (puant - gece)")
    sens_path = config.OUTPUT_DIR / "feeder_sensitivity.json"
    if sens_path.exists():
        sv = json.loads(sens_path.read_text(encoding="utf-8"))["variants"]
        src = "feeder_sensitivity.json"
        diff_tl = None
        tariff_file = config.OUTPUT_DIR / "tariff_illustration.json"
        if tariff_file.exists():
            diff_tl = json.loads(tariff_file.read_text(encoding="utf-8"))["puant_minus_gece_tl_per_kwh"]
        for v, res in sv.items():
            pl, cb = res["plans"], res["combined_1000"]["plans"]
            usual = pl["usual"]["mean_group_peak_kw"]
            for p in ("usual", "timer", "random_all", "even_stagger", "flexibility", "coordinated"):
                peak = pl[p]["mean_group_peak_kw"]
                N.add(f"sv_{v}_peak_{p}", tr_num(peak, 1), src, f"variants.{v}.plans.{p}.mean_group_peak_kw")
                N.add(f"sv_{v}_shift_{p}", tr_int(round(pl[p]["mean_shifted_kwh_per_group_day"])), src,
                      f"variants.{v}.plans.{p}.mean_shifted_kwh_per_group_day")
                N.add(f"sv_{v}_c_peak_{p}", tr_int(round(cb[p]["mean_peak_kw"])), src,
                      f"variants.{v}.combined_1000.plans.{p}.mean_peak_kw (peak of all 1,000 homes added together)")
                N.add(f"sv_{v}_drop1000_{p}", tr_int(round(cb[p]["mean_drop_vs_usual_kw"])), src,
                      f"variants.{v}.combined_1000.plans.{p}.mean_drop_vs_usual_kw (positive = lower than today)")
                N.add(f"sv_{v}_pct_{p}", tr_num(100 * abs(peak / usual - 1), 0), src,
                      f"|variants.{v}.plans.{p} / usual - 1| x 100")
            co = pl["coordinated"]["mean_shifted_kwh_per_group_day"]
            N.add(f"sv_{v}_kwh1000_coordinated", tr_int(round(10 * co)), src,
                  f"10 x variants.{v}.plans.coordinated.mean_shifted_kwh_per_group_day")
            if diff_tl is not None:
                N.add(f"sv_{v}_tl1000_coordinated", tr_int(round(10 * co * diff_tl)),
                      "feeder_sensitivity.json + tariff_illustration.json", "10 x shifted kWh x (puant - gece)")
            r = res["others_minus_coordinated"]["random_all"]
            N.add(f"sv_{v}_gap_random", tr_num(r["mean_kw"], 1, signed=True), src,
                  f"variants.{v}.others_minus_coordinated.random_all.mean_kw")
            e = res["others_minus_coordinated"]["even_stagger"]
            N.add(f"sv_{v}_gap_even", tr_num(e["mean_kw"], 1), src, f"variants.{v}.others_minus_coordinated.even_stagger.mean_kw")
            N.add(f"sv_{v}_gap_even_lo", tr_num(e["ci95_low_kw"], 1), src,
                  f"variants.{v}.others_minus_coordinated.even_stagger.ci95_low_kw")
            N.add(f"sv_{v}_gap_even_hi", tr_num(e["ci95_high_kw"], 1), src,
                  f"variants.{v}.others_minus_coordinated.even_stagger.ci95_high_kw")
            N.add(f"sv_{v}_shift_vs_even_pct", tr_num(100 * (pl["coordinated"]["mean_shifted_kwh_per_group_day"]
                                                             / pl["even_stagger"]["mean_shifted_kwh_per_group_day"] - 1), 0),
                  src, "coordinated / even_stagger shifted kWh - 1")
            N.add(f"sv_{v}_loss_coordinated", tr_num(-100 * pl["coordinated"]["loss_proxy_vs_usual"], 1), src,
                  f"variants.{v}.plans.coordinated.loss_proxy_vs_usual (-%)")
        N.add("sv_rise1000_timer", tr_int(round(-sv["varied_usual"]["combined_1000"]["plans"]["timer"]["mean_drop_vs_usual_kw"])),
              src, "-variants.varied_usual.combined_1000.plans.timer.mean_drop_vs_usual_kw")
        N.add("sv_c_days", tr_int(sv["base"]["combined_1000"]["days"]), src, "variants.base.combined_1000.days")
        N.add("sv_perhome_kw", tr_num(sv["varied_usual"]["combined_1000"]["plans"]["coordinated"]["mean_drop_vs_usual_kw"]
                                      / 1000, 2), src, "variants.varied_usual.combined_1000 coordinated drop / 1,000 homes")
    carbon_path = config.OUTPUT_DIR / "turkey_carbon.json"
    if carbon_path.exists():
        cb = json.loads(carbon_path.read_text(encoding="utf-8"))
        src, w = "turkey_carbon.json", cb["windows_g_per_kwh"]
        for key, name in (("puant", "puant_17_22"), ("gece", "gece_22_24"), ("gunduz", "gunduz_10_16")):
            N.add(f"co2_{key}", tr_int(round(w[name])), src, f"windows_g_per_kwh.{name}")
        N.add("co2_delta", tr_num(cb["puant_to_gece_delta_g_per_kwh"], 1, signed=True), src, "puant_to_gece_delta_g_per_kwh")
        N.add("co2_delta_pct", tr_num(cb["puant_to_gece_delta_pct"], 1, signed=True), src, "puant_to_gece_delta_pct")
        N.add("co2_delta_heavy", tr_num(cb["puant_to_gece_delta_g_per_kwh_coal_heavy"], 1, signed=True), src,
              "puant_to_gece_delta_g_per_kwh_coal_heavy")
        N.add("co2_months_dirtier", str(cb["months_gece_dirtier"]), src, "months_gece_dirtier")
        sc = cb["scale_1000_homes"]["varied_usual"]
        N.add("co2_kg_day", tr_num(sc["kg_co2e_per_day"], 1, signed=True), src, "scale_1000_homes.varied_usual.kg_co2e_per_day")
        N.add("co2_t_year", tr_num(sc["t_co2e_per_year"], 1, signed=True), src, "scale_1000_homes.varied_usual.t_co2e_per_year")
        N.add("co2_hyd_puant", tr_int(round(100 * cb["generation_share_by_window"]["puant_17_22"]["hyd"])), src,
              "generation_share_by_window.puant_17_22.hyd")
        sh = cb["generation_share_by_window"]
        for key, name in (("puant", "puant_17_22"), ("gece", "gece_22_24")):
            N.add(f"co2_gas_{key}", tr_num(100 * (sh[name]["gas"] + sh[name]["oil"]), 1), src,
                  f"generation_share_by_window.{name}.gas + oil")
            N.add(f"co2_coal_{key}", tr_num(100 * (sh[name]["lig"] + sh[name]["coal"]), 1), src,
                  f"generation_share_by_window.{name}.lig + coal")
        N.add("co2_sun_gunduz", tr_num(100 * cb["generation_share_by_window"]["gunduz_10_16"]["sun"], 0), src,
              "generation_share_by_window.gunduz_10_16.sun")
        N.add("co2_hours", tr_int(cb["hours"]), src, "hours")
    timing_path = config.OUTPUT_DIR / "timing.json"
    if timing_path.exists():
        tm = json.loads(timing_path.read_text(encoding="utf-8"))
        N.add("ms_per_home", tr_num(tm["ms_per_home_night_total"], 1), "timing.json", "ms_per_home_night_total")
        N.add("ms_group", tr_num(tm["ms_per_100_home_group_coordination"], 1), "timing.json",
              "ms_per_100_home_group_coordination")
    tariff_path = config.OUTPUT_DIR / "tariff_illustration.json"
    if tariff_path.exists() and lcl_path.exists():
        diff = json.loads(tariff_path.read_text(encoding="utf-8"))["puant_minus_gece_tl_per_kwh"]
        lc2 = json.loads(lcl_path.read_text(encoding="utf-8"))
        N.add("lcl_per1000_tl", tr_int(round(10 * lc2["plans"]["flexibility"]["mean_shifted_kwh_per_feeder_day"] * diff)),
              "feeder_lcl.json + tariff_illustration.json", "10 x shifted kWh per feeder-day x (puant - gece)")
    if tariff_path.exists():
        tf = json.loads(tariff_path.read_text(encoding="utf-8"))
        src = "tariff_illustration.json"
        pr = tf["prices_tl_per_kwh"]
        for key, value, path in [
            ("tl_puant", pr["puant"], "prices_tl_per_kwh.puant"), ("tl_gece", pr["gece"], "prices_tl_per_kwh.gece"),
            ("tl_gunduz", pr["gunduz"], "prices_tl_per_kwh.gunduz"),
            ("tl_diff", tf["puant_minus_gece_tl_per_kwh"], "puant_minus_gece_tl_per_kwh"),
            ("tl_cycle_usual", tf["cycle_cost_tl"]["usual_18"], "cycle_cost_tl.usual_18"),
            ("tl_cycle_timer", tf["cycle_cost_tl"]["timer_22"], "cycle_cost_tl.timer_22"),
            ("tl_de_flex", tf["tl_per_household_day"]["germany"]["flexibility"], "tl_per_household_day.germany.flexibility"),
            ("tl_de_timer", tf["tl_per_household_day"]["germany"]["timer"], "tl_per_household_day.germany.timer"),
            ("tl_fr_flex", tf["tl_per_household_day"]["france"]["flexibility"], "tl_per_household_day.france.flexibility"),
            ("tl_de_peak", tf["tl_per_household_day"]["germany"]["peak"], "tl_per_household_day.germany.peak"),
            ("tl_single_low", tf["single_time_tl_per_kwh"]["8_kwh_gun_ve_alti"], "single_time_tl_per_kwh.8_kwh_gun_ve_alti"),
            ("tl_single_high", tf["single_time_tl_per_kwh"]["8_kwh_gun_ustu"], "single_time_tl_per_kwh.8_kwh_gun_ustu"),
            ("tl_cycle_16", tf["cycle_cost_tl"]["day_scenario_16"], "cycle_cost_tl.day_scenario_16"),
            ("tl_cycle_14", tf["cycle_cost_tl"]["day_scenario_14"], "cycle_cost_tl.day_scenario_14"),
        ]:
            N.add(key, tr_num(value, 2), src, path)
        pooled = json.loads(ext_path.read_text(encoding="utf-8"))["pooled_household_days"]
        for plan in ("timer", "peak", "flexibility"):
            N.add(f"de_kwh_{plan}", tr_num(pooled[plan]["shifted_kwh"] / pooled["days"], 2), "external_validation.json",
                  f"pooled_household_days.{plan}.shifted_kwh / days")
    if ext_path.exists():
        ext_p = json.loads(ext_path.read_text(encoding="utf-8"))["pooled_household_days"]
        N.add("ext_harm_ratio", tr_num(ext_p["timer"]["days_worsened"] / ext_p["flexibility"]["days_worsened"], 1),
              "external_validation.json", "pooled_household_days.timer.days_worsened / flexibility.days_worsened")
    return N


FINGERPRINT_FILES = ("metrics.json", "verification.json", "splits.json", "validation.json", "data_quality.json",
                     "daily_test.csv", "test_days.csv", "sensitivity.csv", "walk_forward.csv", "flexibility_test.csv", "external_validation.json",
                     "turkey_demand_monthly.json", "tariff_illustration.json",
                     "feeder_lcl.json", "feeder_coord.json", "feeder_sensitivity.json", "turkey_carbon.json")


def outputs_fingerprint() -> str:
    """One hash over the result files the decks quote; changes whenever a quoted number can change."""
    import hashlib
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        path = config.OUTPUT_DIR / name
        digest.update(name.encode())
        digest.update(path.read_bytes() if path.exists() else b"<missing>")
    return digest.hexdigest()


def write_sources_table(N: Numbers) -> None:
    lines = ["# Sayıların kaynağı", "",
             "Slaytlardaki ve Türkçe metinlerdeki her sayı aşağıdaki dosyalardan otomatik okunur "
             "(`python -m gridpredict slides`). Dosyalar `outputs/` klasöründedir.", "",
             "| Anahtar | Değer | Dosya | Alan |", "|---|---|---|---|"]
    for k, v in N.items():
        file, path = N.sources[k]
        lines.append(f"| `{k}` | {v} | `{file}` | `{path}` |")
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    (config.SUBMISSION_DIR / "sayilarin_kaynagi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
